import json
import os
import re
import requests
import time
import torch
import yaml
from transformers import AutoTokenizer
from dialogue import Format, LIMIT, USER_MODEL, WINDOW, compact, parse_call
from official import ROOT, UP, initialize, native, state


class LocalCustomer:
    def __init__(self, max_tokens=None, *, model_path=USER_MODEL, url=None):
        self.tok = AutoTokenizer.from_pretrained(model_path,local_files_only=True)
        self.prompts = yaml.safe_load((UP/"prompts/prompts.yaml").read_text())
        self.url = url or os.environ.get("TOOLWOZ_CUSTOMER_URL", "http://127.0.0.1:18943/v1/completions")
        self.http = requests.Session()
        config=ROOT/"online_config.json"
        default=json.loads(config.read_bytes())["customer_max_tokens"] if config.exists() else 256
        self.max_tokens=default if max_tokens is None else max_tokens

    def respond(self, active):
        # The simulator sees only the public conversation plus its own goal.
        inputs = []
        for e in active:
            public = e["public"]
            p = "user_simulator_system_prompt" if public else "user_simulator_opening_message_prompt"
            goals = e["task"]["goals"]
            goal_text = goals if isinstance(goals,str) else "\n".join(goals)
            sys = self.prompts[p].replace("{goals}", goal_text)
            msgs = [{"role":"system","content":sys}]
            msgs += [{"role":"assistant" if role=="user" else "user","content":text} for role,text in public]
            if public:
                msgs.append({"role":"system","content":self.prompts["user_simulator_prompt"]})
            inputs.append(self.tok.apply_chat_template(msgs,tokenize=True,enable_thinking=False,add_generation_prompt=True))
        unique = list(dict.fromkeys(tuple(p) for p in inputs))
        eligible = [p for p in unique if len(p)+self.max_tokens<=6144]
        mapping = {p:{"text":"","finish_reason":"length"} for p in unique if len(p)+self.max_tokens>6144}
        if eligible:
            for attempt in range(3):
                try:
                    response = self.http.post(self.url,json={"model":"toolwoz-customer","prompt":eligible,
                                      "temperature":0,"max_tokens":self.max_tokens},timeout=240)
                    response.raise_for_status()
                    break
                except (requests.ConnectionError,requests.Timeout,requests.HTTPError) as exc:
                    if attempt==2 or (exc.response is not None and exc.response.status_code<500):
                        raise
                    time.sleep(2**attempt)
            choices = sorted(response.json()["choices"],key=lambda x:x["index"])
            assert len(choices)==len(eligible)
            mapping.update(zip(eligible,choices))
        return [mapping[tuple(p)] for p in inputs]


@torch.inference_mode()
def generate(model, tok, prompts, sample):
    width = max(map(len,prompts))
    x = torch.full((len(prompts),width),tok.pad_token_id,dtype=torch.long,device="cuda")
    mask = torch.zeros_like(x)
    for i,p in enumerate(prompts):
        x[i,-len(p):] = x.new_tensor(p)
        mask[i,-len(p):] = 1
    params = dict(do_sample=sample, temperature=.85 if sample else 1., top_p=1.,top_k=0 if sample else 50,
                  max_new_tokens=LIMIT, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                  use_cache=True)
    out = model.generate(input_ids=x,attention_mask=mask,**params)[:,width:].tolist()
    return [s[:s.index(tok.eos_token_id)+1] if tok.eos_token_id in s else s for s in out]


class Rollouts:
    def __init__(self,tok,customer=None):
        self.tasks = json.loads((ROOT/"data/tasks.json").read_bytes())
        self.tables = initialize()
        self.customer = customer if customer is not None else LocalCustomer()
        self.fmt = Format(tok)
        self.tok = tok

    def run(self, model, keys, sample, *, fast_eval=False):
        fmt, tok = self.fmt, self.tok
        episodes = [dict(task=self.tasks[k], env=state(self.tasks[k],self.tables), ids=list(fmt.head),
                         positions=[], events=[], public=[], need_user=True, stop="", chain=0, bad_calls=0)
                    for k in keys]
        model.eval()
        while True:
            waiting = [e for e in episodes if e["need_user"] and not e["stop"]]
            if waiting:
                for e,c in zip(waiting,self.customer.respond(waiting)):
                    msg = c["text"].strip()
                    if "END_CONVERSATION" in msg or not msg or c["finish_reason"]=="length":
                        e["stop"] = "customer_end" if "END_CONVERSATION" in msg else "customer_limit"
                        continue
                    e["public"].append(["user",msg])
                    e["events"].append(["user",msg])
                    e["ids"].extend(fmt.observation("user",msg))
                    e["need_user"] = False
            active, prompts = [], []
            for e in episodes:
                if e["stop"]:
                    continue
                p = e["ids"] + fmt.generation
                if len(p)+LIMIT>WINDOW:
                    e["stop"] = "context_limit"
                    continue
                active.append(e)
                prompts.append(p)
            if not active:
                break
            j=0
            while j<len(active):
                size = 32 if fast_eval and max(map(len, prompts[j:j+32])) <= 2500 else 16
                for e,p,answer in zip(active[j:j+size],prompts[j:j+size],generate(model,tok,prompts[j:j+size],sample)):
                    e["positions"].extend(range(len(p)-1,len(p)+len(answer)-1))
                    e["ids"] = p+answer+fmt.encode("\n")
                    msg = tok.decode(answer[:-1] if answer[-1]==fmt.eos else answer,skip_special_tokens=False).strip()
                    e["events"].append(["assistant",msg])
                    if answer[-1]!=fmt.eos:
                        e["stop"] = "output_limit"
                        continue
                    if "<tool_call" in msg or "</tool_call>" in msg:
                        try:
                            call = parse_call(msg)
                            if call is None or not native["validate_api_call"](*call):
                                raise ValueError
                            result = native["handle_api_calls"](*call,e["env"])
                            response = compact(result)
                        except (ValueError,KeyError,TypeError):
                            response = "Invalid tool call. Check the tool name and its arguments."
                            e["bad_calls"] += 1
                        e["ids"].extend(fmt.observation("tool",response))
                        e["events"].append(["tool",response])
                        e["chain"] += 1
                        if e["chain"]>=8:
                            e["stop"]="tool_loop"
                    else:
                        e["public"].append(["assistant",msg])
                        e["need_user"],e["chain"] = True,0
                        if len(e["public"])>=15:
                            e["stop"]="turn_limit"
                j += size
        for e in episodes:
            e["coverage"], e["missed"] = e["env"].evaluate_apis()
            e["success"] = int(e["coverage"]==1)
        return episodes


def trace(e):
    return dict(id=e["task"]["id"],coverage=e["coverage"],success=e["success"],end=e["stop"],
                bad_calls=e["bad_calls"],action_tokens=len(e["positions"]),events=e["events"],
                missed=[next(iter(t)) for t in e["missed"]])
