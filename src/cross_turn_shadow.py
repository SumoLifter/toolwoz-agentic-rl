"""Read-only cross-turn search audit. The GRPO trainer does not import this module."""
import argparse
from collections import Counter
from difflib import SequenceMatcher
import gzip
import hashlib
import json
from pathlib import Path
import re


EMPTY = {"", "dont care", "don't care", "do n't care", "dontcare", "not mentioned"}
RECHECK = re.compile(r"\b(double[- ]check|recheck|re-check|verify|reconfirm|check (?:it |that |this |them )?again|"
                     r"confirm (?:again|whether|if|that|the (?:availability|details|price|address|number|time))|"
                     r"make (?:absolutely )?sure|be (?:absolutely )?(?:sure|certain))\b", re.I)
ALTERNATIVE = re.compile(r"\b(another|alternative[s]?|other (?:options?|places?|hotels?|restaurants?|attractions?|trains?)|"
                         r"different (?:one|place|hotel|restaurant|train|attraction|option)|anything else)\b",re.I)
DETAIL = re.compile(r"\b(phone|number|postcode|postal|address|fee|admission|cost|price|rating|stars?|internet|wi-?fi|"
                    r"parking|reference|train id|duration|departure|arrival|opening|hours|area|type|cuisine|food)\b",re.I)
CONSTRAINT = re.compile(r"\b(cheap|moderate|expensive|centre|center|east|west|north|south|monday|tuesday|"
                        r"wednesday|thursday|friday|saturday|sunday|hotel|guesthouse|restaurant|museum|theatre|"
                        r"before|after|instead|without|except|earlier|later|one|two|three|four|five|six|seven|eight|nine|ten)\b",re.I)
NUMBERS = re.compile(r"\b\d+(?::\d+)?\b")


def normalized(text):
    return " ".join(re.findall(r"[a-z0-9]+",text.lower().replace("’","'")))


def similar(a,b):
    if a==b: return 1.
    return SequenceMatcher(None,a,b,autojunk=False).ratio()


def split(task):
    h=hashlib.sha256(("toolwoz-cross-v1|"+task).encode()).digest()
    return "holdout" if int.from_bytes(h[:4],"big")%3==0 else "development"


def action_records(episode):
    events=episode["events"]
    turn=0
    user=""
    actions=[]
    for i,(role,text) in enumerate(events):
        if role=="user":
            turn+=1
            user=text
        if role!="tool": continue
        match=re.fullmatch(r"\s*<tool_call>\s*(.*?)\s*</tool_call>\s*",events[i-1][1],re.S)
        try:
            call=json.loads(match.group(1)) if match else {}
            name=call["name"]
            args={k:" ".join(v.casefold().split()) for k,v in call["arguments"].items()}
            args={k:v for k,v in args.items() if v not in EMPTY}
            result=json.loads(text)
        except (KeyError,AttributeError,ValueError):
            name,args,result="invalid",{},None
        response=events[i+1][1] if i+1<len(events) and events[i+1][0]=="assistant" else ""
        if "<tool_call" in response: response=""
        sig=(name,tuple(sorted(args.items())),json.dumps(result,sort_keys=True))
        actions.append(dict(i=i,turn=turn,name=name,args=args,result=result,sig=sig,user=user,reply=response))
    return actions


def changed_request(previous,current):
    for pattern in (NUMBERS,CONSTRAINT,DETAIL):
        if set(pattern.findall(previous.lower()))!=set(pattern.findall(current.lower())):
            return True
    return False


def decide(chain):
    old,now=chain[-2:]
    if len(chain)<3: return "two_turns"
    if RECHECK.search(now["user"]): return "recheck"
    if not old["reply"] or not now["reply"]: return "no_comparable_reply"
    if changed_request(old["user"],now["user"]): return "request_changed"
    user_sim=similar(normalized(old["user"]),normalized(now["user"]))
    if user_sim<.78 and not (ALTERNATIVE.search(old["user"]) and ALTERNATIVE.search(now["user"]) and user_sim>=.58):
        return "request_uncertain"
    if similar(normalized(old["reply"]),normalized(now["reply"]))<.90: return "reply_changed"
    if changed_request(old["reply"],now["reply"]): return "reply_changed"
    return "flag"


def replay(episodes):
    found=[]
    for e in episodes:
        acts=action_records(e)
        chain=[]
        for a in acts:
            prev=chain[-1] if chain else None
            search=a["name"].startswith("search_") and isinstance(a["result"],list)
            if not search:
                chain=[]
                continue
            adjacent=prev is not None and a["turn"]==prev["turn"]+1
            if adjacent and a["sig"]==prev["sig"]:
                chain.append(a)
                label=decide(chain)
            else:
                if adjacent and a["name"]==prev["name"] and a["args"]!=prev["args"] and a["result"]==prev["result"]:
                    found.append(record(e,[prev,a],"changed_query_same_return"))
                chain=[a]
                continue
            found.append(record(e,chain,label))
    return found


def record(e,chain,reason):
    a=chain[-1]
    return dict(key=f"{e['step']}/{e['id']}/{e['slot']}/{a['i']}",task=e["id"],slot=e["slot"],step=e["step"],
                event=a["i"],split=split(e["id"]),reason=reason,run=len(chain),tool=a["name"])


def run():
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--split",choices=["development","holdout","all"],default="all")
    args=p.parse_args()
    with gzip.open(args.data,"rt",encoding="utf8") as f: episodes=json.load(f)
    rows=[r for r in episodes if args.split=="all" or split(r["id"])==args.split]
    results=replay(rows)
    args.out.write_text(json.dumps(results,ensure_ascii=False),encoding="utf8")
    for part in sorted({split(r["id"]) for r in rows}):
        selected=[r for r in rows if split(r["id"])==part]
        events=[r for r in results if r["split"]==part]
        print(part,len({r["id"] for r in selected}),len(selected),dict(Counter(r["reason"] for r in events)))


if __name__=="__main__":
    run()
