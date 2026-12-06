import json
import math
import os
from pathlib import Path
import re

from official import NAMES, SYSTEM, TOOLS

WINDOW, LIMIT = 4096, 128
def model_path(variable, default):
    value = os.environ.get(variable)
    return str(Path(value).expanduser().resolve()) if value else default


MODEL = model_path("TOOLWOZ_POLICY_MODEL", "Qwen/Qwen3-0.6B")
USER_MODEL = model_path("TOOLWOZ_CUSTOMER_MODEL", "Qwen/Qwen3-8B")


def compact(value):
    def clean(item):
        if isinstance(item, dict):
            return {k: clean(v) for k, v in item.items()}
        if isinstance(item, list):
            return [clean(v) for v in item]
        return None if isinstance(item, float) and not math.isfinite(item) else item
    return json.dumps(clean(value), ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def call_text(name, args):
    return "<tool_call>\n" + compact({"name": name, "arguments": args}) + "\n</tool_call>"


def parse_call(text):
    found = re.fullmatch(r"\s*<tool_call>\s*(.*?)\s*</tool_call>\s*", text, re.S)
    if not found:
        return None
    value = json.loads(found.group(1))
    if not isinstance(value, dict) or value.get("name") not in NAMES or not isinstance(value.get("arguments"), dict):
        raise ValueError("unknown tool or invalid arguments")
    if not all(isinstance(k, str) and isinstance(v, str) for k, v in value["arguments"].items()):
        raise ValueError("tool arguments must be strings")
    return value["name"], value["arguments"]


class Format:
    def __init__(self, tok):
        self.tok = tok
        self.eos = tok.eos_token_id
        self.head = self.encode(tok.apply_chat_template([{"role": "system", "content": SYSTEM}],
            tools=TOOLS, tokenize=False, add_generation_prompt=False, enable_thinking=False))
        example = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Hello"}]
        def render(gen):
            return tok.apply_chat_template(example, tools=TOOLS, tokenize=False,
                                           add_generation_prompt=gen, enable_thinking=False)
        self.generation = self.encode(render(True)[len(render(False)):])
        assert self.head + self.observation("user", "Hello") + self.generation == self.encode(render(True))

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def observation(self, role, text):
        if role == "tool":
            text = "<tool_response>\n" + text + "\n</tool_response>"
        return self.encode("<|im_start|>user\n" + text + "<|im_end|>\n")

    def supervised(self, events):
        ids, labels = list(self.head), [-100] * len(self.head)
        for role, text in events:
            if role == "assistant":
                action = self.encode(text) + [self.eos]
                newline = self.encode("\n")
                ids.extend(self.generation + action + newline)
                target = action if len(action) <= LIMIT else [-100] * len(action)
                labels.extend([-100] * len(self.generation) + target + [-100] * len(newline))
            else:
                obs = self.observation(role, text)
                ids.extend(obs)
                labels.extend([-100] * len(obs))
        return ids, labels
