import argparse
import json
import time
from collections import Counter

import torch
from official import ROOT, SEED, dump
from models import load_policy, tokenizer
from rollout import Rollouts, trace


def summarize(episodes):
    n = sum(e["success"] for e in episodes)
    category = ("all_correct" if n==4 else "all_failed" if n==0 else "mixed")
    if any(e["stop"]=="customer_limit" for e in episodes):
        category = "customer_limit"
    return dict(id=episodes[0]["task"]["id"], bucket=category, correct=n,
                coverage=[e["coverage"] for e in episodes],
                ended=dict(Counter(e["stop"] for e in episodes)),
                missed=dict(Counter(next(iter(m)) for e in episodes for m in e["missed"])),
                trajectories=[trace(e) for e in episodes])


def screen_tasks(model,engine,keys,folder,batch_size=4):
    folder.mkdir(exist_ok=True,parents=True)
    keys=[key for key in keys if not (folder/key).is_file()]
    for j in range(0,len(keys),batch_size):
        block=keys[j:j+batch_size]
        start=time.monotonic()
        episodes=engine.run(model,[k for k in block for _ in range(4)],True)
        results=[]
        for i,k in enumerate(block):
            result=summarize(episodes[4*i:4*i+4])
            dump(folder/k,result)
            results.append((k,result["bucket"]))
        print(folder.name,j,results,round(time.monotonic()-start,1),flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shard",type=int,required=True)
    p.add_argument("--shards",type=int,default=2)
    p.add_argument("--candidate-limit",type=int)
    args = p.parse_args()
    torch.manual_seed(SEED+100+args.shard)
    selected = json.loads((ROOT/"sft-full/selected.json").read_bytes())
    model = load_policy(selected["path"]).eval()
    engine = Rollouts(tokenizer())
    plan = json.loads((ROOT/"data/screen_pool.json").read_bytes())
    for phase in ("calibration","candidates"):
        folder = ROOT/"screen"/phase
        folder.mkdir(exist_ok=True,parents=True)
        assert 0<=args.shard<args.shards
        pool=plan[phase][:args.candidate_limit] if phase=="candidates" else plan[phase]
        keys = pool[args.shard::args.shards]
        for j in range(0,len(keys),4):
            if (ROOT/"grpo/final.json").exists() or (ROOT/"grpo/paused.json").exists():
                return
            if phase=="candidates" and (ROOT/"screen/stop.json").exists():
                return
            block = [k for k in keys[j:j+4] if not (folder/k).is_file()]
            if not block:
                continue
            screen_tasks(model,engine,block,folder)


if __name__=="__main__":
    main()
