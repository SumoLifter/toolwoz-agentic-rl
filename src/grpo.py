import json
from collections import Counter
from functools import lru_cache
from pathlib import Path
from statistics import mean
import time

import torch
from official import ROOT, SEED, dump
from models import emit, load_policy, memory, save_adapter, tokenizer
from objective import base_norm, drift, episode_loss
from rollout import Rollouts, trace

FOLDER=ROOT/"grpo"


@lru_cache(maxsize=None)
def screened_bucket(path):
    # Screen files are written once by atomic rename. Retain only the small label.
    return json.loads(path.read_bytes())["bucket"]


def collect_batch(engine, model, plan, used, block):
    retained, records = [], []
    while len(retained)<32:
        paths={p.name:p for p in (ROOT/"screen/candidates").glob("*.json")}
        # Follow the seeded scenario order even if two screen workers finish out of order.
        ready=[k for k in plan if k not in used and k in paths and screened_bucket(paths[k])=="mixed"]
        needed=(32-len(retained))//4
        if len(ready)<needed:
            if len(paths)==len(plan):
                return retained,records,"candidate_pool_exhausted"
            time.sleep(15)
            continue
        keys=ready[:needed]
        used.update(keys)
        episodes=engine.run(model,[k for k in keys for _ in range(4)],True)
        for j in range(0,len(episodes),4):
            group=episodes[j:j+4]
            valid=all(e["positions"] and e["stop"]!="customer_limit" for e in group)
            for episode in group:
                r=trace(episode)
                emit(FOLDER/"rollouts.jsonl",dict(block=block,complete_group=valid,**r))
                records.append(r)
            if valid:
                retained.extend(group)
        if len(records)>=96 and len(retained)<32:
            return retained,records,"too_many_incomplete_groups"
    return retained,records,""


def validation(engine, model, dev, name):
    traces=[]
    for j in range(0,len(dev),16):
        traces.extend(trace(e) for e in engine.run(model,dev[j:j+16],False))
    dump(FOLDER/(name+".json"),traces)
    return {x["id"]:x["success"] for x in traces}


def halt(model, reason, metrics, records, extra=None):
    folder=FOLDER/"stopped-adapter"
    save_adapter(model,folder)
    rows=[r for r in records if not r["success"]]
    report=dict(reason=reason,last_steps=metrics[-5:],failed_episodes=len(rows),
                failed_endings=dict(Counter(r["end"] for r in rows)),
                missed_tools=dict(Counter(x for r in rows for x in r["missed"])),
                malformed=sum(r["bad_calls"] for r in rows),
                failed_length=mean(r["action_tokens"] for r in rows) if rows else None,
                successful_length=mean(r["action_tokens"] for r in records if r["success"])
                    if any(r["success"] for r in records) else None,
                example_failures=rows[:4],diagnostic=extra)
    dump(FOLDER/"paused.json",report)
    (ROOT/"screen").mkdir(exist_ok=True)
    dump(ROOT/"screen/stop.json",dict(reason=reason))
    print("halt",reason,flush=True)


def main():
    FOLDER.mkdir(exist_ok=False)
    torch.manual_seed(SEED+203)
    selected=json.loads((ROOT/"sft-full/selected.json").read_bytes())["path"]
    dev=json.loads((ROOT/"data/development.json").read_bytes())
    model=load_policy(selected,train=True).eval()
    ref=load_policy(selected).eval().requires_grad_(False)
    norm=base_norm(ref)
    engine=Rollouts(tokenizer())
    dev_cache=ROOT/"sft-full/online-validation.json"
    if dev_cache.exists():
        summary=json.loads(dev_cache.read_bytes())
        assert summary["model"]==selected and summary["n"]==len(dev)
        traces=[json.loads((ROOT/"sft-full/online-validation"/k).read_bytes()) for k in dev]
        assert all(k==r["id"] for k,r in zip(dev,traces))
        assert sum(r["success"] for r in traces)==summary["correct"]
        dump(FOLDER/"sft-validation.json",traces)
        baseline={r["id"]:r["success"] for r in traces}
    else:
        baseline=validation(engine,ref,dev,"sft-validation")
    best_score=sum(baseline.values())
    best_path=selected
    best_rl_score=(-1,-1.)
    best_rl_path=None
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=8e-6,weight_decay=0.)
    scaler=torch.amp.GradScaler("cuda",init_scale=64)
    metrics=[]
    used=set()
    trained=set()
    contrast_tasks=0
    blocks=0
    step=0
    plan=json.loads((ROOT/"data/screen_pool.json").read_bytes())
    while step<64:
        blocks+=1
        retained,records,problem=collect_batch(engine,model,plan["candidates"],used,blocks)
        if problem:
            halt(model,problem,metrics,records)
            return
        keys=[e["task"]["id"] for e in retained[::4]]
        assert len(set(keys))==8 and not set(keys)&trained
        rewards=torch.tensor([e["coverage"] for e in retained]).view(-1,4)
        std=rewards.std(1,unbiased=False,keepdim=True)
        mixed=int((std>0).sum())
        if not mixed:
            emit(FOLDER/"skips.jsonl",dict(block=blocks,keys=keys,reason="zero_group_variance"))
            if blocks-step>=8:
                halt(model,"screened_groups_lost_reward_contrast",metrics,records)
                return
            continue
        adv=((rewards-rewards.mean(1,keepdim=True))/(std+1e-6)).flatten().tolist()
        step+=1
        trained.update(keys)
        contrast_tasks+=mixed
        old=[None]*len(retained)
        epoch_stats=[]
        for epoch in range(2):
            opt.zero_grad(set_to_none=True)
            totals=torch.zeros(3)
            tokens=0
            for i,e in enumerate(retained):
                loss,stats,cached=episode_loss(model,ref,e,old[i],adv[i],.025)
                if epoch==0:
                    old[i]=cached
                scaler.scale(loss/len(retained)).backward()
                totals+=stats
                tokens+=len(e["positions"])
            scaler.unscale_(opt)
            grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True))
            scaler.step(opt)
            scaler.update()
            kl,entropy,clipped=(totals/tokens).tolist()
            epoch_stats.append(dict(kl=kl,entropy=entropy,clip=clipped,grad=grad))
        record=dict(step=step,block=blocks,attempted_unique=len(used),trained_unique=len(trained),
                    total_onpolicy_rollouts=4*len(used),total_loss_rollouts=4*len(trained),
                    optimizer_updates=2*step,contrast_tasks=contrast_tasks,training_ids=keys,
                    dropped_groups_this_block=(len(records)-len(retained))//4,valid_groups=len(retained)//4,mixed=mixed,
                    success=mean(e["success"] for e in retained),coverage=float(rewards.mean()),
                    length=mean(len(e["positions"]) for e in retained),epochs=epoch_stats,
                    kl=epoch_stats[0]["kl"],entropy=epoch_stats[0]["entropy"],drift=drift(model,ref,norm),**memory())
        metrics.append(record)
        emit(FOLDER/"metrics.jsonl",record)
        print(record,flush=True)
        reason=""
        first=metrics[0]
        if record["entropy"]>max(first["entropy"]*1.6,first["entropy"]+.4):
            reason="entropy_spike"
        if record["kl"]>.18:
            reason="large_reference_KL"
        if len(metrics)>=4:
            recent=metrics[-4:]
            if (record["kl"]>.015 and all(x["kl"]<y["kl"] for x,y in zip(recent,recent[1:]))
                    and mean(x["success"] for x in recent[-2:])<=mean(x["success"] for x in recent[:2])):
                reason="rising_KL_without_success_gain"
            if (mean(x["length"] for x in recent[-2:])>1.25*mean(x["length"] for x in recent[:2]) and
                mean(x["success"] for x in recent[-2:])+.10<mean(x["success"] for x in recent[:2])):
                reason="lower_success_longer_answers"
        if reason:
            halt(model,reason,metrics,records)
            return
        if step%8==0:
            path=FOLDER/f"step-{step}"
            save_adapter(model,path)
            result=validation(engine,model,dev,f"validation-{step}")
            score=sum(result.values())
            details=json.loads((FOLDER/f"validation-{step}.json").read_bytes())
            coverage=mean(t["coverage"] for t in details)
            paired=dict(new=[k for k in dev if result[k]>baseline[k]],lost=[k for k in dev if result[k]<baseline[k]])
            emit(FOLDER/"validation.jsonl",dict(step=step,correct=score,n=len(dev),coverage=coverage,**paired))
            if (score,coverage)>best_rl_score:
                best_rl_path,best_rl_score=str(path),(score,coverage)
            if score<sum(baseline.values())-3:
                halt(model,"paired_validation_regression",metrics,records,paired)
                return
            if score>best_score:
                best_path,best_score=str(path),score
    dump(FOLDER/"final.json",dict(steps=step,optimizer_updates=2*step,unique_training_tasks=len(trained),
                                 sampled_unique=len(used),onpolicy_rollouts=4*len(used),loss_rollouts=4*len(trained),
                                 contrast_tasks=contrast_tasks,best=best_path,
                                 best_validation=best_score,rl_path=best_rl_path,rl_validation=best_rl_score,
                                 sft_validation=sum(baseline.values()),n=len(dev)))
    dump(ROOT/"screen/stop.json",dict(reason="training_finished"))


if __name__=="__main__":
    main()
