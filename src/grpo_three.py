"""Three synchronous GRPO workers with a separate local Qwen3-8B customer."""
import argparse
from datetime import timedelta
import json
import os
from statistics import mean

import torch
import torch.distributed as dist

from distributed_groups import alarms, collect, collect_direct, evaluate, gather, read, reduce_gradients, share, weights_hash
from grpo import FOLDER, halt
from models import load_policy, memory, save_adapter, tokenizer
from objective import base_norm, drift, episode_loss
from official import ROOT, SEED, dump
from rollout import Rollouts
from rewards import MODES, compute_advantages


def update(model, ref, parameters, optimizer, scaler, episodes, advantages, global_rollouts):
    behavior = [None]*len(episodes)
    epochs = []
    for epoch in range(2):
        optimizer.zero_grad(set_to_none=True)
        sums = torch.zeros(4, dtype=torch.float64)
        for i,e in enumerate(episodes):
            loss, stats, cached = episode_loss(model,ref,e,behavior[i],advantages[i],.025)
            if epoch == 0:
                behavior[i] = cached
            scaler.scale(loss/global_rollouts).backward()
            sums[:3] += stats.double()
            sums[3] += len(e["positions"])
        local_norm = float(torch.stack([p.grad.detach().float().norm() for p in parameters]).norm())/scaler.get_scale()
        reduce_gradients(parameters)
        scaler.unscale_(optimizer)
        grad = float(torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=False))
        if not torch.isfinite(torch.tensor(grad)):
            return epochs,"nonfinite_shared_gradient"
        scaler.step(optimizer)
        scaler.update()
        sums = sums.cuda()
        dist.all_reduce(sums)
        kl,entropy,clip = (sums[:3]/sums[3]).tolist()
        epochs.append(dict(kl=kl,entropy=entropy,clip=clip,grad=grad,rank_grad_before_sync=gather(local_norm)))
    return epochs,""


def diagnose(model, reason, metrics, block, extra=None):
    dist.barrier()
    if dist.get_rank() == 0:
        records = []
        for path in sorted((FOLDER/"blocks").glob(f"block-{block:04}-rank*.json")):
            records.extend(read(path))
        halt(model,reason,metrics,records,extra)
    dist.barrier()


def validation_due_at(step, last_validation, interval, finished):
    if type(interval) is not int or interval<1:
        raise ValueError("validation_every_batches must be a positive integer")
    return step>last_validation and (finished or step-last_validation>=interval)


def run(max_batches, reward_mode):
    rank = dist.get_rank()
    if dist.get_world_size() != 3:
        raise ValueError("Launch this trainer with three policy workers")
    plan = read(ROOT/"data/screen_pool.json")
    dev = read(ROOT/"data/development.json")
    config = read(ROOT/"online_config.json")
    direct = config.get("training_mode")=="direct_all"
    if not direct and reward_mode != "coverage":
        raise ValueError("The archived screening path requires coverage reward")
    if not direct:
        calibration = read(ROOT/"screen/calibration_analysis.json")
        assert calibration["n"] == 64 and calibration["rollouts"] == 256
    (FOLDER/"blocks").mkdir(parents=True,exist_ok=True)
    assert not (FOLDER/"paused.json").exists() and not (FOLDER/"final.json").exists()
    selected = read(ROOT/"sft-full/selected.json")["path"]
    state_path = FOLDER/"training-state.pt"
    state = torch.load(state_path,map_location="cpu",weights_only=False) if state_path.exists() else {}
    if state and state.get("reward_mode", "coverage") != reward_mode:
        raise ValueError("Resume with the same reward mode as the saved run")
    if max_batches is not None and max_batches < len(state.get("metrics", [])):
        raise ValueError("--max-batches is the absolute update-batch limit")
    torch.manual_seed(SEED+203)
    model = load_policy(selected,train=True).eval()
    ref = load_policy(selected).eval().requires_grad_(False)
    parameters = [p for p in model.parameters() if p.requires_grad]
    if state:
        with torch.no_grad():
            for p,v in zip(parameters,state["weights"],strict=True):
                p.copy_(v)
    for p in parameters:
        dist.broadcast(p.data,src=0)
    hashes = gather(weights_hash(parameters))
    assert len(set(hashes)) == 1
    if state and state["metrics"]:
        assert hashes==state["metrics"][-1]["rank_hashes"], "restored LoRA differs from the committed batch"
    optimizer = torch.optim.AdamW(parameters,lr=8e-6,weight_decay=0.)
    scaler = torch.amp.GradScaler("cuda",init_scale=64)
    if state:
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
    norm = base_norm(ref)
    engine = Rollouts(tokenizer())
    if rank == 0:
        last_dev=state["validations"][-1]["step"] if state.get("validations") else 0
        interval=config.get("validation_every_batches",8)
        dump(FOLDER/"workers.json",dict(policy_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),reward_mode=reward_mode,backend=dist.get_backend(),
             world_size=3,groups=[3,3,2],initial_or_resumed_hash=hashes,trainable=sum(p.numel() for p in parameters),
             restored_step=len(state.get("metrics",[])),validation_every_batches=interval,
             next_regular_validation_step=last_dev+interval))
    if not direct and not calibration["buckets"].get("mixed",0):
        diagnose(model,"no_calibration_reward_contrast",[],0,calibration)
        return
    if not direct and calibration["buckets"].get("customer_limit",0) >= 16:
        diagnose(model,"customer_limits_in_at_least_quarter_of_calibration",[],0,calibration)
        return
    baseline = evaluate(engine,ref,dev,ROOT/"sft-full/online-validation",FOLDER/"sft-validation.json")
    base_score = sum(r["success"] for r in baseline)
    if rank == 0:
        dump(ROOT/"sft-full/online-validation.json",dict(model=selected,n=len(dev),correct=base_score,
             coverage=mean(r["coverage"] for r in baseline)))
    used = set(state.get("used",[]))
    trained = set(state.get("trained",[]))
    metrics = state.get("metrics",[])
    validations = state.get("validations",[])
    block = state.get("block",0)
    contrast = state.get("contrast",0)
    skips = state.get("skips",0)
    pool=plan["candidates"]
    assert len(set(pool))==len(pool) and trained.issubset(pool)
    def finished():
        return (max_batches is not None and len(metrics) >= max_batches) or (
            len(trained) == len(pool) if direct else len(metrics) >= 64
        )

    def validation_due():
        # Only rank zero reads the live schedule. All workers take the same branch.
        due=None
        if rank==0:
            interval=read(ROOT/"online_config.json").get("validation_every_batches",8)
            last=validations[-1]["step"] if validations else 0
            due=validation_due_at(len(metrics),last,interval,finished())
        return share(due)

    def persist():
        if rank == 0:
            tmp = state_path.with_suffix(".partial")
            torch.save(dict(weights=[p.detach().cpu() for p in parameters],optimizer=optimizer.state_dict(),
                      scaler=scaler.state_dict(),used=sorted(used),trained=sorted(trained),metrics=metrics,
                      validations=validations,block=block,contrast=contrast,skips=skips,reward_mode=reward_mode),tmp)
            tmp.replace(state_path)
            # Rebuild compact logs from the same transaction on crash/retry.
            for name,rows in (("metrics",metrics),("validation",validations)):
                path = FOLDER/(name+".jsonl")
                tmp = path.with_suffix(".partial")
                tmp.write_text("".join(json.dumps(row,allow_nan=False)+"\n" for row in rows))
                tmp.replace(path)
        dist.barrier()

    def finish_validation():
        step=len(metrics)
        path=FOLDER/f"step-{step}"
        if rank==0 and not path.exists():
            save_adapter(model,path)
        dist.barrier()
        rows=evaluate(engine,model,dev,FOLDER/f"dev-{step}",FOLDER/f"validation-{step}.json")
        result=dict(step=step,path=str(path),correct=sum(r["success"] for r in rows),n=len(dev),
                    coverage=mean(r["coverage"] for r in rows),
                    new=[r["id"] for r,b in zip(rows,baseline) if r["success"]>b["success"]],
                    lost=[r["id"] for r,b in zip(rows,baseline) if r["success"]<b["success"]])
        validations.append(result)
        persist()
        if result["correct"]<base_score-3:
            diagnose(model,"paired_validation_regression",metrics,block,result)
            return False
        return True

    if validation_due() and not any(v["step"]==len(metrics) for v in validations):
        if not finish_validation():
            return
    while not finished():
        block += 1
        torch.manual_seed(SEED+10000*block+rank)
        if direct:
            batch_keys=[key for key in pool if key not in trained][:8]
            assert len(batch_keys)>=3, "global tail must give each rank a group"
            episodes,records,problem=collect_direct(model,engine,batch_keys,block)
            used.update(batch_keys)
        else:
            episodes,records,problem=collect(model,ref,engine,pool,used,block)
        if problem:
            diagnose(model,problem,metrics,block)
            return
        local_keys = [e["task"]["id"] for e in episodes[::4]]
        all_keys = gather(local_keys)
        keys = sum(all_keys,[])
        assert len(set(keys)) == len(keys) and not trained.intersection(keys)
        if direct:
            assert set(keys)==set(batch_keys)
        else:
            assert len(keys)==8
        global_rollouts=4*len(keys)
        advantages, local_mixed, repeats = compute_advantages(episodes, reward_mode)
        mixed = sum(gather(local_mixed))
        if not mixed and not direct:
            skips += 1
            if rank==0:
                dump(FOLDER/"blocks"/f"skip-{block:04}.json",dict(keys=keys,reason="zero_group_variance"))
            persist()
            if skips>=8:
                diagnose(model,"screened_groups_lost_reward_contrast",metrics,block)
                return
            continue
        skips=0
        epochs,problem = update(model,ref,parameters,optimizer,scaler,episodes,advantages,global_rollouts)
        if problem:
            diagnose(model,problem,metrics,block,dict(epochs=epochs))
            return
        step=len(metrics)+1
        trained.update(keys)
        contrast+=mixed
        hashes=gather(weights_hash(parameters))
        layout=gather(dict(rank=rank,device=torch.cuda.current_device(),pid=os.getpid(),groups=len(local_keys),
                      episodes=len(episodes),attempted=len(records),**memory()))
        stats=gather((sum(e["success"] for e in episodes),sum(e["coverage"] for e in episodes),
                      sum(len(e["positions"]) for e in episodes)))
        attempted_rollouts=(metrics[-1]["total_onpolicy_rollouts"] if metrics else 0)+sum(x["attempted"] for x in layout)
        record=dict(step=step,block=block,optimizer_updates=2*step,attempted_unique=len(used),
                    trained_unique=len(trained),total_onpolicy_rollouts=attempted_rollouts if direct else 4*len(used),
                    total_loss_rollouts=4*len(trained),contrast_tasks=contrast,training_ids=keys,
                    sampling_mode="direct_all" if direct else "screened",mixed=mixed,
                    reward_mode=reward_mode,repeat_actions=sum(gather(repeats)),
                    success=sum(x[0] for x in stats)/global_rollouts,coverage=sum(x[1] for x in stats)/global_rollouts,
                    length=sum(x[2] for x in stats)/global_rollouts,kl=epochs[0]["kl"],entropy=epochs[0]["entropy"],
                    epochs=epochs,rank_hashes=hashes,rank_layout=layout,drift=drift(model,ref,norm))
        metrics.append(record)
        if rank == 0:
            print(json.dumps(record),flush=True)
        reason=alarms([m for m in metrics if m.get("sampling_mode")=="direct_all"] if direct else metrics)
        if len(set(hashes))!=1 or not record["drift"]:
            reason="replica_mismatch_or_no_weight_change"
        if reason:
            persist()
            diagnose(model,reason,metrics,block)
            return
        persist()
        if validation_due() and not finish_validation():
            return
    if rank==0:
        best=max(validations,key=lambda v:(v["correct"],v["coverage"]))
        dump(FOLDER/"final.json",dict(steps=len(metrics),optimizer_updates=2*len(metrics),
             unique_training_tasks=len(trained),sampled_unique=len(used),onpolicy_rollouts=metrics[-1]["total_onpolicy_rollouts"],
             loss_rollouts=4*len(trained),contrast_tasks=contrast,rl_path=best["path"],
             rl_validation=[best["correct"],best["coverage"]],sft_validation=base_score,n=len(dev)))
        (ROOT/"screen").mkdir(exist_ok=True)
        dump(ROOT/"screen/stop.json",dict(reason="training_finished"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reward", choices=MODES, default="completion40")
    parser.add_argument("--max-batches", type=int, help="Absolute cap in batches; each batch has two AdamW updates")
    args = parser.parse_args()
    if args.max_batches is not None and args.max_batches < 1:
        parser.error("--max-batches must be positive")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl",timeout=timedelta(minutes=60))
    try:
        run(args.max_batches, args.reward)
    finally:
        dist.destroy_process_group()
