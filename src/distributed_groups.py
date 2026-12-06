"""Keep each four-trajectory question on one worker and reduce a global batch."""
import hashlib
import json
from statistics import mean

import torch
import torch.distributed as dist

from grpo import FOLDER, screened_bucket
from official import ROOT, SEED, dump
from rollout import trace
from screen import screen_tasks


def gather(value):
    values = [None] * dist.get_world_size()
    dist.all_gather_object(values, value)
    return values


def share(value):
    values = [value]
    dist.broadcast_object_list(values, src=0)
    return values[0]


def read(path):
    return json.loads(path.read_bytes())


def weights_hash(parameters):
    h = hashlib.sha256()
    for parameter in parameters:
        h.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def reduce_gradients(parameters):
    # Each local episode has already been divided by the GLOBAL batch of 32.
    # Ranks contribute 12, 12, and 8 episodes. An average of ranks is incorrect.
    flat = torch.cat([p.grad.reshape(-1) for p in parameters])
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    offset = 0
    for p in parameters:
        p.grad.copy_(flat[offset:offset+p.numel()].view_as(p))
        offset += p.numel()


def evaluate(engine, model, dev, folder, traces_path):
    rank = dist.get_rank()
    folder.mkdir(parents=True, exist_ok=True)
    missing = [k for k in dev[rank::3] if not (folder/k).is_file()]
    for i in range(0, len(missing), 8):
        for e in engine.run(model, missing[i:i+8], False):
            dump(folder/e["task"]["id"], trace(e))
    dist.barrier()
    rows = [read(folder/k) for k in dev]
    assert [r["id"] for r in rows] == dev
    if rank == 0:
        dump(traces_path, rows)
    return rows


def allocate(ref, engine, plan, used, demands, block):
    rank = dist.get_rank()
    folder = ROOT/"screen/candidates"
    need = sum(demands)
    while True:
        action = None
        if rank == 0:
            existing = {p.name:p for p in folder.glob("*.json")}
            ready = [k for k in plan if k not in used and k in existing
                     and screened_bucket(existing[k]) == "mixed"]
            if len(ready) >= need:
                action = ("sample", ready[:need])
            else:
                unseen = [k for k in plan if k not in existing][:24]
                action = ("screen", unseen) if unseen else ("exhausted", [])
        op, keys = share(action)
        if op == "exhausted":
            return None
        if op == "sample":
            assert not used.intersection(keys)
            used.update(keys)
            begin = sum(demands[:rank])
            return keys[begin:begin+demands[rank]]
        # Screening is always from the frozen SFT, including after policy updates.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(SEED + block*1000 + plan.index(keys[0]) + rank)
            screen_tasks(ref, engine, keys[rank::3], folder)
        dist.barrier()


def collect(model, ref, engine, plan, used, block):
    rank = dist.get_rank()
    quota = (3,3,2)[rank]
    retained, records = [], []
    initial_used = len(used)
    while True:
        demands = gather(quota - len(retained)//4)
        if not sum(demands):
            break
        if len(used)-initial_used+sum(demands) > 24:
            return retained, records, "too_many_incomplete_groups"
        keys = allocate(ref, engine, plan, used, demands, block)
        if keys is None:
            return retained, records, "candidate_pool_exhausted"
        if keys:
            rows = engine.run(model, [k for k in keys for _ in range(4)], True)
            assert len(rows) == 4*len(keys)
            for i, key in enumerate(keys):
                group = rows[4*i:4*i+4]
                assert all(e["task"]["id"] == key for e in group)
                valid = all(e["positions"] and e["stop"] != "customer_limit" for e in group)
                records.extend(dict(complete_group=valid, **trace(e)) for e in group)
                if valid:
                    retained.extend(group)
        dump(FOLDER/"blocks"/f"block-{block:04}-rank{rank}.json", records)
    return retained, records, ""


def collect_direct(model, engine, batch_keys, block):
    """Sample each assigned question once as a GRPO group, regardless of difficulty."""
    rank=dist.get_rank()
    keys=[k for k in batch_keys[rank::dist.get_world_size()] for _ in range(4)]
    slots=[None]*len(keys)
    records=[]
    # Retry only missing policy actions or simulator errors, keeping the same slot and task.
    for attempt in range(3):
        pending=[i for i,e in enumerate(slots) if e is None]
        if not pending:
            break
        sampled=engine.run(model,[keys[i] for i in pending],True)
        for i,e in zip(pending,sampled,strict=True):
            assert e["task"]["id"]==keys[i]
            valid=bool(e["positions"]) and e["stop"]!="customer_limit"
            records.append(dict(complete_group=valid,slot=i,attempt=attempt+1,**trace(e)))
            if valid:
                slots[i]=e
    dump(FOLDER/"blocks"/f"block-{block:04}-rank{rank}.json",records)
    missing=gather([keys[i] for i,e in enumerate(slots) if e is None])
    return slots,records,"unresolved_simulator_or_empty_action" if any(missing) else ""


def alarms(metrics):
    first, current = metrics[0], metrics[-1]
    if current["entropy"] > max(first["entropy"]*1.6, first["entropy"]+.4):
        return "entropy_spike"
    if current["kl"] > .18:
        return "large_reference_KL"
    recent = metrics[-4:]
    if len(recent) == 4:
        if (current["kl"] > .015 and all(a["kl"] < b["kl"] for a,b in zip(recent,recent[1:]))
                and mean(r["success"] for r in recent[2:]) <= mean(r["success"] for r in recent[:2])):
            return "rising_KL_without_success_gain"
        if (mean(r["length"] for r in recent[2:]) > 1.25*mean(r["length"] for r in recent[:2])
                and mean(r["success"] for r in recent[2:])+.10 < mean(r["success"] for r in recent[:2])):
            return "lower_success_longer_answers"
    return ""
