import argparse
import json
import random
import time

import torch
from peft import LoraConfig, get_peft_model
from torch.nn import functional as F
from dialogue import Format
from official import ROOT, SEED, dump
from models import emit, load_policy, memory, save_adapter, selective_logits, tokenizer


def batch_loss(model, batch, pad):
    width = max(len(ids) for ids, _ in batch)
    inputs = torch.full((len(batch), width), pad, dtype=torch.long, device="cuda")
    labels = torch.full_like(inputs, -100)
    mask = torch.zeros_like(inputs)
    for i, (ids, target) in enumerate(batch):
        inputs[i, :len(ids)] = inputs.new_tensor(ids)
        labels[i, :len(ids)-1] = inputs.new_tensor(target[1:])
        mask[i, :len(ids)] = 1
    supervised = labels != -100
    logits = selective_logits(model, inputs, mask, supervised)
    return F.cross_entropy(logits, labels[supervised], reduction="sum"), int(supervised.sum())


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--full",action="store_true")
    full=args.parse_args().full
    folder = ROOT / ("sft-full" if full else "sft")
    folder.mkdir(exist_ok=False)
    torch.manual_seed(SEED)
    tok = tokenizer()
    fmt = Format(tok)
    rows = {}
    for split in ("sft", "sft_holdout"):
        records = json.loads((ROOT / ("data/" + split + ".json")).read_bytes())
        rows[split] = [fmt.supervised(row["events"]) for row in records]
    model = load_policy()
    if full:
        # Keep FP32 master weights, gradients and Adam states on Volta.
        model = model.float()
    else:
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0,
                                  target_modules=["q_proj","v_proj"], task_type="CAUSAL_LM"))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    lr = 5e-6 if full else 1e-4
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr,foreach=False)
    dump(folder/"config.json",dict(full=full,trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
         train=len(rows["sft"]),dev=len(rows["sft_holdout"]),lr=lr,epochs=2,window=4096,batch=8,micro=1,seed=SEED))
    scaler = torch.amp.GradScaler("cuda", init_scale=128.)
    rng = random.Random(SEED)
    best = (float("inf"), None)
    start, step = time.monotonic(), 0
    for epoch in (1, 2):
        order = list(rows["sft"])
        rng.shuffle(order)
        model.train()
        for i in range(0, len(order), 8):
            block = order[i:i+8]
            tokens = sum(sum(v != -100 for v in target) for _, target in block)
            opt.zero_grad(set_to_none=True)
            value = 0.
            for row in block:
                with torch.autocast("cuda",dtype=torch.float16,enabled=full):
                    loss, _ = batch_loss(model, [row], tok.pad_token_id)
                value += float(loss.detach()) / tokens
                scaler.scale(loss / tokens).backward()
            scaler.unscale_(opt)
            grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True))
            scaler.step(opt)
            scaler.update()
            step += 1
            record = dict(step=step, epoch=epoch, loss=value, grad=grad, seconds=time.monotonic()-start, **memory())
            emit(folder / "metrics.jsonl", record)
            if step == 1 or step % 10 == 0:
                print(record, flush=True)
        model.eval()
        total = count = 0
        with torch.no_grad():
            for row in rows["sft_holdout"]:
                with torch.autocast("cuda",dtype=torch.float16,enabled=full):
                    loss, n = batch_loss(model, [row], tok.pad_token_id)
                total += float(loss)
                count += n
        score = total/count
        path = folder / ("epoch-" + str(epoch))
        if full:
            tmp=path.with_name(path.name+".partial")
            model.save_pretrained(tmp,safe_serialization=True)
            tok.save_pretrained(tmp)
            tmp.rename(path)
        else:
            save_adapter(model, path)
        emit(folder / "holdout.jsonl", dict(epoch=epoch, step=step, loss=score))
        if score < best[0]:
            best = score, str(path)
    dump(folder / "selected.json", dict(path=best[1], holdout_loss=best[0], steps=step, **memory()))


if __name__ == "__main__":
    main()
