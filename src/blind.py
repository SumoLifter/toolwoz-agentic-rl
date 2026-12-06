"""Open the official 450 only after development-only checkpoint selection is final."""
import argparse
import hashlib
import re
import json
import os
from collections import Counter
from datetime import timedelta
from pathlib import Path
from statistics import mean

from dialogue import MODEL, USER_MODEL
from models import load_policy, tokenizer, memory
from official import ROOT, UP, SEED, dump, native
from rollout import Rollouts, trace


def read(path):
    return json.loads(path.read_bytes())


def checksum(path):
    sha=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(2**20),b""):
            sha.update(chunk)
    return sha.hexdigest()


def freeze_inputs(root,paths,ids):
    files={}
    directories = {Path(path) for path in paths.values()} | {Path(MODEL), Path(USER_MODEL)}
    for directory in tuple(directories):
        config = directory / "adapter_config.json"
        if config.exists():
            directories.add(Path(read(config)["base_model_name_or_path"]).resolve())
    for directory in sorted(directories):
        weights=sorted(directory.glob("*.safetensors"))
        assert weights, f"no weights in {directory}"
        files.update({str(p):checksum(p) for p in weights})
    model_inputs={}
    for directory in sorted(directories):
        for pattern in ("*config.json","*.index.json","tokenizer.json","*.jinja"):
            for p in directory.glob(pattern):
                model_inputs[str(p)]=checksum(p)
    environment=[UP/"prompts/prompts.yaml",UP/"josh_train/utils.py",
                 UP/"josh_train/conversation_types/conversation_state.py",
                 UP/"data/tools.json",UP/"data/valid_api_defs.json",UP/"data/data.json",
                 UP/"data/delex.json",UP/"data/testListFile.json",*sorted((UP/"db").glob("*_db.json"))]
    lock=dict(paths=paths,weights=files,ids=ids,decode="greedy",customer=USER_MODEL,
              model_inputs=model_inputs,environment={str(p.relative_to(UP)):checksum(p) for p in environment},
              online_config_hash=checksum(ROOT/"online_config.json"),
              code={n:checksum(Path(__file__).resolve().with_name(n))
                    for n in ("blind.py","rollout.py","dialogue.py","official.py","models.py")})
    if (root/"lock.json").exists():
        assert read(root/"lock.json")==lock, "frozen evaluation inputs changed"
    else:
        dump(root/"lock.json",lock)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", required=True, type=Path,
                        help="JSON object mapping result labels to local model or adapter directories")
    parser.add_argument("--output", type=Path, help="Defaults to TOOLWOZ_ROOT/blind")
    args = parser.parse_args()
    paths = read(args.models)
    if not isinstance(paths, dict) or not paths:
        parser.error("--models must contain a nonempty JSON object")
    if any(not re.fullmatch(r"[a-zA-Z0-9_-]+", label) for label in paths):
        parser.error("model labels may contain only letters, digits, underscores and dashes")
    paths = {name: str(Path(path).expanduser().resolve()) for name, path in paths.items()}
    import torch
    import torch.distributed as dist
    rank,world=int(os.environ.get("RANK",0)),int(os.environ.get("WORLD_SIZE",1))
    if world>1:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl",timeout=timedelta(minutes=60))
    root = args.output.resolve() if args.output else ROOT / "blind"
    root.mkdir(parents=True, exist_ok=True)
    ids=sorted(read(ROOT/"data/splits.json")["test"])[:450]
    assert len(set(ids))==450
    if rank==0:
        freeze_inputs(root,paths,ids)
    if world>1:
        dist.barrier()
    lock=read(root/"lock.json")
    assert lock["ids"]==ids and lock["paths"]==paths
    torch.manual_seed(SEED)
    engine=Rollouts(tokenizer())
    apis=native["create_apis"](engine.tables)
    raw=read(UP/"data/data.json")
    engine.tasks={k:dict(id=k,apis=apis[k],goals=raw[k]["goal"]["message"]) for k in ids}
    del raw,apis
    local_ids=ids[rank::world]
    memory_file=root/f"memory-rank-{rank}.json"
    peaks=read(memory_file) if memory_file.is_file() else {}
    for name,path in paths.items():
        torch.cuda.reset_peak_memory_stats()
        model=load_policy(path).eval()
        folder=root/name
        folder.mkdir(exist_ok=True)
        for i in range(0,len(local_ids),32):
            keys=[k for k in local_ids[i:i+32] if not (folder/k).is_file()]
            if keys:
                episodes=engine.run(model,keys,False,fast_eval=True)
                peaks[name]={k:max(v,peaks.get(name,{}).get(k,0)) for k,v in memory().items()}
                dump(memory_file,peaks)
                for e in episodes:
                    dump(folder/e["task"]["id"],trace(e))
        del model
        torch.cuda.empty_cache()
    if world>1:
        dist.barrier()
        dist.destroy_process_group()
    if rank!=0:
        return
    from analyze_final_benchmark import summarize

    results = {name: summarize([read(root / name / key) for key in ids]) for name in paths}
    for result in results.values():
        result.pop("failure_examples", None)
    dump(root / "summary.json", results)


if __name__ == "__main__":
    main()
