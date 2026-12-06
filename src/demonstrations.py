import collections
import json
import random
import re
import zipfile

from transformers import AutoTokenizer
from dialogue import Format, LIMIT, MODEL, WINDOW, call_text, compact
from official import NAMES, ROOT, SEED, UP, dump, initialize, native, state


def convert(history, task, tables):
    env = state(task, tables)
    events, errors, calls = [], 0, 0
    for m in history:
        text = m["content"].strip()
        if m["role"] == "user":
            if text.startswith("APIRETURN"):
                continue
            if not text or "<|im_" in text:
                return None
            events.append(["user", text])
            continue
        matches = re.findall(r"\b(APICALL(?=\s*\{)|SPEAK)\s+(.+?)(?=<COMMAND_END>|$)", text, re.S)
        if not matches:
            errors += 1
            continue
        kind, body = matches[0]
        if kind == "SPEAK":
            msg = body.split("\n\n**Note:")[0].strip()
            if msg and not any(x in msg for x in ("<|im_", "APIRETURN", "APICALL", "THOUGHTS")):
                events.append(["assistant", msg])
            continue
        try:
            api, _ = json.JSONDecoder().raw_decode(body.lstrip())
            name, args = api["name"], api["parameters"]
            if name not in NAMES or not isinstance(args, dict) or not all(isinstance(v, str) for v in args.values()):
                raise ValueError
            args = {k: v for k,v in args.items() if not native["test_if_val_is_empty"](v)}
            if not native["validate_api_call"](name, args):
                raise ValueError
            result = native["handle_api_calls"](name, args, env)
            events.extend([["assistant", call_text(name, args)], ["tool", compact(result)]])
            calls += 1
        except (ValueError, KeyError, TypeError):
            errors += 1
    if not calls or not any(role == "user" for role,_ in events):
        return None
    return events, errors, env.evaluate_apis()[0]


def main():
    tables = initialize()
    tasks = json.loads((ROOT / "data/tasks.json").read_bytes())
    split = json.loads((ROOT / "data/splits.json").read_bytes())
    eligible = json.loads((ROOT / "data/eligible.json").read_bytes())
    allowed = set(eligible["sft"])
    rng = random.Random(SEED)
    fmt = Format(AutoTokenizer.from_pretrained(MODEL, local_files_only=True))
    accepted = []
    stats = collections.Counter()
    with zipfile.ZipFile(UP / "data/llama3-josh-toolwoz-for-KTO.zip") as archive:
        names = sorted(n for n in archive.namelist() if n.endswith(".json"))
        rng.shuffle(names)
        for n in names:
            key = n.rsplit("/", 1)[-1].removeprefix("sim_")
            if key not in allowed:
                continue
            record = json.load(archive.open(n))
            if not record["100_percent_reached"]:
                continue
            paths = [(selected, h) for h, good, selected in record["training_paths"] if good and h]
            best = None
            for selected, h in sorted(paths, key=lambda p:(p[0],len(p[1])), reverse=True):
                converted = convert(h, tasks[key], tables)
                if not converted:
                    continue
                events, errors, coverage = converted
                ids, labels = fmt.supervised(events)
                if len(ids) > WINDOW:
                    stats["long_path"] += 1
                    continue
                if all(x == -100 for x in labels):
                    continue
                row = dict(id=key, events=events, tokens=len(ids), errors=errors, source="released_josh",
                           replay_coverage=coverage)
                if best is None or coverage > best["replay_coverage"]:
                    best = row
                if coverage == 1:
                    break
            if best is None:
                # Retain an authentic clarification example if none of the source
                # tool calls can be replayed. Do not teach an unverified booking.
                hist = record["internal_messages"][0]
                pair = hist[:2]
                if [m["role"] for m in pair] != ["user","assistant"] or "?" not in pair[1]["content"]:
                    raise RuntimeError(f"no usable released decision for {key}")
                events = [[m["role"],m["content"]] for m in pair]
                ids, labels = fmt.supervised(events)
                assert any(x != -100 for x in labels)
                best = dict(id=key, events=events, tokens=len(ids), errors=0, source="released_clarification",
                            replay_coverage=0)
            accepted.append(best)
    demos = accepted
    assert {r["id"] for r in demos} == allowed
    from oracle import grounded_demo
    validation = list(eligible["validation"])
    rng.shuffle(validation)
    held = []
    for key in validation[64:]:
        row = grounded_demo(tasks[key], tables, fmt)
        if row:
            held.append(row)
        if len(held) == 48:
            break
    assert len(held)==48
    remaining = sorted(set(eligible["train"]) - allowed)
    rng.shuffle(remaining)
    for name, group in [("sft", demos), ("sft_holdout", held), ("calibration", remaining[:64]),
                        ("grpo", remaining[64:]), ("development", validation[:64])]:
        dump(ROOT / ("data/" + name + ".json"), group)
    summary = dict(sft=len(demos), sft_holdout=len(held), calibration=64, grpo_pool=len(remaining)-64,
                   official_validation=len(split["validation"]), online_dev=64, official_test=len(split["test"]),
                   final_test=450, max_tokens=max(x["tokens"] for x in demos), qualified=len(accepted),
                   sft_assistant_turns=sum(r=="assistant" for x in demos for r,t in x["events"]),
                   sft_with_parse_skips=sum(x["errors"]>0 for x in demos),
                   fully_replayed=sum(r["replay_coverage"]==1 for r in demos),
                   sources=dict(collections.Counter(x["source"] for x in demos)))
    dump(ROOT / "data/manifest.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
