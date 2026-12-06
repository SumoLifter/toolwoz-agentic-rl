"""Summarize frozen, complete ToolWOZ benchmark trajectories."""
import argparse
from collections import Counter
import json
from math import comb, sqrt
from pathlib import Path


def wilson(correct, total):
    z = 1.959963984540054
    rate = correct / total
    scale = 1 + z * z / total
    center = (rate + z * z / (2 * total)) / scale
    radius = z * sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / scale
    return [center - radius, center + radius]


def summarize(rows):
    endings = Counter(row['end'] for row in rows)
    calls = sum(role == 'tool' for row in rows for role, _ in row['events'])
    invalid = sum(row['bad_calls'] for row in rows)
    successes = sum(row['success'] for row in rows)
    assert all(row['success'] == int(row['coverage'] == 1) for row in rows)
    flagged = []
    for row in rows:
        tools = [(row['events'][i - 1][1], text) for i, (role, text) in enumerate(row['events']) if role == 'tool']
        repeated = sum(a == b for a, b in zip(tools, tools[1:]))
        if not row['success'] and (repeated or row['bad_calls']):
            flagged.append({'id': row['id'], 'success': row['success'], 'coverage': row['coverage'],
                            'missed': row['missed'], 'invalid_calls': row['bad_calls'],
                            'adjacent_identical_tool_results': repeated, 'end': row['end']})
    flagged.sort(key=lambda row: (row['invalid_calls'], row['adjacent_identical_tool_results']), reverse=True)
    return {'n': len(rows), 'success': successes, 'success_rate': successes / len(rows),
            'success_wilson_95': wilson(successes, len(rows)),
            'coverage': sum(row['coverage'] for row in rows) / len(rows),
            'mean_assistant_tokens': sum(row['action_tokens'] for row in rows) / len(rows),
            'tool_calls': calls, 'invalid_calls': invalid, 'invalid_rate': invalid / calls if calls else 0,
            'endings': dict(endings), 'failure_examples': flagged[:12]}


def pair(base, other):
    assert [r['id'] for r in base] == [r['id'] for r in other]
    gained = [b['id'] for a, b in zip(base, other) if b['success'] > a['success']]
    lost = [b['id'] for a, b in zip(base, other) if b['success'] < a['success']]
    n = len(gained) + len(lost)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(len(gained), len(lost)) + 1)) / 2**n) if n else 1.0
    same_opening = sum(bool(a['events']) and bool(b['events']) and a['events'][0] == b['events'][0]
                       for a, b in zip(base, other))
    return {'gained': gained, 'lost': lost, 'exact_mcnemar_p': p, 'same_opening': same_opening}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Evaluation directory containing lock.json")
    parser.add_argument("--reference", default="sft", help="Model label for paired comparisons")
    args = parser.parse_args()
    root = args.directory
    lock = json.loads((root / "lock.json").read_bytes())
    ids = lock["ids"]
    assert len(ids) == len(set(ids)) == 450
    if args.reference not in lock["paths"]:
        parser.error("--reference must be a label in the frozen model list")
    all_rows = {}
    for name in lock["paths"]:
        rows = [json.loads((root / name / key).read_bytes()) for key in ids]
        assert [row["id"] for row in rows] == ids
        all_rows[name] = rows
    models = {name: summarize(rows) for name, rows in all_rows.items()}
    for metrics in models.values():
        metrics.pop("failure_examples")
    paired = {}
    reference = all_rows[args.reference]
    for name, rows in all_rows.items():
        if name == args.reference:
            continue
        comparison = pair(reference, rows)
        comparison["gained"] = len(comparison["gained"])
        comparison["lost"] = len(comparison["lost"])
        paired[name] = comparison
    result = dict(ids_count=len(ids), reference=args.reference, models=models, paired=paired)
    (root / "analysis.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
