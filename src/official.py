"""Run the upstream ToolWOZ database and scorer without its unused API clients."""
import ast
import json
import os
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get("TOOLWOZ_ROOT", "runs/toolwoz")).expanduser().resolve()
UP = Path(os.environ.get("TOOLWOZ_UPSTREAM", ROOT / "upstream")).expanduser().resolve()
SEED = 120426
if not (UP / "data/tools.json").is_file():
    raise FileNotFoundError(f"ToolWOZ checkout missing at {UP}. See docs/reproduce.md.")
SCHEMA = json.loads((UP / "data/tools.json").read_text())
TOOLS = [tool for tool in SCHEMA if tool["function"]["name"] != "book_attraction"]
NAMES = {tool["function"]["name"] for tool in TOOLS}
SYSTEM = ("Help the customer find and book travel services. Ask for missing details when needed. "
          "If the customer changes a requirement, use the latest one. Use the available tools to "
          "check information and make bookings. Only confirm a booking after the tool reports success.")


def upstream_functions(filename, names, namespace):
    path = UP / "josh_train" / filename
    tree = ast.parse(path.read_text())
    tree.body = [node for node in tree.body if getattr(node, "name", None) in names]
    assert {node.name for node in tree.body} == set(names)
    exec(compile(tree, str(path), "exec"), namespace)


defs = json.loads((UP / "data/valid_api_defs.json").read_text())
native = dict(json=json, pd=pd, valid_apis={k: v for d in defs.values() for k, v in d.items()})
upstream_functions("utils.py", ["create_dbs", "filter_dbs", "test_if_val_is_empty", "queryDataBase",
                               "validate_api_call", "_serve_search_result_calls", "_handle_api_calls",
                               "handle_api_calls", "create_apis", "is_subset"], native)
upstream_functions("conversation_types/conversation_state.py", ["Conversation"], native)


def initialize():
    os.chdir(UP)
    dbs = native["create_dbs"]()
    query = native["queryDataBase"]

    @lru_cache(maxsize=1024)
    def cached(domain, arguments):
        return query(domain, dict(arguments), dbs)

    native["queryDataBase"] = lambda domain, args, db: cached(domain, tuple(sorted(args.items())))
    return dbs


def state(task, dbs):
    # Conversation creates identical read-only tables per episode. Its filter_dbs
    # returns a copy which upstream does not assign. Share the original tables.
    result = native["Conversation"].__new__(native["Conversation"])
    result.dbs, result.apis, result.called_apis = dbs, task["apis"], []
    result.convo_key = task["id"]
    return result


def dump(path, value):
    temp = path.with_name(path.name + ".partial")
    temp.write_text(json.dumps(value, ensure_ascii=False))
    temp.replace(path)


if __name__ == "__main__":
    dbs = initialize()
    apis = native["create_apis"](dbs)
    import random
    with open("data/data.json") as f:
        data = json.load(f)
    vint = set(Path("data/valListFile.json").read_text().split())
    tint = set(Path("data/testListFile.json").read_text().split())
    sets = {"train": sorted(set(apis) - vint - tint), "validation": sorted(set(apis) & vint),
            "test": sorted(set(apis) & tint)}
    dump(ROOT / "data/splits.json", sets)
    # Keep test IDs sealed. No goals or test dialogue content is serialized.
    tasks = {}
    for key in sets["train"] + sets["validation"]:
        for domain in apis[key].values():
            for category in ("success", "failure"):
                for name, goal in domain[category].items():
                    if name.startswith("search_"):
                        goal.pop("returns", None)  # scoring and execution query live tables
        tasks[key] = dict(id=key, apis=apis[key], goals=data[key]["goal"]["message"])
    dump(ROOT / "data/tasks.json", tasks)
    print({split: len(ids) for split, ids in sets.items()}, flush=True)
