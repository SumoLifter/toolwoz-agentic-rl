import json
import random
from official import ROOT, SEED, dump, initialize, native, state


def main():
    pool = json.loads((ROOT/"data/grpo_static.json").read_bytes())["ids"]
    tasks = json.loads((ROOT/"data/tasks.json").read_bytes())
    dbs = initialize()
    accepted, rejected = [], []
    for key in pool:
        env = state(tasks[key], dbs)
        for domain in env.apis.values():
            for name, goal in domain["success"].items():
                args = {k:v for k,v in goal["parameters"].items() if not native["test_if_val_is_empty"](v)}
                native["handle_api_calls"](name,args,env)
        (accepted if env.evaluate_apis()[0]==1 else rejected).append(key)
    random.Random(SEED+7).shuffle(accepted)
    dump(ROOT/"data/screen_pool.json",dict(calibration=accepted[:64], candidates=accepted[64:],
                                          oracle_failed=rejected,static_pool=len(pool)))
    print(dict(static=len(pool),oracle_failed=len(rejected),calibration=64,candidates=len(accepted)-64),flush=True)


if __name__=="__main__":
    main()
