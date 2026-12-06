"""Small supplement of state-verified demonstrations using training goals only."""
from dialogue import call_text, compact, WINDOW, LIMIT
from official import native, state

FIELDS = {"area":"part of town", "pricerange":"price range", "arriveBy":"latest arrival time",
          "leaveAt":"earliest departure time", "people":"number of people", "stay":"number of nights",
          "type":"type of place", "stars":"star rating"}


def details(params):
    return ", ".join(f"{FIELDS.get(k,k)}: {v}" for k,v in params.items())


def grounded_demo(task, dbs, fmt):
    env = state(task, dbs)
    events = []
    for domain, section in task["apis"].items():
        goals = section["success"]
        if section["failure"] or "search_"+domain not in goals:
            return None
        name = "search_"+domain
        params = {k:v for k,v in goals[name]["parameters"].items() if not native["test_if_val_is_empty"](v)}
        noun = {"train":"train", "hotel":"place to stay", "restaurant":"restaurant", "attraction":"place to visit"}[domain]
        events.extend([["user", "Could you help me find a "+noun+"?"],
                       ["assistant", "Of course. What preferences should I use for the search?"],
                       ["user", "Here are my preferences. "+details(params)+"."]])
        result = native["handle_api_calls"](name, params, env)
        if not isinstance(result,list) or not result:
            return None
        events.extend([["assistant", call_text(name, params)], ["tool", compact(result)]])
        identity = "trainID" if domain == "train" else "name"
        item = result[0]
        requested = {k:item[k] for k in section["requests"] if k in item}
        events.append(["assistant", f"I found {item[identity]}." + (" " + details(requested)+"." if requested else "")])
        name = "book_"+domain
        if name in goals:
            args = {k:v for k,v in goals[name]["parameters"].items() if not native["test_if_val_is_empty"](v)}
            disclosed = {k:v for k,v in args.items() if k != identity}
            events.append(["user", "Please book that one. "+details(disclosed)+"."])
            args[identity] = item[identity]
            result = native["handle_api_calls"](name, args, env)
            if not result.get("success"):
                return None
            events.extend([["assistant", call_text(name, args)], ["tool", compact(result)],
                           ["assistant", "The booking was successful. Your reference is "+str(result["return"].get("reference",""))+"."]])
    if not events or env.evaluate_apis()[0] != 1:
        return None
    if any(len(fmt.encode(t))+1>LIMIT for r,t in events if r=="assistant"):
        return None
    ids, _ = fmt.supervised(events)
    if len(ids) <= WINDOW:
        return dict(id=task["id"], events=events, tokens=len(ids), errors=0, source="grounded_template")
