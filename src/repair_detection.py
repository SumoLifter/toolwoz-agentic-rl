"""Identify verified recovery after a rejected ToolWOZ action."""
import json
from math import isclose
import re

from dialogue import parse_call
from invalid_tool_reward import invalid_actions
from official import native, state


TOOL_MARKS = re.compile(r"(?:\s|</?(?:tool_call|think)>)*\Z")
WRAPPED_CALL = re.compile(r"\s*<tool_call>\s*(.*?)\s*</tool_call>\s*\Z",re.S)
BOOK_INTENT = re.compile(r"\b(?:please (?:go ahead and )?(?:book|reserve)|"
                         r"(?:i need|i want|i would like|i['’]d like) to (?:book|reserve)|"
                         r"go ahead and (?:book|reserve)|proceed with (?:the )?booking|let['’]s (?:book|reserve))\b", re.I)
REFERENCE_REQUEST = re.compile(r"\b(?:give|provide|share|send)\b[^.!?]{0,65}\breference(?: number)?\b", re.I)
FALLBACK_CLAUSE = re.compile(r"\b(?:otherwise|if (?:not|that fails|it fails|that does not work))\b", re.I)
WEEKDAY = re.compile(r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", re.I)
BOOK_FIELDS = {"people", "day", "stay", "time", "trainID"}


def key_signature(value):
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def value_signature(value):
    if isinstance(value, (str, int)) and not isinstance(value, bool):
        return " ".join(str(value).casefold().split())
    return None


def call_payload(text):
    start = text.find("{")
    if start == -1 or not TOOL_MARKS.fullmatch(text[:start]):
        return None
    try:
        value, end = json.JSONDecoder().raw_decode(text, idx=start)
    except json.JSONDecodeError:
        return None
    if not TOOL_MARKS.fullmatch(text[end:]):
        return None
    if not isinstance(value, dict) or not isinstance(value.get("name"), str) or not isinstance(value.get("arguments"), dict):
        return None
    return value["name"].strip().casefold(), value["arguments"]


def rejected_signature(text):
    """Ignore JSON formatting while preserving every field, value and value type."""
    match = WRAPPED_CALL.fullmatch(text)
    if match:
        try:
            value = json.loads(match[1])
        except json.JSONDecodeError:
            pass
        else:
            return "wrapped_json", json.dumps(value,sort_keys=True,ensure_ascii=True)
    return "raw", text.strip()


def shape(rejected, accepted_name, accepted_args, user):
    if rejected is None:
        return "unreadable_rejection", None
    old_name, old_args = rejected
    old_action, _, old_domain = old_name.partition("_")
    action, domain = accepted_name.split("_", 1)
    new = {key_signature(k): value_signature(v) for k,v in accepted_args.items()}
    old = {key_signature(k): value_signature(v) for k,v in old_args.items()}
    if len(old) != len(old_args) or any(v is None for v in old.values()):
        return "ambiguous_argument", None
    if old_name == accepted_name:
        allowed = {key_signature(k) for k in native["valid_apis"][accepted_name]["parameters"]}
        if accepted_name=="book_hotel" and "name" not in old and old.get("hotel")==new.get("name") and "hotel" in old:
            old["name"] = old.pop("hotel")
        if (accepted_name=="search_restaurant" and "food" not in old and "type" in old
                and old["type"] not in {"restaurant", "hotel", "attraction"} and old["type"]==new.get("food")):
            old["food"] = old.pop("type")
        if any(new.get(key) != value for key,value in old.items() if key in allowed):
            return "changed_supported_argument", None
        if new.keys() - old.keys():
            return "added_argument", None
        dropped = {key:value for key,value in old.items() if key not in new}
        if action=="book" and REFERENCE_REQUEST.search(user):
            dropped.pop("reference", None)
            dropped.pop("referencenumber", None)
        return "same_tool_schema_repair", dropped
    if old_action=="search" and action=="book" and old_domain==domain:
        expected = {key_signature(k) for k in native["valid_apis"][accepted_name]["parameters"]}
        book_only = {key_signature(k) for k in BOOK_FIELDS} & expected
        if expected and expected<=new.keys()<=old.keys() and book_only & new.keys() and all(old[k]==v for k,v in new.items()):
            return "search_to_booking_same_details", {key:value for key,value in old.items() if key not in new}
    if old_action=="book" and action=="search" and old_domain==domain and old==new:
        booking_keys = {key_signature(k) for k in native["valid_apis"].get(old_name, {}).get("parameters", [])}
        if len(new.keys()-booking_keys)>=2 and not (new.keys() & {"people", "stay", "time", "trainid"}):
            return "booking_to_required_search", {}
    return "changed_tool_or_intent", None


def dropped_constraints_preserved(dropped, result, known):
    entities = result if isinstance(result, list) else known
    values = {key_signature(k): value_signature(v) for item in entities for k,v in item.items()}
    return all(native["test_if_val_is_empty"](v) or values.get(k)==v for k,v in dropped.items())


def booking_authorized(user):
    if re.search(r"\b(?:only|just) (?:check|confirm|see|find out)\b[^.!?]{0,65}\bavailab", user, re.I):
        return False
    return bool(BOOK_INTENT.search(user) or (re.search(r"\binterested in booking\b", user, re.I) and REFERENCE_REQUEST.search(user)))


def train_constraints_hold(hit):
    if hit["tool"] != "search_train" or not hit["result"]:
        return True
    args = hit["arguments"]
    primary, *fallback = FALLBACK_CLAUSE.split(hit["user"], maxsplit=1)
    weekdays = {day.casefold() for day in WEEKDAY.findall(primary)}
    if fallback and len(weekdays)==1 and "day" in args and args["day"].casefold() not in weekdays:
        return False

    def minutes(value):
        hour, minute = value.split(":")
        return int(hour)*60+int(minute)

    if args.get("arriveBy") and re.fullmatch(r"\d{1,2}:\d{2}",args["arriveBy"]):
        limit = minutes(args["arriveBy"])
        for record in hit["result"]:
            if not all(re.fullmatch(r"\d{1,2}:\d{2}",record.get(field, "")) for field in ("leaveAt","arriveBy")):
                return False
            departure, arrival = minutes(record["leaveAt"]), minutes(record["arriveBy"])
            if arrival<departure:
                arrival += 24*60
            if arrival>limit:
                return False
    return True


def later_booking_keeps_constraints(hit, later_calls):
    """A valid search may leave booking parameters for a real booking in that turn."""
    if not hit["tool"].startswith("search_") or not hit["dropped"] or not hit["result"]:
        return False
    target = hit["tool"].replace("search_", "book_", 1)
    allowed = {key_signature(k) for k in native["valid_apis"].get(target,{}).get("parameters",[])}
    if not hit["dropped"].keys()<=allowed & {key_signature(k) for k in BOOK_FIELDS}:
        return False
    if not booking_authorized(hit["user"]):
        return False
    entity_field = "trainID" if target=="book_train" else "name"
    names = {value_signature(item.get(entity_field)) for item in hit["result"]}
    for turn,ordinal,tool,args,result,gained in later_calls:
        if (turn!=hit["turn"] or ordinal<=hit["action"] or tool!=target or result.get("success") is not True
                or target not in gained or value_signature(args.get(entity_field)) not in names):
            continue
        actual = {key_signature(k):value_signature(v) for k,v in args.items()}
        if all(actual.get(k)==v for k,v in hit["dropped"].items()):
            return True
    return False


def recovery_events(events, task, invalid):
    env = state(task, None)
    goals = {tool for section in task["apis"].values() for tool in section["success"]}
    remaining = goals.copy()
    prior = {}
    candidates, rejected, bookings, repeats = [], [], [], []
    invalid_chains = turn = 0
    ordinal = -1
    user = ""
    for index, (role,text) in enumerate(events):
        if role == "user":
            rejected = []
            turn += 1
            user = text
        if role != "assistant":
            continue
        ordinal += 1
        if index+1==len(events) or events[index+1][0]!="tool":
            rejected = []
            continue
        observation = events[index+1][1]
        if ordinal in invalid:
            if not rejected:
                invalid_chains += 1
            sig = rejected_signature(text)
            if rejected and sig==rejected[-1][2]:
                repeats.append(dict(turn=turn, action=ordinal, previous_action=rejected[-1][0],
                                    call=text, previous_call=rejected[-1][1], user=user))
            rejected.append((ordinal,text,sig))
            continue
        if observation.startswith("Invalid tool call."):
            # An execution failure without a confirmed schema rejection supplies no local signal.
            rejected = []
            continue
        tool,args = parse_call(text)
        result = json.loads(observation)
        env.add_api_call(tool,args,result)
        _, missed = env.evaluate_apis()
        pending = {next(iter(m)) for m in missed}
        gained = remaining-pending
        remaining = pending
        if isinstance(result,dict):
            bookings.append((turn,ordinal,tool,args,result,gained))
        if rejected:
            outcome = "empty_search" if result==[] else "failed_booking" if isinstance(result,dict) and result.get("success") is not True else "returned_result"
            first = call_payload(rejected[0][1])
            reason,dropped = shape(first,tool,args,user)
            if isinstance(result,dict):
                entity = args.get("trainID") or args.get("name") or ""
                known = prior.get((tool.split("_")[1], value_signature(entity)), [])
            else:
                known = []
            kept = dropped is not None and dropped_constraints_preserved(dropped,result,known)
            authorized = not isinstance(result,dict) or booking_authorized(user)
            candidates.append(dict(turn=turn, action=ordinal, user=user, first_rejected_action=rejected[0][0],
                                   first_rejected=rejected[0][1], last_rejected=rejected[-1][1],
                                   rejections=len(rejected), arguments=args, tool=tool,
                                   result=result, newly_credited=sorted(gained), outcome=outcome,
                                   shape=reason, dropped=dropped, retained_conditions=kept,
                                   booking_authorized=authorized, prior_entity=known))
            rejected = []
        if isinstance(result,list):
            for item in result:
                entity = item.get("trainID") or item.get("name")
                if entity:
                    prior[(tool.split("_")[1], value_signature(entity))] = [item]
    for hit in candidates:
        verified_later = later_booking_keeps_constraints(hit,bookings)
        hit["verified_in_later_booking"] = verified_later
        hit["train_constraints_hold"] = train_constraints_hold(hit)
        hit["strict"] = bool((hit["retained_conditions"] or verified_later) and hit["booking_authorized"]
                             and hit["train_constraints_hold"] and hit["newly_credited"] and hit["outcome"]=="returned_result")
    coverage, missed = env.evaluate_apis()
    return dict(chains=invalid_chains, candidates=candidates, repeats=repeats, coverage=coverage,
                missed=sorted(next(iter(goal)) for goal in missed))


def scan(row, task):
    invalid = invalid_actions(row["events"])
    result = recovery_events(row["events"],task,invalid)
    assert isclose(result["coverage"],row["coverage"]) and (result["coverage"]==1)==bool(row["success"])
    assert result["missed"]==sorted(row["missed"])
    assert len(invalid)==row["bad_calls"]
    return len(invalid), result["chains"], result["candidates"]


def disposition(hit):
    if hit["outcome"] != "returned_result":
        return hit["outcome"]
    if hit["dropped"] is None:
        return hit["shape"]
    if not hit["booking_authorized"]:
        return "booking_without_clear_confirmation"
    if not (hit["retained_conditions"] or hit["verified_in_later_booking"]):
        return "lost_unverified_condition"
    if not hit["train_constraints_hold"]:
        return "train_conditions_not_met"
    if not hit["newly_credited"]:
        return "no_new_goal_credit"
    return "verified_progress"
