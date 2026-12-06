"""Detect the two confirmed dialogue loops used by the offline replay."""
import json
import re

from cross_turn_shadow import RECHECK, changed_request, normalized, similar
from dialogue import parse_call
from invalid_tool_reward import invalid_actions


REJECT = re.compile(r"\b(?:too (?:early|late|expensive)|not (?:suitable|a good fit|interested)|"
                    r"does(?: not|n['’]t) (?:meet|fit|work)|won['’]t work|"
                    r"don['’]t (?:want|like)|do not (?:want|like))\b", re.I)
ACCEPT = re.compile(r"\b(?:go ahead|proceed with|acceptable|can (?:still )?(?:accept|take)|"
                    r"(?:would|['’]d) (?:still )?(?:take|accept))\b", re.I)
CONDITIONAL = re.compile(r"\b(?:if|unless|whether|in case)\b", re.I)
TRAIN_CONSTRAINT = re.compile(r"\b(?:train|departure|arrival|departs?|arrives?|too early|too late)\b", re.I)
OFFER = re.compile(r"\b(?:found|recommend|suggest|(?:would|do) you (?:like|want) to book|"
                   r"(?:meets?|fits?) your|(?:here is|here['’]s) (?:a|an|the))\b", re.I)
ACKNOWLEDGE = re.compile(r"\b(?:unable to find|could(?: not|n['’]t) find|no (?:suitable|other|trains? (?:are |were )?found)|"
                         r"returned an empty|before the (?:desired|requested)|after the (?:desired|requested)|"
                         r"might not be the one|rather than a|does(?: not|n['’]t) (?:arrive|depart))\b", re.I)
TRAIN_ID = re.compile(r"\bTR\d{4}\b", re.I)


def normalized_call(action):
    try:
        call = parse_call(action)
    except (KeyError, TypeError, ValueError):
        call = None
    if call is None:
        return "malformed", action.strip()
    name, args = call
    return name, tuple(sorted((k, " ".join(v.casefold().split())) for k, v in args.items()))


def mention(text, entity):
    return f" {entity} " in f" {normalized(text)} "


def rejection_clauses(text):
    return [clause for clause in re.split(r"(?<=[.!?;])\s+|\n+", text)
            if (match:=REJECT.search(clause)) and not CONDITIONAL.search(clause[:match.start()])]


def candidates(events, invalid=None):
    if invalid is None:
        invalid = invalid_actions(events)
    found, controls = [], []
    known = set()
    offered = set()
    blocked = set()
    previous_tool = None
    user = ""
    previous_reply = ""
    turn = ordinal = -1
    for index, (role, text) in enumerate(events):
        if role == "user":
            user = text
            turn += 1
            explicitly_named = {entity for entity in offered if mention(user, entity)}
            rejects = rejection_clauses(user)
            inferred_train = (offered if len(offered) == 1 and TRAIN_ID.fullmatch(next(iter(offered)))
                              and any(TRAIN_CONSTRAINT.search(clause) for clause in rejects) else set())
            blocked = (explicitly_named or inferred_train) if rejects and not ACCEPT.search(user) else set()
            continue
        if role != "assistant":
            continue
        ordinal += 1
        if index + 1 < len(events) and events[index+1][0] == "tool":
            sig = normalized_call(text)
            value = events[index+1][1]
            name = sig[0]
            is_empty = name.startswith("search_") and value == "[]"
            current = dict(index=index, action=ordinal, turn=turn, sig=sig, user=user, call=text, result=value,
                           is_empty=is_empty, invalid=ordinal in invalid, streak=1)
            prev = previous_tool
            if prev is not None and current["invalid"] and prev["invalid"] and sig == prev["sig"]:
                found.append(dict(kind="repeat_invalid", action=ordinal, index=index, user=user,
                                  reply=text, previous=prev["call"], result=value))
            if prev is not None and current["invalid"] and prev["invalid"] and sig != prev["sig"]:
                controls.append(dict(kind="invalid_revised", action=ordinal, index=index, user=user,
                                     reply=text, previous=prev["call"], result=value))
            if prev is not None and is_empty and prev["is_empty"] and name == prev["sig"][0]:
                details = dict(action=ordinal,index=index,user=user,reply=text,previous=prev["call"],
                               previous_user=prev["user"], result=value)
                if sig != prev["sig"]:
                    controls.append(dict(kind="empty_revised", **details))
                elif turn == prev["turn"] + 1:
                    current["streak"] = prev["streak"]+1
                    if current["streak"] >= 3:
                        if RECHECK.search(user):
                            label = "empty_explicit_recheck"
                        elif changed_request(prev["user"], user) or similar(normalized(prev["user"]), normalized(user)) < .80:
                            label = "empty_changed_or_unclear_request"
                        else:
                            label = "empty_cross_turn"
                        (found if label == "empty_cross_turn" else controls).append(dict(kind=label, **details))
                elif turn == prev["turn"]:
                    current["streak"] = prev["streak"]
            if not value.startswith("Invalid tool call."):
                result = json.loads(value)
                if isinstance(result, list):
                    for entry in result:
                        if not isinstance(entry, dict):
                            continue
                        entity = entry.get("trainID") or entry.get("name")
                        if entity and len(normalized(entity)) >= 5:
                            known.add(normalized(entity))
            previous_tool = current
            continue
        if "<tool_call" in text or "</tool_call>" in text:
            continue
        mentions = {entity for entity in known if mention(text, entity)}
        repeated = {entity for entity in blocked if mention(text, entity)}
        if repeated:
            supported = (bool(OFFER.search(text)) and not REJECT.search(text)
                         and not ACKNOWLEDGE.search(text) and mentions == repeated)
            (found if supported else controls).append(dict(kind="offer_rejected" if supported else "rejected_mention_only",
                action=ordinal,index=index,user=user,reply=text,previous=previous_reply,entity=sorted(repeated)))
        offered = mentions if OFFER.search(text) and not REJECT.search(text) else set()
        previous_reply = text
    return found, controls


def penalty_actions(events):
    """Keep invalid-tool penalties and add only the two reviewed dialogue penalties."""
    invalid = invalid_actions(events)
    flags, _ = candidates(events, invalid)
    loop = {item["action"] for item in flags if item["kind"] in {"offer_rejected", "empty_cross_turn"}}
    return invalid | loop
