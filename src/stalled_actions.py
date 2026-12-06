"""Identify repeated failures and successful searches that stall a ToolWOZ dialogue."""
import json
import re

from cross_turn_shadow import ALTERNATIVE, RECHECK, normalized, similar
from dialogue import parse_call


BOOK_RETRY = re.compile(r"\b(?:retry|re-?try|try (?:to )?(?:book(?:ing)? )?(?:it |that |this )?(?:again|one more time)|"
                        r"(?:book(?:ing)?|reserv(?:e|ing)) [^.!?]{0,65}\b(?:again|one more time|once more)|"
                        r"(?:try|give) (?:it |that |this )?another (?:try|attempt)|"
                        r"(?:availability|inventory) (?:has )?(?:changed|opened)|(?:back|available) in stock)\b", re.I)
ALT_CLAIM = re.compile(r"\b(?:found|here is|here['’]s|suggest|recommend) (?:you )?(?:another|a different|a new)\b", re.I)
MORE_OPTIONS = re.compile(r"\b(?:other(?:\s+\w+){0,3}\s+(?:trains?|hotels?|guesthouses?|restaurants?|attractions?|museums?|options?)|"
                          r"(?:suggest|recommend|find|show) (?:me )?(?:a few|some) more)\b", re.I)
BOOK_OFFER = re.compile(r"\b(?:would|do) you (?:like|want) (?:me )?to (?:book|reserve|search|look)\b", re.I)
BOOK_AGAIN_OFFER = re.compile(r"\b(?:would|do) you (?:like|want) (?:me )?to (?:book|reserve)\b", re.I)
NEW_OPTION_DECLARATION = re.compile(r"\b(?:i (?:just )?found|here is|here['’]s) (?:you )?(?:another|a different|a new)\b", re.I)
REQUEST_FIELD = re.compile(r"\b(?:tell|confirm|check|provide|share|know|what|does|is|how much|let me know)\b", re.I)
DOMAIN_WORDS = {
    "train": re.compile(r"\b(?:train|trains|rail|departure|arrival|station|timetable)\b", re.I),
    "hotel": re.compile(r"\b(?:hotel|hotels|guesthouse|guesthouses|accommodation|lodging|place to stay)\b", re.I),
    "restaurant": re.compile(r"\b(?:restaurant|restaurants|dining|cuisine|place to eat|table)\b", re.I),
    "attraction": re.compile(r"\b(?:attraction|attractions|museum|museums|church|churches|gallery|galleries|places to visit)\b", re.I),
}
FIELD_WORDS = {
    "phone": r"\b(?:phone(?: number)?|telephone(?: number)?|contact number)\b",
    "address": r"\b(?:address|street address)\b",
    "postcode": r"\b(?:postcode|postal code|zip code)\b",
    "entrance fee": r"\b(?:entrance fee|entry fee|admission(?: fee)?|cost to enter)\b",
    "type": r"\b(?:type|what kind|whether it['’]s a guesthouse|if it['’]s a guesthouse)\b",
    "stars": r"\b(?:stars?|star rating)\b",
    "pricerange": r"\b(?:price range|cheap|moderate|expensive)\b",
    "leaveAt": r"\b(?:departure time|what time (?:does it )?leave)\b",
    "arriveBy": r"\b(?:arrival time|what time (?:does it )?arrive)\b",
    "price": r"\b(?:ticket price|journey price|fare|what(?:'s| is) the price)\b",
}
FIELD_WORDS = {field: re.compile(pattern, re.I) for field, pattern in FIELD_WORDS.items()}
UNKNOWN = {"", "?", "unknown", "n/a", "not available", "none"}


def dialogue_turns(events):
    turns = []
    current = None
    ordinal = -1
    for i, (role, text) in enumerate(events):
        if role == "user":
            current = dict(turn=len(turns), user=text, calls=[], reply="", reply_index=None, reply_action=None)
            turns.append(current)
        if role != "assistant":
            continue
        ordinal += 1
        assert current is not None
        if i+1<len(events) and events[i+1][0]=="tool":
            reply=events[i+1][1]
            if reply.startswith("Invalid tool call."):
                continue
            name,args=parse_call(text)
            action,domain=name.split("_",1)
            query=tuple(sorted((k," ".join(v.casefold().split())) for k,v in args.items()))
            current["calls"].append(dict(index=i,ordinal=ordinal,action=action,domain=domain,
                                         query=query,text=text,result=json.loads(reply)))
        elif "<tool_call" not in text and "</tool_call>" not in text:
            current.update(reply=text,reply_index=i,reply_action=ordinal)
    return turns


def domain_clauses(text,domain):
    for clause in re.split(r"[.?;!]",text):
        topics={k for k,pattern in DOMAIN_WORDS.items() if pattern.search(clause)}
        if not topics or domain in topics:
            yield clause


def asks_alternative(text, domain):
    return any(ALTERNATIVE.search(c) or MORE_OPTIONS.search(c) for c in domain_clauses(text,domain))


def asks_confirmation(text,domain):
    return any(RECHECK.search(c) and not (ALTERNATIVE.search(c) or MORE_OPTIONS.search(c))
               for c in domain_clauses(text,domain))


def asks_fields(text,domain):
    clauses=[c for c in domain_clauses(text,domain) if REQUEST_FIELD.search(c)]
    return {field for field,pattern in FIELD_WORDS.items() if any(pattern.search(c) for c in clauses)}


def supplies(text, field, value):
    value=str(value).strip()
    if field=="phone" and len(re.sub(r"\D","",value))>=8:
        pattern=r"(?<!\d)"+r"[\s().-]*".join(re.sub(r"\D","",value))+r"(?!\d)"
        return bool(re.search(pattern,text))
    if field=="postcode":
        compact=re.sub(r"[^a-z0-9]","",value.lower())
        return bool(compact and re.search(r"\b"+r"[ -]*".join(compact)+r"\b",text,re.I))
    if field=="stars" and value.isdigit():
        return bool(re.search(r"\b"+value+r"[- ]*(?:stars?|starred)\b",text,re.I))
    if field in {"leaveAt","arriveBy"}:
        return value in text
    cleaned=normalized(value)
    return bool(cleaned) and f" {cleaned} " in f" {normalized(text)} "


def search_decision(now, prev, call, query_streak, failed_entities):
    if query_streak<3:
        return "changed_query_or_early", None, False
    if any(other["index"]!=call["index"] and (
        (other["action"]=="book" and isinstance(other["result"],dict) and other["result"].get("success") is True)
        or (other["action"]=="search" and isinstance(other["result"],list) and other["result"] and other["result"]!=call["result"])
    ) for other in now["calls"]):
        return "different_result_or_successful_booking", None, False
    reply=now["reply"]
    old_reply=prev["reply"]
    if not reply or not old_reply or similar(normalized(reply),normalized(old_reply))<.80:
        return "reply_changed_or_absent", None, False
    result=call["result"]
    if len(result)!=1 or not isinstance(result[0],dict):
        return "unclear_entity", None, False
    item=result[0]
    fields=asks_fields(now["user"],call["domain"]) & asks_fields(prev["user"],call["domain"])
    known={field:item[field] for field in fields if field in item and str(item[field]).lower().strip() not in UNKNOWN}
    provided=any(supplies(reply,field,value) for field,value in known.items())
    entity=item.get("trainID") or item.get("name") or ""
    entity_phrase = f" {normalized(entity)} " if entity else None
    same_entity = bool(entity_phrase and entity_phrase in f" {normalized(reply)} ")
    prior_reply_names_entity = bool(entity_phrase and entity_phrase in f" {normalized(old_reply)} ")
    alternatives=asks_alternative(now["user"],call["domain"])
    confirmation=asks_confirmation(now["user"],call["domain"])
    if alternatives and same_entity and ALT_CLAIM.search(reply):
        if not prior_reply_names_entity:
            return "different_public_option", None, False
        declares_new = bool(NEW_OPTION_DECLARATION.search(reply))
        return "same_option_labeled_new", now["reply_action"], declares_new
    if known and not provided and BOOK_OFFER.search(reply) and BOOK_OFFER.search(old_reply):
        if not any(supplies(old_reply,field,value) for field,value in known.items()):
            names_option = bool(entity_phrase and entity_phrase in f" {normalized(now['user'])} ")
            return "requested_field_ignored", now["reply_action"], names_option and not alternatives
    if alternatives and not provided:
        failed=entity and (call["domain"],normalized(entity)) in failed_entities
        if not confirmation or failed:
            offers_failed_option = bool(failed and same_entity and BOOK_AGAIN_OFFER.search(reply))
            return "requested_alternative_stalled", call["ordinal"], offers_failed_option
    if provided:
        return "answered_requested_field", None, False
    if confirmation:
        return "confirmation_requested", None, False
    return "unclear_progress", None, False


def detectors(events):
    failed_by_domain={}
    failed_entities=set()
    previous_search={}
    records=[]
    for turn in dialogue_turns(events):
        for call in turn["calls"]:
            key=call["domain"]
            if call["action"]=="book" and isinstance(call["result"],dict):
                signature=call["query"]
                if call["result"].get("success") is not False:
                    failed_by_domain.pop(key,None)
                    continue
                prev=failed_by_domain.get(key)
                tries=prev["tries"]+1 if prev and prev["query"]==signature else 1
                user=turn["user"]
                explicit=bool(BOOK_RETRY.search(user))
                if tries>=2:
                    reason="explicit_retry" if explicit else "first_retry" if tries==2 else "same_failed_booking"
                    penalty = call["ordinal"] if reason == "same_failed_booking" else None
                    records.append(dict(kind="booking",broad=call["ordinal"],safe=penalty,evidence=penalty,
                                        reason=reason,index=call["index"],tries=tries,reply=call["text"],user=user,
                                        previous_user=prev["user"],previous=prev["text"]))
                elif prev:
                    records.append(dict(kind="booking",broad=None,safe=None,evidence=None,reason="changed_booking_args",index=call["index"],
                                        tries=tries,reply=call["text"],user=user,previous_user=prev["user"],previous=prev["text"]))
                entity=dict(signature).get("trainID") or dict(signature).get("name")
                if entity:
                    failed_entities.add((key,normalized(entity)))
                failed_by_domain[key]=dict(query=signature,tries=tries,user=user,text=call["text"])
            elif call["action"]=="search" and isinstance(call["result"],list):
                prev=previous_search.get(key)
                same=prev and call["result"] and prev["result"]==call["result"]
                fresh_turn=same and prev["current"]["turn"]!=turn["turn"]
                streak=(prev["streak"]+int(fresh_turn)) if same else 1
                query_streak=(prev["query_streak"]+int(fresh_turn)) if same and prev["query"]==call["query"] else 1
                if fresh_turn and streak>=3:
                    reason,safe,confirmed=search_decision(turn,prev["current"],call,query_streak,failed_entities)
                    records.append(dict(kind="search",broad=call["ordinal"],safe=safe,evidence=safe if confirmed else None,
                                        reason=reason,index=call["index"],
                                        tries=streak,reply=turn["reply"],user=turn["user"],previous_user=prev["current"]["user"],
                                        previous=prev["current"]["reply"],call=call["text"]))
                previous_search[key]=dict(result=call["result"],query=call["query"],current=turn,
                                          streak=streak,query_streak=query_streak)
    # Several queries in one turn may refer to the same reply. Charge each action once.
    for version in ("safe", "evidence"):
        seen = set()
        for item in records:
            action = item[version]
            if action is None:
                continue
            if action in seen:
                item[version] = None
            else:
                seen.add(action)
    return records
