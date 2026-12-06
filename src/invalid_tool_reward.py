"""Identify actions rejected for output format or tool schema violations."""
from dialogue import parse_call
from official import native


def invalid_actions(events):
    invalid = set()
    ordinal = -1
    for index, (role, text) in enumerate(events):
        if role != "assistant":
            continue
        ordinal += 1
        if index + 1 == len(events):
            continue
        response_role, response_text = events[index + 1]
        if response_role != "tool" or not response_text.startswith("Invalid tool call."):
            continue
        try:
            call = parse_call(text)
        except (ValueError, KeyError, TypeError):
            call = None
        if call is None or not native["validate_api_call"](*call):
            invalid.add(ordinal)
    return invalid
