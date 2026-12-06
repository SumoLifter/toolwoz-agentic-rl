"""ToolWOZ terminal rewards and action-level advantage adjustments."""
import torch

from dialogue import parse_call
from invalid_tool_reward import invalid_actions
from loop_reward import penalty_actions as loop_penalties
from repair_reward import action_span_lengths, token_advantages
from strict_reward import penalty_actions as strict_penalties


WEIGHTS = {
    "coverage": 0.0,
    "original": 0.2,
    "invalid": 0.2,
    "loop": 0.2,
    "strict": 0.2,
    "repair": 0.2,
    "completion40": 0.4,
}
MODES = tuple(WEIGHTS)
DETECTORS = {
    "invalid": invalid_actions,
    "loop": loop_penalties,
    "strict": strict_penalties,
    "completion40": strict_penalties,
}


def repeats(events):
    repeated=set()
    previous=None
    ordinal=-1
    for i,(role,text) in enumerate(events):
        if role=="user":
            previous=None
        if role!="assistant":
            continue
        ordinal+=1
        call=None
        if i+1<len(events) and events[i+1][0]=="tool":
            try:
                parsed=parse_call(text)
                if parsed:
                    call=(parsed,events[i+1][1])
            except (ValueError,TypeError):
                pass
        if call is not None and call==previous:
            repeated.add(ordinal)
        previous=call
    return repeated


def compute_advantages(episodes, mode):
    completion = WEIGHTS[mode]
    rewards = [(1.0 - completion) * e["coverage"] + completion * e["success"] for e in episodes]
    groups = torch.tensor(rewards).reshape(-1, 4)
    deviation = groups.std(dim=1, unbiased=False, keepdim=True)
    scores = ((groups - groups.mean(dim=1, keepdim=True)) / (deviation + 1e-6)).flatten().tolist()
    total_repeats = 0

    for i, episode in enumerate(episodes):
        redundant = repeats(episode["events"])
        total_repeats += len(redundant)
        if mode == "coverage":
            continue
        if mode == "repair":
            values = token_advantages(episode, scores[i], redundant)
            scores[i] = torch.tensor(values)
            continue
        detector = DETECTORS.get(mode)
        penalized = redundant | detector(episode["events"]) if detector else redundant
        if penalized:
            lengths = action_span_lengths(episode["positions"])
            assert len(lengths) == sum(role == "assistant" for role, _ in episode["events"])
            base = scores[i]
            scores[i] = torch.tensor([
                min(base, 0.0) - 0.1 if action in penalized else base
                for action, length in enumerate(lengths) for _ in range(length)
            ])

    return scores, int((deviation > 0).sum()), total_repeats
