"""Keep strict B rewards and score confirmed tool retries and repairs separately."""
from invalid_tool_reward import invalid_actions
from repair_detection import recovery_events
from strict_reward import penalty_actions


RETRY_PENALTY = 0.2
REPAIR_CAP = 0.05


def action_scores(episode, advantage, redundant, action_lengths):
    events = episode["events"]
    penalized = redundant | penalty_actions(events)
    before = [min(advantage, 0.)-.1 if i in penalized else advantage for i in range(len(action_lengths))]
    after = before.copy()
    invalid = invalid_actions(events)
    if not invalid:
        return before, after, []

    recovery = recovery_events(events,episode["task"],invalid)
    changes = []
    for repeated in recovery["repeats"]:
        action = repeated["action"]
        assert action in invalid and action in penalized
        after[action] = min(advantage,0.)-RETRY_PENALTY
        changes.append(dict(kind="repeated_rejection", **repeated))
    for repaired in recovery["candidates"]:
        action = repaired["action"]
        if not repaired["strict"] or action in penalized:
            continue
        first = repaired["first_rejected_action"]
        assert first in penalized and first < action
        extra = REPAIR_CAP * min(1., action_lengths[first] / action_lengths[action])
        after[action] += extra
        changes.append(dict(kind="verified_repair", **repaired))
    return before, after, changes


def action_span_lengths(positions):
    if not positions:
        return []
    lengths = [1]
    for last, current in zip(positions,positions[1:]):
        if current == last+1:
            lengths[-1] += 1
        else:
            lengths.append(1)
    return lengths


def token_advantages(episode, advantage, redundant):
    lengths = action_span_lengths(episode["positions"])
    assert len(lengths) == sum(role=="assistant" for role,_ in episode["events"])
    _, scores, _ = action_scores(episode,advantage,redundant,lengths)
    return [score for score,length in zip(scores,lengths,strict=True) for _ in range(length)]
