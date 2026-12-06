"""Add verified stalled-action penalties to the existing dialogue-loop reward."""
from loop_reward import penalty_actions as loop_penalties
from stalled_actions import detectors


def penalty_actions(events):
    strict = {item["evidence"] for item in detectors(events) if item["evidence"] is not None}
    return loop_penalties(events) | strict
