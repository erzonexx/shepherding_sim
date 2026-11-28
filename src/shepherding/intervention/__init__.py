"""Admission utilities; finite forecasts are evidence, not stability certificates."""
import copy
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class PairedScore:
    rule_cost: float
    candidate_cost: float


@dataclass(frozen=True)
class Admission:
    accepted: bool
    reason: str
    minimum_gain: float | None
    evaluated_scenarios: int


def assess_advantage(scores: list[PairedScore], margin: float = 0.0) -> Admission:
    if type(margin) not in (int, float) or not math.isfinite(margin) or margin < 0:
        raise ValueError("margin must be finite and nonnegative")
    if not scores:
        return Admission(False, "no_evidence", None, 0)
    gains = []
    for score in scores:
        if not math.isfinite(score.rule_cost) or not math.isfinite(score.candidate_cost):
            return Admission(False, "nonfinite_evidence", None, len(scores))
        gains.append(score.rule_cost - score.candidate_cost)
    gain = min(gains)
    accepted = gain > margin
    return Admission(accepted, "positive_robust_gain" if accepted else "insufficient_gain", gain, len(scores))


def candidate_error(candidate, observation, settings, low, max_age_frames=5) -> str | None:
    if type(max_age_frames) is not int or max_age_frames < 0:
        raise ValueError("max_age_frames must be a nonnegative integer")
    if type(candidate.issued_frame) is not int or candidate.issued_frame < 0:
        return "invalid_issued_frame"
    if candidate.issued_frame > observation.frame:
        return "future_frame"
    if candidate.execution_policy not in {"COMMIT", "FOLLOW_RULE"}:
        return "invalid_execution_policy"
    if candidate.execution_policy == "FOLLOW_RULE":
        return None if candidate.target_sheep_id is None else "invalid_delegation"
    if observation.frame - candidate.issued_frame > max_age_frames:
        return "stale"
    if type(candidate.hold_frames) is not int or not settings.HIGH_LEVEL_MIN_HOLD_FRAMES <= candidate.hold_frames <= settings.HIGH_LEVEL_MAX_HOLD_FRAMES:
        return "invalid_hold"
    alarm = {"HARD_TO_GUIDE": "stagnation", "COHESION_PRIORITY": "flock_splitting"}.get(candidate.mode)
    if alarm is None:
        return "invalid_mode"
    if not settings.REPAIR_ENABLED:
        return "repair_disabled"
    if alarm not in observation.alarms:
        return "trigger_cleared"
    if candidate.target_sheep_id is not None and not low.repair_target_is_eligible(observation.as_legacy(), candidate.target_sheep_id):
        return "ineligible_target"
    if not candidate.trigger_alarms or not set(candidate.trigger_alarms) <= {"flock_splitting", "stagnation"}:
        return "invalid_trigger_context"
    if not set(candidate.trigger_alarms).intersection(observation.alarms):
        return "trigger_cleared"
    action = copy.copy(low).decide(observation.as_legacy(), mode_override=candidate.mode,
                                  target_override=candidate.target_sheep_id)
    point = np.asarray(action.navigation_point)
    if not np.all(np.isfinite(point)) or np.any((point < 0) | (point > settings.SPACE_SIZE)):
        return "out_of_bounds_drive_point"
    return None
