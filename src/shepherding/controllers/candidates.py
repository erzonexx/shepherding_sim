"""Finite action proposals; generation receives observations, never simulator truth."""
import copy
from dataclasses import dataclass
from typing import Protocol
from shepherding.observation import Observation


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    mode: str
    target_sheep_id: int | None
    hold_frames: int
    issued_frame: int
    source: str
    execution_policy: str = "COMMIT"
    trigger_alarms: tuple[str, ...] = ()

    @classmethod
    def follow_rule(cls, frame: int):
        return cls("rule", "TARGET_TRACKING", None, 30, frame, "rule", "FOLLOW_RULE")


class CandidateGenerator(Protocol):
    def propose(self, observation: Observation, low_level_controller) -> list[Candidate]: ...


class FiniteCandidateGenerator:
    """Up to three targets in each relevant repair mode, plus dynamic delegation."""
    def propose(self, observation: Observation, low_level_controller) -> list[Candidate]:
        candidates = [Candidate.follow_rule(observation.frame)]
        low = copy.copy(low_level_controller)
        modes = (("stagnation", "HARD_TO_GUIDE"), ("flock_splitting", "COHESION_PRIORITY"))
        for alarm, mode in modes:
            if alarm not in observation.alarms:
                continue
            for target in low.repair_candidates(observation.as_legacy(), mode, limit=3):
                candidates.append(Candidate(f"numeric:{mode}:{target}", mode, target, 30,
                                            observation.frame, "numeric", trigger_alarms=observation.alarms))
        return candidates
