"""Low-level execution adapters. Candidate providers live in candidates.py."""
import copy
from typing import Protocol
from control_types import ControlDecision
from low_level_controller import LowLevelController
from shepherding.observation import Observation


class Controller(Protocol):
    def decide(self, observation: Observation) -> ControlDecision: ...


class RuleController:
    name = "legacy_rule"

    def __init__(self, settings, *, repair_enabled=None):
        local_settings = copy.deepcopy(settings)
        if repair_enabled is not None:
            local_settings.REPAIR_ENABLED = repair_enabled
        self.low = LowLevelController(local_settings)
        if repair_enabled is False:
            self.name = "rule_no_repair"

    def decide(self, observation: Observation) -> ControlDecision:
        return self.low.decide(observation.as_legacy())


def build_controller(name, settings):
    if name == "legacy_rule":
        return RuleController(settings)
    if name == "rule_no_repair":
        return RuleController(settings, repair_enabled=False)
    raise ValueError(f"unsupported controller: {name}")
