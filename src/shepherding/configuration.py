"""Validated experiment settings without mutating legacy module globals."""
from dataclasses import asdict, dataclass, field
import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace

import config as legacy

TASK_VERSION = "legacy-first-entry-v1"
BASELINE_COMMIT = "799a7ccd55303b10a0923867102aae04dbe37aef"

# Explicit experimental knobs; credentials, paths and service settings are excluded.
OVERRIDES = frozenset({
    "SHEEP_MAX_SPEED", "DOG_MAX_SPEED", "SHEEP_START_RADIUS",
    "WEIGHT_COHESION", "WEIGHT_DOG_REPULSION", "WEIGHT_SEPARATION", "WEIGHT_BOUNDARY",
    "WEIGHT_DOG_REPULSION_A_FACTOR", "WEIGHT_COHESION_B_FACTOR",
    "WEIGHT_SEPARATION_B_FACTOR", "SEPARATION_RADIUS_B", "SEPARATION_RADIUS_NORMAL",
    "TYPE_C_SENSITIVITY_RADIUS", "WEIGHT_DOG_REPULSION_C_FACTOR", "DOG_SENSING_RANGE",
    "GOAL_RETENTION_INNER_FRACTION", "GOAL_RETENTION_WEIGHT", "GOAL_RETENTION_VELOCITY_DAMPING",
    "DOG_DRIVE_DISTANCE", "HARD_TO_GUIDE_DISTANCE", "COHESION_REPAIR_DISTANCE",
    "COHESION_THRESHOLD", "DANGER_DISPERSION_THRESHOLD", "DANGER_MEAN_SPREAD_THRESHOLD",
    "DANGER_STAGNATION_FRAMES", "DANGER_STAGNATION_THRESHOLD",
    "REPAIR_TARGET_LOOKAHEAD_FRAMES", "REPAIR_TARGET_SWITCH_MARGIN",
    "COHESION_TARGET_MIN_HOLD_FRAMES", "HARD_TO_GUIDE_TARGET_MIN_HOLD_FRAMES",
})


@dataclass(frozen=True)
class ScenarioConfig:
    seed: int = 70
    max_steps: int = 2000
    num_sheep: int = 20
    num_abnormal_a: int = 3
    num_abnormal_b: int = 3
    num_abnormal_c: int = 0
    repair_enabled: bool = True
    goal_retention_enabled: bool = True
    nominal_hz: float = 10.0
    overrides: dict = field(default_factory=dict)

    def __post_init__(self):
        for name in ("seed", "max_steps", "num_sheep", "num_abnormal_a", "num_abnormal_b", "num_abnormal_c"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.seed >= 2**32 or self.max_steps == 0 or self.num_sheep == 0:
            raise ValueError("seed must fit uint32; max_steps and num_sheep must be positive")
        if self.num_abnormal_a + self.num_abnormal_b + self.num_abnormal_c > self.num_sheep:
            raise ValueError("abnormal counts exceed num_sheep")
        if type(self.repair_enabled) is not bool or type(self.goal_retention_enabled) is not bool:
            raise ValueError("repair and retention switches must be booleans")
        if type(self.nominal_hz) not in (int, float) or not math.isfinite(self.nominal_hz) or self.nominal_hz <= 0:
            raise ValueError("nominal_hz must be finite and positive")
        if not isinstance(self.overrides, dict) or not set(self.overrides) <= OVERRIDES:
            raise ValueError("unsupported simulation override")
        object.__setattr__(self, "overrides", copy.deepcopy(self.overrides))
        for name, value in self.overrides.items():
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
            if type(getattr(legacy, name)) is int and type(value) is not int:
                raise ValueError(f"{name} must be an integer")
        settings = self.settings()
        for name in ("SHEEP_MAX_SPEED", "DOG_MAX_SPEED", "DOG_SENSING_RANGE", "TYPE_C_SENSITIVITY_RADIUS", "DANGER_STAGNATION_FRAMES"):
            if getattr(settings, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if not 0 < settings.TYPE_C_SENSITIVITY_RADIUS <= settings.DOG_SENSING_RANGE:
            raise ValueError("Type C radius must fit within dog sensing range")
        if settings.WEIGHT_DOG_REPULSION_C_FACTOR < 1:
            raise ValueError("Type C response factor must be >= 1")
        if not 0 <= settings.GOAL_RETENTION_INNER_FRACTION < 1 or not 0 <= settings.GOAL_RETENTION_VELOCITY_DAMPING <= 1:
            raise ValueError("invalid retention fraction or damping")

    def settings(self) -> SimpleNamespace:
        values = {name: value for name, value in vars(legacy).items()
                  if name.isupper() and type(value) in (bool, int, float)}
        values.update(USE_FIXED_SEED=True, RANDOM_SEED=self.seed, MAX_STEPS=self.max_steps,
                      NUM_SHEEP=self.num_sheep, NUM_ABNORMAL_A=self.num_abnormal_a,
                      NUM_ABNORMAL_B=self.num_abnormal_b, NUM_ABNORMAL_C=self.num_abnormal_c,
                      REPAIR_ENABLED=self.repair_enabled, GOAL_RETENTION_ENABLED=self.goal_retention_enabled)
        values.update(self.overrides)
        return SimpleNamespace(**values)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_file(cls, path: str | Path) -> "ScenarioConfig":
        with Path(path).open(encoding="utf-8") as handle:
            values = json.load(handle)
        if not isinstance(values, dict):
            raise ValueError("scenario must be a JSON object")
        try:
            return cls(**values)
        except TypeError as error:
            raise ValueError(f"invalid scenario fields: {error}") from error
