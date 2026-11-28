"""Observable quantities only; simulator identities are deliberately absent."""
from dataclasses import dataclass
import numpy as np
from control_types import ControlObservation


def frozen_array(value):
    result = np.array(value, dtype=float, copy=True)
    result.flags.writeable = False
    return result


@dataclass(frozen=True)
class Observation:
    sheep_positions: np.ndarray
    sheep_velocities: np.ndarray
    dog_position: np.ndarray
    dog_velocity: np.ndarray
    goal_position: np.ndarray
    alarms: tuple[str, ...]
    frame: int
    current_mode: str

    def as_legacy(self) -> ControlObservation:
        """A label-blind bridge; labels cannot be supplied through this method."""
        return ControlObservation(
            sheep_positions=self.sheep_positions, dog_position=self.dog_position,
            goal_position=self.goal_position, alarms=self.alarms, frame=self.frame,
            sheep_statuses=(), current_mode=self.current_mode,
            sheep_velocities=self.sheep_velocities, dog_velocity=self.dog_velocity)
