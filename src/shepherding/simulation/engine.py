"""CPU reference runtime preserving the legacy discrete-frame task semantics."""
import copy
from dataclasses import dataclass
import time
import numpy as np

from control_types import ControlDecision
from shepherding.configuration import ScenarioConfig
from shepherding.controllers import RuleController
from shepherding.detection import make_detector
from shepherding.dynamics import advance_dog, advance_sheep
from shepherding.observation import Observation, frozen_array


@dataclass
class WorldState:
    sheep_positions: np.ndarray
    sheep_velocities: np.ndarray
    sheep_statuses: np.ndarray  # Privileged simulator state, never a controller input.
    dog_position: np.ndarray
    dog_velocity: np.ndarray
    goal_position: np.ndarray
    current_mode: str = "TARGET_TRACKING"


@dataclass(frozen=True)
class StepResult:
    observation: Observation
    action: ControlDecision | None
    success: bool
    done: bool


class Simulation:
    def __init__(self, scenario: ScenarioConfig, controller=None):
        self.scenario = copy.deepcopy(scenario)
        self.settings = self.scenario.settings()
        cfg = self.settings
        # RandomState is intentional: the frozen environment uses legacy MT19937.
        rng = np.random.RandomState(scenario.seed)
        goal = rng.uniform(cfg.GOAL_MARGIN, cfg.SPACE_SIZE - cfg.GOAL_MARGIN, 2)
        center = rng.uniform(cfg.SHEEP_START_MARGIN, cfg.SPACE_SIZE - cfg.SHEEP_START_MARGIN, 2)
        dog = rng.uniform(cfg.DOG_START_MARGIN, cfg.SPACE_SIZE - cfg.DOG_START_MARGIN, 2)
        positions = center + rng.randn(cfg.NUM_SHEEP, 2) * cfg.SHEEP_START_RADIUS
        statuses = np.array(["Normal"] * cfg.NUM_SHEEP, dtype=object)
        indices = np.arange(cfg.NUM_SHEEP)
        rng.shuffle(indices)
        a, b, c = cfg.NUM_ABNORMAL_A, cfg.NUM_ABNORMAL_B, cfg.NUM_ABNORMAL_C
        statuses[indices[:a]] = "A"
        statuses[indices[a:a+b]] = "B"
        statuses[indices[a+b:a+b+c]] = "C"
        self.state = WorldState(positions, np.zeros_like(positions), statuses, dog,
                                np.zeros(2), goal)
        self.controller = controller if controller is not None else RuleController(cfg)
        self.detector = make_detector(cfg)
        self.frame = 0
        self.done = False
        self.success = False
        self.failed = False
        self.states = [self.state_record()]
        self.actions = []
        self.goal_exits = 0
        self.boundary_violation_frames = int(self._out_of_bounds())
        self.dog_travel = 0.0
        self.wall_seconds = 0.0

    def clone(self) -> "Simulation":
        """Clone all physics, detector history and low-level memory for counterfactuals."""
        return copy.deepcopy(self)

    def _inside(self):
        return np.linalg.norm(self.state.sheep_positions - self.state.goal_position, axis=1) < self.settings.GOAL_RADIUS

    def _out_of_bounds(self):
        positions = self.state.sheep_positions
        return np.any((positions < 0) | (positions > self.settings.SPACE_SIZE))

    def state_record(self) -> dict:
        state = self.state
        return dict(frame=self.frame, sheep_positions=state.sheep_positions.tolist(),
                    sheep_velocities=state.sheep_velocities.tolist(),
                    dog_position=state.dog_position.tolist(), dog_velocity=state.dog_velocity.tolist(),
                    goal_position=state.goal_position.tolist(), current_mode=state.current_mode)

    def _observation(self, alarms) -> Observation:
        state = self.state
        return Observation(frozen_array(state.sheep_positions), frozen_array(state.sheep_velocities),
                           frozen_array(state.dog_position), frozen_array(state.dog_velocity),
                           frozen_array(state.goal_position), tuple(alarms), self.frame, state.current_mode)

    def peek(self) -> tuple[Observation, list[float]]:
        """Prepare next decision on a cloned detector, leaving live history untouched."""
        detector = copy.deepcopy(self.detector)
        alarms, _, _ = detector.detect(self.state.sheep_positions, self.state.goal_position)
        return self._observation(alarms), list(detector.history_dist_to_goal)

    def step(self) -> StepResult:
        if self.failed:
            raise RuntimeError("episode failed; create a new Simulation")
        if self.done:
            raise RuntimeError("episode finished; create a new Simulation")
        try:
            return self._step()
        except Exception:
            self.failed = True
            raise

    def _step(self) -> StepResult:
        started = time.perf_counter()
        alarms, _, _ = self.detector.detect(self.state.sheep_positions, self.state.goal_position)
        observation = self._observation(alarms)
        self.frame += 1
        inside = self._inside()
        action = None
        if inside.all():
            self.success = True
        else:
            action = self.controller.decide(observation)
            self._validate_action(action, observation)
            state = self.state
            old_dog = state.dog_position.copy()
            state.current_mode = action.mode
            state.dog_position, state.dog_velocity = advance_dog(state.dog_position, action.navigation_point, self.settings)
            state.sheep_positions, state.sheep_velocities = advance_sheep(
                state.sheep_positions, state.sheep_velocities, state.sheep_statuses,
                state.dog_position, state.goal_position, self.settings)
            self.dog_travel += float(np.linalg.norm(state.dog_position - old_dog))
            self.goal_exits += int(np.sum(inside & ~self._inside()))
            self.boundary_violation_frames += int(self._out_of_bounds())
            self.actions.append(dict(frame=observation.frame, mode=action.mode, action=action.action,
                target_sheep_id=action.target_sheep_id, navigation_point=action.navigation_point.tolist(),
                drive_point=action.drive_point.tolist(), source=action.source, alarms=list(alarms)))
        self.done = self.success or self.frame >= self.scenario.max_steps
        self.states.append(self.state_record())
        self.wall_seconds += time.perf_counter() - started
        return StepResult(observation, action, self.success, self.done)

    @staticmethod
    def _validate_action(action, observation):
        if action.mode not in {"TARGET_TRACKING", "HARD_TO_GUIDE", "COHESION_PRIORITY"}:
            raise ValueError("invalid control mode")
        for name in ("drive_point", "navigation_point"):
            value = np.asarray(getattr(action, name))
            if value.shape != (2,) or not np.all(np.isfinite(value)):
                raise ValueError(f"{name} must be a finite 2-vector")
        target = action.target_sheep_id
        if target is not None and (type(target) is not int or not 0 <= target < len(observation.sheep_positions)):
            raise ValueError("invalid target id")

    def run(self) -> dict:
        if self.failed:
            raise RuntimeError("cannot export a failed episode; create a new Simulation")
        while not self.done:
            self.step()
        return dict(states=copy.deepcopy(self.states), actions=copy.deepcopy(self.actions),
            truth=dict(access="privileged_simulator_only", sheep_statuses=self.state.sheep_statuses.tolist(),
                       settings=vars(self.settings).copy(), assumptions=[
                           "Synthetic Boids dynamics; fixed sheep identities; no sensor noise.",
                           "Goal retention is an explicit simulator force, not a control guarantee.",
                           "Velocity is measured per discrete frame; nominal_hz does not rescale physics."]),
            metrics=dict(success=self.success, frames=self.frame, motion_steps=len(self.actions),
                         max_steps=self.scenario.max_steps, goal_exits=self.goal_exits,
                         boundary_violation_frames=self.boundary_violation_frames,
                         dog_travel=self.dog_travel, final_inside_goal=int(np.sum(self._inside())),
                         wall_seconds=self.wall_seconds))
