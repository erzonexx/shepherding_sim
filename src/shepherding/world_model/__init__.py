"""Known-model reference predictor. Learned predictors are a later stage."""
from dataclasses import replace
from typing import Protocol
from mpc_completion_controller import completion_outcome, full_rule_tail_forecast


class WorldModel(Protocol):
    access: str

    def evaluate(self, simulation, candidate, horizon: int) -> dict: ...


class KnownModelWorldModel:
    access = "privileged_known_dynamics"

    def evaluate(self, simulation, candidate, horizon: int) -> dict:
        if type(horizon) is not int or horizon <= 0:
            raise ValueError("horizon must be a positive number of decision frames")
        if simulation.done:
            raise ValueError("cannot forecast a completed episode")
        if not hasattr(simulation.controller, "low"):
            raise ValueError("reference forecast requires a rule controller with explicit low-level memory")
        if candidate.execution_policy == "COMMIT" and not candidate.trigger_alarms:
            raise ValueError("commit candidates must retain their original trigger alarms")
        budget = min(horizon, simulation.scenario.max_steps - simulation.frame)
        observation, history = simulation.peek()
        # This is the single explicit privileged bridge, used only by the oracle.
        privileged = replace(observation.as_legacy(),
                             sheep_statuses=tuple(simulation.state.sheep_statuses.tolist()))
        forecast = full_rule_tail_forecast(privileged, candidate.mode, candidate.hold_frames,
            budget, simulation.settings, simulation.controller.low, history,
            candidate.target_sheep_id, policy=candidate.execution_policy,
            trigger_alarms=candidate.trigger_alarms)
        end = simulation.frame + budget
        outcome = completion_outcome(forecast, simulation.frame, end)
        # A success at the last permitted check must beat a censored failure.
        cost = outcome["frames"] if outcome["success"] else end + 1
        return dict(candidate_id=candidate.candidate_id, access=self.access,
                    task_outcome=outcome, cost=cost, forecast=forecast,
                    evaluation_end_frame=end, window_censored=not outcome["success"],
                    future_interventions=False)
