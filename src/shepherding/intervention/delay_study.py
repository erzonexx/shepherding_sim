"""Single-intervention counterfactual audit at specified adoption delays."""
from dataclasses import asdict
from shepherding.controllers.candidates import FiniteCandidateGenerator
from shepherding.intervention import PairedScore, assess_advantage, candidate_error
from shepherding.world_model import KnownModelWorldModel


def study_delays(simulation, delays: list[int], horizon: int, *, max_age_frames=5, margin=0.0) -> dict:
    assess_advantage([], margin=margin)  # Validate even when there are no candidates.
    if type(max_age_frames) is not int or max_age_frames < 0:
        raise ValueError("max_age_frames must be a nonnegative integer")
    if not delays or any(type(delay) is not int or delay < 0 for delay in delays) or len(set(delays)) != len(delays):
        raise ValueError("delays must be distinct nonnegative integer frame counts")
    if type(horizon) is not int or horizon <= max(delays):
        raise ValueError("horizon must be greater than every delay")
    if simulation.done:
        raise ValueError("trigger frame is after termination")
    end = min(simulation.frame + horizon, simulation.scenario.max_steps)
    if simulation.frame + max(delays) >= end:
        raise ValueError("delay leaves no evaluation budget")
    observation, _ = simulation.peek()
    candidates = FiniteCandidateGenerator().propose(observation, simulation.controller.low)
    model = KnownModelWorldModel()
    rows = []
    evidence = {candidate.candidate_id: [] for candidate in candidates[1:]}
    invalid = {candidate.candidate_id: [] for candidate in candidates[1:]}
    for delay in sorted(delays):
        adoption = simulation.clone()
        for _ in range(delay):
            if adoption.done:
                break
            adoption.step()
        if adoption.done:
            rows.append(dict(delay_frames=delay, adoption_frame=adoption.frame,
                             status="already_terminal", candidates=[]))
            for candidate in candidates[1:]:
                invalid[candidate.candidate_id].append("already_terminal")
            continue
        current, _ = adoption.peek()
        rule = model.evaluate(adoption, candidates[0], end - adoption.frame)
        evaluations = []
        for candidate in candidates[1:]:
            reason = candidate_error(candidate, current, adoption.settings, adoption.controller.low, max_age_frames)
            if reason:
                invalid[candidate.candidate_id].append(reason)
                evaluations.append(dict(candidate_id=candidate.candidate_id, valid=False, reason=reason))
                continue
            result = model.evaluate(adoption, candidate, end - adoption.frame)
            score = PairedScore(rule["cost"], result["cost"])
            evidence[candidate.candidate_id].append(score)
            evaluations.append(dict(valid=True, gain=score.rule_cost-score.candidate_cost, **result))
        rows.append(dict(delay_frames=delay, adoption_frame=adoption.frame, status="evaluated",
                         rule=rule, candidates=evaluations))
    admission = {}
    for candidate in candidates[1:]:
        key = candidate.candidate_id
        if invalid[key]:
            admission[key] = dict(accepted=False, reason="invalid_in_delay_set",
                                  invalid_reasons=invalid[key], evaluated_scenarios=len(evidence[key]), minimum_gain=None)
        else:
            admission[key] = asdict(assess_advantage(evidence[key], margin))
    return dict(schema_version="asi-delay-study-v1", task_version="legacy-first-entry-v1",
                trigger_frame=simulation.frame, evaluation_end_frame=end,
                access=model.access, future_interventions=False,
                nominal_hz=simulation.scenario.nominal_hz, delay_unit="discrete_frame",
                max_age_frames=max_age_frames, gain_margin=margin,
                candidate_set=[asdict(candidate) for candidate in candidates], delays=rows,
                robust_admission=admission,
                assumptions=["Known deterministic dynamics and privileged sheep types.",
                    "Rule control until adoption; one fixed candidate, then rule control after release.",
                    "A common bounded evaluation window; censored outcomes are not full-task failures.",
                    "Finite delay set only; admission utility is not a closed-loop safety guarantee."])
