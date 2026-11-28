"""Offline ASI research entry points. Default commands never call an API."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

from shepherding.configuration import ScenarioConfig, TASK_VERSION
from shepherding.controllers import build_controller
from shepherding.evaluation.artifacts import assign_split, validate_run, write_run
from shepherding.evaluation.comparison import compare_runs, load_runs
from shepherding.evaluation.provenance import provenance, verify_baseline
from shepherding.simulation import Simulation


def _integers(text):
    try:
        values = [int(part) for part in text.split(",")]
    except ValueError as error:
        raise ValueError("expected a comma-separated list of integer values") from error
    if not values or len(set(values)) != len(values) or min(values) < 0:
        raise ValueError("values must be distinct nonnegative integers")
    return values


def _scenario(args):
    scenario = ScenarioConfig.from_file(args.config) if args.config else ScenarioConfig()
    changes = {name: getattr(args, name) for name in ("seed", "max_steps") if getattr(args, name, None) is not None}
    return replace(scenario, **changes)


def run_episode(scenario, output, controller="legacy_rule"):
    policy = build_controller(controller, scenario.settings())
    result = Simulation(scenario, policy).run()
    family = f"legacy-seed-{scenario.seed}"
    manifest = dict(schema_version="asi-run-v1", task_version=TASK_VERSION,
                    family_id=family, split=assign_split(family), seed=scenario.seed,
                    controller=controller, scenario=scenario.to_dict(),
                    clock=dict(mode="unpaced", dynamics_unit="discrete_frame", nominal_hz=scenario.nominal_hz),
                    provenance=provenance(), observation_access="positions_velocities_alarms_no_type_labels")
    write_run(output, manifest=manifest, **result)
    return validate_run(output)


def _write_json(path, value):
    encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(encoded)


def parser():
    cli = argparse.ArgumentParser(description="ASI: offline shepherding simulation and evaluation")
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("verify-baseline", help="Check frozen legacy source hashes in the checkout")
    for command in ("run", "benchmark", "delay-study"):
        item = commands.add_parser(command)
        item.add_argument("--config")
        item.add_argument("--seed", type=int)
        item.add_argument("--max-steps", type=int)
        item.add_argument("--output", required=True)
        if command != "delay-study":
            item.add_argument("--controller", choices=("legacy_rule", "rule_no_repair"), default="legacy_rule")
        if command == "benchmark":
            item.add_argument("--seeds", required=True)
        if command == "delay-study":
            item.add_argument("--trigger-frame", type=int, default=180)
            item.add_argument("--delays", default="0,1,3")
            item.add_argument("--horizon", type=int, default=60)
            item.add_argument("--max-age-frames", type=int, default=5)
            item.add_argument("--margin", type=float, default=0.0)
    validate = commands.add_parser("validate-run")
    validate.add_argument("path")
    compare = commands.add_parser("compare")
    compare.add_argument("reference")
    compare.add_argument("candidate")
    return cli


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "verify-baseline":
            result = verify_baseline()
            print(json.dumps(result, indent=2))
            return 0 if result["ok"] else 1
        if args.command == "validate-run":
            record = validate_run(args.path)
            result = dict(valid=True, seed=record["manifest"]["seed"], metrics=record["metrics"])
        elif args.command == "compare":
            result = compare_runs(load_runs(args.reference), load_runs(args.candidate))
        else:
            scenario = _scenario(args)
            output = Path(args.output)
            if output.exists():
                raise ValueError(f"output already exists: {output}")
            if args.command == "run":
                record = run_episode(scenario, output, args.controller)
                result = dict(output=str(output), metrics=record["metrics"])
            elif args.command == "benchmark":
                seeds = _integers(args.seeds)
                scenarios = [replace(scenario, seed=seed) for seed in seeds]
                output.mkdir(parents=True, exist_ok=False)
                runs = []
                metrics = []
                for case in scenarios:
                    name = f"seed-{case.seed}"
                    record = run_episode(case, output / name, args.controller)
                    runs.append(name)
                    metrics.append(record["metrics"])
                index = dict(schema_version="asi-benchmark-v1", status="complete", runs=runs,
                             controller=args.controller, seeds=seeds)
                _write_json(output / "benchmark.json", index)
                result = dict(output=str(output), scenes=len(runs),
                              successes=sum(int(item["success"]) for item in metrics),
                              mean_capped_frames=sum(item["frames"] for item in metrics)/len(metrics))
            else:
                from shepherding.intervention.delay_study import study_delays
                if args.trigger_frame < 0 or args.trigger_frame >= scenario.max_steps:
                    raise ValueError("trigger_frame must be within the episode budget")
                delays = _integers(args.delays)
                simulation = Simulation(scenario)
                while simulation.frame < args.trigger_frame and not simulation.done:
                    simulation.step()
                result = study_delays(simulation, delays, args.horizon,
                                      max_age_frames=args.max_age_frames, margin=args.margin)
                result["scenario"] = scenario.to_dict()
                result["provenance"] = provenance()
                _write_json(output, result)
                result = dict(output=str(output), trigger_frame=result["trigger_frame"],
                              candidates=len(result["candidate_set"]), delay_cases=len(result["delays"]),
                              accepted=sum(int(item["accepted"]) for item in result["robust_admission"].values()))
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
        return 0
    except (ValueError, OSError) as error:
        print(f"asi: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
