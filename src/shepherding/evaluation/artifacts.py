"""Versioned, integrity-checked artifacts for discrete-frame ASI runs."""

import hashlib
import json
import math
import re
from collections.abc import Iterable
from pathlib import Path
import numpy as np
from shepherding.configuration import ScenarioConfig


_PAYLOAD_NAMES = {"states.jsonl", "actions.jsonl", "truth.json", "metrics.json"}
_MANIFEST_FIELDS = {
    "schema_version", "task_version", "family_id", "split", "seed", "controller",
    "scenario", "clock", "provenance", "observation_access",
}
_SCENARIO_FIELDS = {
    "seed", "max_steps", "num_sheep", "num_abnormal_a", "num_abnormal_b", "num_abnormal_c",
    "repair_enabled", "goal_retention_enabled", "nominal_hz", "overrides",
}
_STATE_FIELDS = {
    "frame", "sheep_positions", "sheep_velocities", "dog_position", "dog_velocity",
    "goal_position", "current_mode",
}
_ACTION_FIELDS = {
    "frame", "mode", "action", "target_sheep_id", "navigation_point", "drive_point",
    "source", "alarms",
}
_METRIC_FIELDS = {
    "success", "frames", "motion_steps", "max_steps", "goal_exits", "boundary_violation_frames",
    "dog_travel", "final_inside_goal", "wall_seconds",
}


def assign_split(family_id: str, salt: str = "asi-v1") -> str:
    """Assign a whole scenario family to train, validation, or test."""
    _nonempty_string(family_id, "family_id")
    _nonempty_string(salt, "salt")
    key = json.dumps([salt, family_id], separators=(",", ":")).encode("ascii")
    digest = int.from_bytes(hashlib.sha256(key).digest(), "big")
    bucket = digest * 100 // (1 << 256)
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "validation"
    return "test"


def write_run(
    output: str | Path,
    *,
    manifest: dict,
    states: Iterable[dict],
    actions: Iterable[dict],
    truth: dict,
    metrics: dict,
) -> Path:
    """Create a run directory and publish its manifest after validating the payloads."""
    path = Path(output)
    path.mkdir(parents=True, exist_ok=False)
    manifest = _decode_json(_encode_json(manifest), "manifest")
    _validate_manifest(manifest, complete=False)

    for name, records in (("states.jsonl", states), ("actions.jsonl", actions)):
        with (path / name).open("xb") as trace:
            for record in records:
                trace.write(_encode_json(record))
    for name, payload in (("truth.json", truth), ("metrics.json", metrics)):
        with (path / name).open("xb") as file:
            file.write(_encode_json(payload))

    _, digests, _, _ = _read_payloads(path, manifest["scenario"])
    with (path / "manifest.json").open("xb") as file:
        file.write(_encode_json({**manifest, "status": "complete", "sha256": digests}))
    return path


def validate_run(path: str | Path) -> dict:
    """Return the verified manifest and measured metrics of a complete run."""
    path = Path(path)
    try:
        manifest_file = _regular_file(path / "manifest.json")
        manifest = _decode_json(manifest_file.read_bytes(), manifest_file.name)
        _validate_manifest(manifest, complete=True)
        metrics, digests, truth, initial_state = _read_payloads(path, manifest["scenario"])
    except OSError as exc:
        raise ValueError(f"Cannot read run at {path}: {exc}") from exc

    for name, digest in digests.items():
        if digest != manifest["sha256"][name]:
            raise ValueError(f"SHA-256 mismatch for {name}")
    return {"manifest": manifest, "metrics": metrics, "truth": truth, "initial_state": initial_state}


def _encode_json(value):
    text = json.dumps(value, allow_nan=False, ensure_ascii=True, separators=(",", ":"))
    return text.encode("ascii") + b"\n"


def _regular_file(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or invalid run file: {path}")
    return path


def _decode_json(data, name):
    def unique_object(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate JSON object key")
        return result

    def finite_float(text):
        value = float(text)
        if not math.isfinite(value):
            raise ValueError(f"non-finite number {text}")
        return value

    try:
        return json.loads(
            data.decode("utf-8"), object_pairs_hook=unique_object,
            parse_float=finite_float, parse_constant=finite_float,
        )
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"Invalid JSON in {name}: {exc}") from exc


def _object(value, name, fields=None):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    if fields is not None and value.keys() != fields:
        raise ValueError(f"{name} has missing or unexpected fields")


def _nonempty_string(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _boolean(value, name):
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean")


def _finite_number(value, name):
    if type(value) is int or (type(value) is float and math.isfinite(value)):
        return
    raise ValueError(f"{name} must be a finite number")


def _sha256_string(value, name):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 hex digest")


def _validate_manifest(manifest, *, complete):
    fields = _MANIFEST_FIELDS | {"status", "sha256"} if complete else _MANIFEST_FIELDS
    _object(manifest, "manifest", fields)
    constants = {
        "schema_version": "asi-run-v1",
        "task_version": "legacy-first-entry-v1",
        "observation_access": "positions_velocities_alarms_no_type_labels",
    }
    if complete:
        constants["status"] = "complete"
        _object(manifest["sha256"], "manifest.sha256", _PAYLOAD_NAMES)
        for name, digest in manifest["sha256"].items():
            _sha256_string(digest, f"manifest.sha256[{name}]")
    for name, value in constants.items():
        if manifest[name] != value:
            raise ValueError(f"manifest.{name} must be {value!r}")
    if manifest["split"] != assign_split(manifest["family_id"]):
        raise ValueError("manifest.split does not match the v1 family assignment")
    _nonempty_string(manifest["controller"], "manifest.controller")
    _integer(manifest["seed"], "manifest.seed")

    scenario = manifest["scenario"]
    _validate_scenario(scenario)
    if scenario["seed"] != manifest["seed"]:
        raise ValueError("manifest and scenario seeds disagree")

    clock = manifest["clock"]
    _object(clock, "clock", {"mode", "dynamics_unit", "nominal_hz"})
    if clock["mode"] != "unpaced" or clock["dynamics_unit"] != "discrete_frame":
        raise ValueError("clock must describe unpaced discrete frames")
    _finite_number(clock["nominal_hz"], "clock.nominal_hz")
    if clock["nominal_hz"] != scenario["nominal_hz"]:
        raise ValueError("clock and scenario nominal rates disagree")

    provenance = manifest["provenance"]
    _object(
        provenance, "provenance", {"git_commit", "git_dirty", "source_sha256", "python", "numpy", "platform"}
    )
    for name in ("python", "numpy", "platform"):
        _nonempty_string(provenance[name], f"provenance.{name}")
    if provenance["git_commit"] is not None:
        _nonempty_string(provenance["git_commit"], "provenance.git_commit")
    if provenance["git_dirty"] is not None:
        _boolean(provenance["git_dirty"], "provenance.git_dirty")
    sources = provenance["source_sha256"]
    _object(sources, "provenance.source_sha256")
    for name, digest in sources.items():
        _nonempty_string(name, "provenance source name")
        _sha256_string(digest, f"provenance.source_sha256[{name}]")


def _validate_scenario(scenario):
    _object(scenario, "scenario", _SCENARIO_FIELDS)
    _integer(scenario["seed"], "scenario.seed")
    _integer(scenario["max_steps"], "scenario.max_steps", minimum=1)
    _integer(scenario["num_sheep"], "scenario.num_sheep", minimum=1)
    abnormal = ("num_abnormal_a", "num_abnormal_b", "num_abnormal_c")
    for name in abnormal:
        _integer(scenario[name], f"scenario.{name}")
    if sum(scenario[name] for name in abnormal) > scenario["num_sheep"]:
        raise ValueError("scenario abnormal sheep counts exceed flock size")
    for name in ("repair_enabled", "goal_retention_enabled"):
        _boolean(scenario[name], f"scenario.{name}")
    _finite_number(scenario["nominal_hz"], "scenario.nominal_hz")
    if scenario["nominal_hz"] <= 0:
        raise ValueError("scenario.nominal_hz must be positive")
    _object(scenario["overrides"], "scenario.overrides")
    ScenarioConfig(**scenario)


def _read_payloads(path, scenario):
    digests = {}
    payloads = {}
    for name in ("truth.json", "metrics.json"):
        data = _regular_file(path / name).read_bytes()
        payloads[name] = _decode_json(data, name)
        digests[name] = hashlib.sha256(data).hexdigest()

    num_sheep = scenario["num_sheep"]
    truth = payloads["truth.json"]
    _validate_truth(truth, scenario)
    metrics = payloads["metrics.json"]
    _validate_metrics(metrics, scenario)
    for name, validator, expected_count in (
        ("states.jsonl", _validate_state, metrics["frames"] + 1),
        ("actions.jsonl", _validate_action, metrics["motion_steps"]),
    ):
        digests[name], derived = _read_trace(path / name, validator, num_sheep, expected_count,
            physics=truth["settings"] if name == "states.jsonl" else None,
            motion_steps=metrics["motion_steps"])
        if name == "states.jsonl":
            _validate_derived_metrics(metrics, derived)
            initial_state = derived["initial_state"]
    return metrics, digests, truth, initial_state


def _validate_truth(truth, scenario):
    _object(truth, "truth", {"access", "sheep_statuses", "settings", "assumptions"})
    if truth["access"] != "privileged_simulator_only":
        raise ValueError("truth must be marked privileged_simulator_only")
    _string_list(truth["sheep_statuses"], "truth.sheep_statuses", size=scenario["num_sheep"])
    expected_counts = {"A": scenario["num_abnormal_a"], "B": scenario["num_abnormal_b"],
                       "C": scenario["num_abnormal_c"]}
    expected_counts["Normal"] = scenario["num_sheep"] - sum(expected_counts.values())
    if not set(truth["sheep_statuses"]) <= expected_counts.keys() or any(
            truth["sheep_statuses"].count(label) != count for label, count in expected_counts.items()):
        raise ValueError("truth sheep types disagree with the declared scenario")
    _object(truth["settings"], "truth.settings")
    expected_settings = vars(ScenarioConfig(**scenario).settings())
    if truth["settings"] != expected_settings:
        raise ValueError("truth.settings must contain the complete effective v1 simulation settings")
    for name, value in truth["settings"].items():
        if type(expected_settings[name]) is bool:
            _boolean(value, f"truth.settings.{name}")
        else:
            _finite_number(value, f"truth.settings.{name}")
    _string_list(truth["assumptions"], "truth.assumptions")


def _validate_metrics(metrics, scenario):
    _object(metrics, "metrics", _METRIC_FIELDS)
    _boolean(metrics["success"], "metrics.success")
    _integer(metrics["frames"], "metrics.frames", minimum=1)
    _integer(metrics["max_steps"], "metrics.max_steps", minimum=1)
    for name in ("motion_steps", "goal_exits", "boundary_violation_frames", "final_inside_goal"):
        _integer(metrics[name], f"metrics.{name}")
    for name in ("dog_travel", "wall_seconds"):
        _finite_number(metrics[name], f"metrics.{name}")
        if metrics[name] < 0:
            raise ValueError(f"metrics.{name} must be nonnegative")

    frames = metrics["frames"]
    max_steps = metrics["max_steps"]
    motion_steps = metrics["motion_steps"]
    if max_steps != scenario["max_steps"] or frames > max_steps:
        raise ValueError("metrics frames or cap disagree with the scenario cap")
    if metrics["success"]:
        if motion_steps != frames - 1 or metrics["final_inside_goal"] != scenario["num_sheep"]:
            raise ValueError("success requires the whole flock inside the goal and a final check without motion")
    elif frames != max_steps or motion_steps != frames:
        raise ValueError("failure must reach the cap with one action per frame")
    if metrics["final_inside_goal"] > scenario["num_sheep"]:
        raise ValueError("metrics.final_inside_goal exceeds flock size")
    if metrics["boundary_violation_frames"] > motion_steps + 1:
        raise ValueError("metrics.boundary_violation_frames exceeds the number of physical states")


def _read_trace(path, validate_record, num_sheep, expected_count, *, physics=None, motion_steps=0):
    digest = hashlib.sha256()
    count = 0
    stats = dict(first_all_inside=None, goal_exits=0, boundary_violation_frames=0, dog_travel=0.0)
    previous = previous_inside = None
    with _regular_file(path).open("rb") as file:
        for frame, line in enumerate(file):
            name = f"{path.name}:{frame + 1}"
            record = _decode_json(line, name)
            validate_record(record, name, num_sheep)
            if record["frame"] != frame:
                raise ValueError(f"{name} must record frame {frame}")
            if physics is not None:
                positions = np.asarray(record["sheep_positions"], dtype=float)
                inside = np.linalg.norm(positions - record["goal_position"], axis=1) < physics["GOAL_RADIUS"]
                stats["final_inside_goal"] = int(np.sum(inside))
                if inside.all() and stats["first_all_inside"] is None:
                    stats["first_all_inside"] = frame
                if previous is None:
                    stats["initial_state"] = record
                elif record["goal_position"] != stats["initial_state"]["goal_position"]:
                    raise ValueError("legacy-first-entry-v1 requires a fixed goal")
                if frame <= motion_steps:
                    stats["boundary_violation_frames"] += int(np.any((positions < 0) | (positions > physics["SPACE_SIZE"])))
                    if previous is not None:
                        stats["goal_exits"] += int(np.sum(previous_inside & ~inside))
                        stats["dog_travel"] += float(np.linalg.norm(np.asarray(record["dog_position"]) - previous["dog_position"]))
                elif previous is not None and any(record[key] != previous[key] for key in _STATE_FIELDS - {"frame"}):
                    raise ValueError("successful terminal check must not move or change the world state")
                previous, previous_inside = record, inside
            digest.update(line)
            count += 1
    if count != expected_count:
        raise ValueError(f"{path.name} must have {expected_count} records, found {count}")
    return digest.hexdigest(), stats


def _validate_derived_metrics(metrics, derived):
    first_inside = derived["first_all_inside"]
    if metrics["success"]:
        if first_inside != metrics["frames"] - 1:
            raise ValueError("success must be the first all-inside check before movement")
    elif first_inside is not None and first_inside < metrics["frames"]:
        raise ValueError("failure trace continued after a successful pre-motion state")
    for name in ("final_inside_goal", "goal_exits", "boundary_violation_frames"):
        if metrics[name] != derived[name]:
            raise ValueError(f"metrics.{name} disagrees with the state trace")
    if not math.isclose(metrics["dog_travel"], derived["dog_travel"], rel_tol=1e-10, abs_tol=1e-9):
        raise ValueError("metrics.dog_travel disagrees with the state trace")


def _validate_state(state, name, num_sheep):
    _object(state, name, _STATE_FIELDS)
    _integer(state["frame"], f"{name}.frame")
    _nonempty_string(state["current_mode"], f"{name}.current_mode")
    for field in ("dog_position", "dog_velocity", "goal_position"):
        _vector(state[field], f"{name}.{field}")
    for field in ("sheep_positions", "sheep_velocities"):
        values = state[field]
        if not isinstance(values, list) or len(values) != num_sheep:
            raise ValueError(f"{name}.{field} must contain one vector per sheep")
        for vector in values:
            _vector(vector, f"{name}.{field}")


def _validate_action(action, name, num_sheep):
    _object(action, name, _ACTION_FIELDS)
    _integer(action["frame"], f"{name}.frame")
    for field in ("mode", "action", "source"):
        _nonempty_string(action[field], f"{name}.{field}")
    for field in ("navigation_point", "drive_point"):
        _vector(action[field], f"{name}.{field}")
    _string_list(action["alarms"], f"{name}.alarms")
    target = action["target_sheep_id"]
    if target is not None:
        _integer(target, f"{name}.target_sheep_id")
        if target >= num_sheep:
            raise ValueError(f"{name}.target_sheep_id is outside the flock")


def _vector(value, name):
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{name} must contain two coordinates")
    for coordinate in value:
        _finite_number(coordinate, name)


def _string_list(value, name, *, size=None):
    if not isinstance(value, list):
        raise ValueError(f"{name} must be an array")
    if size is not None and len(value) != size:
        raise ValueError(f"{name} must contain {size} entries")
    for item in value:
        _nonempty_string(item, name)
