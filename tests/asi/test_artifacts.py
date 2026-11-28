import copy
import hashlib
import json

import pytest

from shepherding.evaluation import artifacts as api
from shepherding.configuration import ScenarioConfig


def run_data(*, success=False):
    scenario = {
        "seed": 70,
        "max_steps": 1,
        "num_sheep": 2,
        "num_abnormal_a": 1,
        "num_abnormal_b": 0,
        "num_abnormal_c": 0,
        "repair_enabled": True,
        "goal_retention_enabled": True,
        "nominal_hz": 10.0,
        "overrides": {},
    }
    state = {
        "sheep_positions": [[0.12345678901234566, 2.0], [3.0, 4.0] if success else [30.0, 40.0]],
        "sheep_velocities": [[0.0, 0.0], [0.0, 0.0]],
        "dog_position": [5.0, 6.0],
        "dog_velocity": [0.0, 0.0],
        "goal_position": [7.0, 8.0],
        "current_mode": "TARGET_TRACKING",
    }
    action = {
        "frame": 0,
        "mode": "TARGET_TRACKING",
        "action": "DRIVE",
        "target_sheep_id": None,
        "navigation_point": [8.0, 9.0],
        "drive_point": [9.0, 10.0],
        "source": "rule",
        "alarms": [],
    }
    return {
        "manifest": {
            "schema_version": "asi-run-v1",
            "task_version": "legacy-first-entry-v1",
            "family_id": "legacy-seed-70",
            "split": "train",
            "seed": 70,
            "controller": "legacy_rule",
            "scenario": scenario,
            "clock": {"mode": "unpaced", "dynamics_unit": "discrete_frame", "nominal_hz": 10.0},
            "provenance": {
                "git_commit": None,
                "git_dirty": None,
                "source_sha256": {"environment.py": "e" * 64},
                "python": "3.12.0",
                "numpy": "2.0.0",
                "platform": "linux",
            },
            "observation_access": "positions_velocities_alarms_no_type_labels",
        },
        "states": [{"frame": 0, **copy.deepcopy(state)}, {"frame": 1, **copy.deepcopy(state)}],
        "actions": [] if success else [action],
        "truth": {
            "access": "privileged_simulator_only",
            "sheep_statuses": ["A", "Normal"],
            "settings": vars(ScenarioConfig(**scenario).settings()),
            "assumptions": ["strict radius before motion"],
        },
        "metrics": {
            "success": success,
            "frames": 1,
            "motion_steps": 0 if success else 1,
            "max_steps": 1,
            "goal_exits": 0,
            "boundary_violation_frames": 0,
            "dog_travel": 0.0,
            "final_inside_goal": 2 if success else 1,
            "wall_seconds": 0.00012345678901234567,
        },
    }


@pytest.mark.parametrize(
    ("family", "salt", "split"),
    [
        ("legacy-seed-70", "asi-v1", "train"),
        ("legacy-seed-72", "asi-v1", "validation"),
        ("legacy-seed-78", "asi-v1", "test"),
        ("legacy-seed-72", "alt", "train"),
    ],
)
def test_family_split_is_stable_across_assignments(family, salt, split):
    assert api.assign_split(family, salt) == split


@pytest.mark.parametrize("args", [("",), ("scene", " "), (None,)])
def test_split_rejects_missing_identifiers(args):
    with pytest.raises(ValueError):
        api.assign_split(*args)


@pytest.mark.parametrize("success", [False, True])
def test_run_round_trip_preserves_frames_precision_and_payload_hashes(tmp_path, success):
    data = run_data(success=success)
    output = tmp_path / "nested" / "run"
    assert api.write_run(
        output, **{**data, "states": iter(data["states"]), "actions": iter(data["actions"])}
    ) == output

    loaded = api.validate_run(output)
    assert loaded["metrics"] == data["metrics"]
    assert loaded["manifest"]["status"] == "complete"
    payload_names = {"states.jsonl", "actions.jsonl", "truth.json", "metrics.json"}
    assert {file.name for file in output.iterdir()} == payload_names | {"manifest.json"}
    assert loaded["manifest"]["sha256"] == {
        name: hashlib.sha256((output / name).read_bytes()).hexdigest() for name in payload_names
    }
    for name in ("states", "actions"):
        lines = (output / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
        assert [json.loads(line) for line in lines] == data[name]
    assert json.loads((output / "truth.json").read_text()) == data["truth"]


def test_writer_refuses_to_replace_an_existing_run(tmp_path):
    output = api.write_run(tmp_path / "run", **run_data())
    contents = {file: file.read_bytes() for file in output.iterdir()}

    with pytest.raises(FileExistsError):
        api.write_run(output, **run_data(success=True))

    assert {file: file.read_bytes() for file in output.iterdir()} == contents


def test_interrupted_trace_has_no_complete_manifest(tmp_path):
    data = run_data()
    first_state = data["states"][0]

    def interrupted_states():
        yield first_state
        raise RuntimeError("trace interrupted")

    data["states"] = interrupted_states()
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="trace interrupted"):
        api.write_run(output, **data)
    assert not (output / "manifest.json").exists()
    with pytest.raises(ValueError):
        api.validate_run(output)


@pytest.mark.parametrize("number", [float("nan"), float("inf"), float("-inf")])
def test_writer_rejects_nonfinite_trace_numbers(tmp_path, number):
    data = run_data()
    data["states"][0]["dog_position"][0] = number
    output = tmp_path / "run"

    with pytest.raises(ValueError):
        api.write_run(output, **data)
    assert not (output / "manifest.json").exists()


def test_validator_rejects_modified_payload_even_when_json_is_valid(tmp_path):
    output = api.write_run(tmp_path / "run", **run_data())
    metrics_path = output / "metrics.json"
    metrics_path.write_bytes(metrics_path.read_bytes() + b"\n")

    with pytest.raises(ValueError):
        api.validate_run(output)


def test_validator_rejects_hash_paths_outside_run(tmp_path):
    output = api.write_run(tmp_path / "run", **run_data())
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["sha256"]["../truth.json"] = manifest["sha256"].pop("truth.json")
    (tmp_path / "truth.json").write_bytes((output / "truth.json").read_bytes())
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError):
        api.validate_run(output)


@pytest.mark.parametrize(
    ("name", "changes"),
    [
        ("metrics.json", {"success": True, "final_inside_goal": 2}),
        ("metrics.json", {"boundary_violation_frames": 3}),
        ("states.jsonl", {"sheep_statuses": ["type_a", "normal"]}),
        ("states.jsonl", {"sheep_velocities": [[0.0, 0.0]]}),
        ("actions.jsonl", {"frame": 1}),
        ("actions.jsonl", {"target_sheep_id": 2}),
        ("truth.json", {"sheep_statuses": ["type_a"]}),
    ],
)
def test_validator_checks_contents_even_with_matching_hashes(tmp_path, name, changes):
    output = api.write_run(tmp_path / "run", **run_data())
    payload_path = output / name
    lines = payload_path.read_text().splitlines()
    first_record = json.loads(lines[0])
    lines[0] = json.dumps({**first_record, **changes})
    payload = ("\n".join(lines) + "\n").encode()
    payload_path.write_bytes(payload)

    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["sha256"][name] = hashlib.sha256(payload).hexdigest()
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError):
        api.validate_run(output)


def test_writer_rejects_inconsistent_manifest_family_split(tmp_path):
    data = run_data()
    data["manifest"]["split"] = "test"
    output = tmp_path / "run"

    with pytest.raises(ValueError):
        api.write_run(output, **data)
    assert not (output / "manifest.json").exists()


def test_writer_rejects_manifest_keys_that_collide_in_json(tmp_path):
    data = run_data()
    data["manifest"]["scenario"] = {
        **data["manifest"]["scenario"], "overrides": {1: "first", "1": "second"}
    }
    output = tmp_path / "run"

    with pytest.raises(ValueError):
        api.write_run(output, **data)
    assert not (output / "manifest.json").exists()


def test_writer_keeps_validated_manifest_while_consuming_trace(tmp_path):
    data = run_data()
    states = data["states"]

    def mutable_input():
        data["manifest"]["split"] = "validation"
        yield from states

    data["states"] = mutable_input()
    output = api.write_run(tmp_path / "run", **data)

    assert api.validate_run(output)["manifest"]["split"] == "train"


@pytest.mark.parametrize("changes", [
    {"sheep_statuses":["A", "B"]},
    {"sheep_statuses":["unknown", "Normal"]},
    {"settings":{}},
])
def test_writer_rejects_truth_inconsistent_with_scenario(tmp_path, changes):
    data=run_data()
    data['truth'].update(changes)
    with pytest.raises(ValueError):
        api.write_run(tmp_path/'bad', **data)


def test_declared_success_must_match_positions_and_a_stationary_terminal_step(tmp_path):
    data=run_data()
    data['metrics'].update(success=True, final_inside_goal=2, motion_steps=0)
    data['actions']=[]
    with pytest.raises(ValueError):
        api.write_run(tmp_path/'fake-success', **data)
    data=run_data(success=True)
    data['states'][-1]['dog_position'][0]+=1
    with pytest.raises(ValueError):
        api.write_run(tmp_path/'moving-success', **data)


@pytest.mark.parametrize('metric,value', [('goal_exits',9), ('dog_travel',50.0), ('boundary_violation_frames',1), ('final_inside_goal',0)])
def test_metrics_must_be_recoverable_from_full_precision_trace(tmp_path, metric, value):
    data=run_data()
    data['metrics'][metric]=value
    with pytest.raises(ValueError):
        api.write_run(tmp_path/'inconsistent', **data)


def test_last_motion_entry_is_a_valid_capped_failure(tmp_path):
    data=run_data()
    data['states'][-1]['sheep_positions']=[[7.0,8.0],[8.0,8.0]]
    data['metrics']['final_inside_goal']=2
    output=api.write_run(tmp_path/'last-motion', **data)
    assert api.validate_run(output)['metrics']['success'] is False
