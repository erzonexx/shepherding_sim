"""Paired scene-level comparisons; no pooling of frames or intervention events."""
from math import comb
from pathlib import Path
import json


def _index(records):
    result = {}
    controllers = set()
    for record in records:
        manifest = record["manifest"]
        controllers.add(manifest["controller"])
        key = (manifest["family_id"], manifest["seed"])
        if key in result:
            raise ValueError(f"duplicate scene: {key}")
        result[key] = record
    if not result:
        raise ValueError("comparison requires at least one paired scene")
    if len(controllers) != 1:
        raise ValueError("each comparison arm must use one controller identity")
    return result


def compare_runs(reference: list[dict], candidate: list[dict]) -> dict:
    left, right = _index(reference), _index(candidate)
    if left.keys() != right.keys():
        raise ValueError("scene sets differ; paired comparisons cannot drop missing runs")
    for key in left:
        a, b = left[key], right[key]
        for field in ("task_version", "scenario", "clock", "split", "observation_access"):
            if a["manifest"].get(field) != b["manifest"].get(field):
                raise ValueError(f"incompatible {field} for {key}")
        if "initial_state" not in a or "initial_state" not in b or a["initial_state"] != b["initial_state"]:
            raise ValueError(f"initial states differ for {key}")
        for field in ("sheep_statuses", "settings"):
            if field not in a.get("truth", {}) or field not in b.get("truth", {}) or a["truth"][field] != b["truth"][field]:
                raise ValueError(f"privileged scene {field} differ or are missing for {key}")
    rescued = lost = both_success = both_failed = 0
    difference = 0
    successes_left = successes_right = 0
    for key in sorted(left):
        a, b = left[key]["metrics"], right[key]["metrics"]
        successes_left += int(a["success"])
        successes_right += int(b["success"])
        rescued += int(not a["success"] and b["success"])
        lost += int(a["success"] and not b["success"])
        both_success += int(a["success"] and b["success"])
        both_failed += int(not a["success"] and not b["success"])
        difference += (b["frames"] if b["success"] else b["max_steps"]) - (a["frames"] if a["success"] else a["max_steps"])
    n = len(left)
    discordant = rescued + lost
    p = 1.0 if discordant == 0 else min(1.0, 2 * sum(comb(discordant, k) for k in range(min(rescued, lost) + 1)) / 2**discordant)
    return dict(pairs=n, rescued=rescued, lost=lost, both_success=both_success, both_failed=both_failed,
                reference_success_rate=successes_left/n, candidate_success_rate=successes_right/n,
                success_rate_delta_percentage_points=100*(successes_right-successes_left)/n,
                mean_capped_frames_delta=difference/n, mcnemar_exact_two_sided_p=p,
                inference_unit="paired_scene", multiple_comparisons_adjusted=False,
                interpretation="Positive success delta favors candidate; negative frame delta favors candidate. Predefine contrasts for confirmatory inference.")


def load_runs(path: str | Path) -> list[dict]:
    from shepherding.evaluation.artifacts import validate_run
    path = Path(path)
    index = None
    if (path / "manifest.json").is_file():
        locations = [path]
    else:
        try:
            index = json.loads((path / "benchmark.json").read_text(encoding="utf-8"))
            if index.get("schema_version") != "asi-benchmark-v1" or index.get("status") != "complete":
                raise ValueError("incomplete or unsupported benchmark")
            names = index["runs"]
            if not isinstance(names, list) or not names or len(names) != len(set(names)):
                raise ValueError("benchmark must list distinct run directories")
            if any(not isinstance(name, str) or Path(name).name != name or name in (".", "..") or "\\" in name for name in names):
                raise ValueError("invalid run directory")
            locations = [path / name for name in names]
            seeds = index["seeds"]
            if not isinstance(seeds, list) or any(type(seed) is not int or seed < 0 for seed in seeds) or len(seeds) != len(names) or len(seeds) != len(set(seeds)):
                raise ValueError("declared benchmark seeds must match every run exactly once")
            if not isinstance(index["controller"], str) or not index["controller"]:
                raise ValueError("benchmark must declare a controller")
        except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
            raise ValueError(f"invalid benchmark: {error}") from error
    records = []
    for location in locations:
        record = validate_run(location)
        records.append(record)
    if index is not None:
        actual_seeds = [record["manifest"]["seed"] for record in records]
        if len(set(actual_seeds)) != len(actual_seeds) or set(actual_seeds) != set(index["seeds"]):
            raise ValueError("benchmark run seeds disagree with its declared scene set")
        if any(record["manifest"]["controller"] != index["controller"] for record in records):
            raise ValueError("benchmark run controller disagrees with its declared controller")
    return records
