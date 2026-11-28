"""Code and runtime provenance for honest reproducibility claims."""
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import numpy as np
import config as legacy

LEGACY_MODULES = (
    "config", "control_types", "detector", "dynamics", "environment", "execution_contract",
    "experiment_audit", "forecast_selector", "high_level_controller", "low_level_controller",
    "mode_forecast", "mpc_completion_controller", "mpc_component_ablation", "mpc_controller",
    "realtime_clock", "realtime_controller", "realtime_joint_controller", "responses_api_backend",
    "target_handoff", "vllm_backend", "vllm_input", "vllm_named_input",
)


def repository_root() -> Path:
    return Path(legacy.__file__).resolve().parent


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance() -> dict:
    root = repository_root()
    package = Path(__file__).resolve().parents[1]
    sources = {f"legacy/{name}.py": sha256(root / f"{name}.py")
               for name in LEGACY_MODULES if (root / f"{name}.py").is_file()}
    sources.update({f"shepherding/{path.relative_to(package).as_posix()}": sha256(path)
                    for path in sorted(package.rglob("*.py"))})
    try:
        commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL).strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    return dict(git_commit=commit, git_dirty=dirty, source_sha256=sources,
                python=sys.version.split()[0], numpy=np.__version__, platform=platform.platform())


def verify_baseline(root: Path | None = None) -> dict:
    root = repository_root() if root is None else Path(root)
    manifest_path = root / "baselines" / "legacy_manifest.json"
    if not manifest_path.is_file():
        raise ValueError("baseline manifest requires the source checkout; run from an editable installation")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    changed = [name for name, digest in manifest["files"].items()
               if not (root / name).is_file() or sha256(root / name) != digest]
    return dict(ok=not changed, baseline_commit=manifest["commit"], checked_files=len(manifest["files"]), changed_files=changed)
