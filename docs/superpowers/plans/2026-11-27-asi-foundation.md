# ASI Foundation Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans to implement this plan task-by-task. Independent audits and final review use fresh agents.

**Goal:** Deliver a runnable, tested ASI research foundation on a new fork branch.
**Architecture:** Add modular interfaces and a CPU reference runtime alongside the frozen legacy implementation; keep training and formal scientific validation gated.
**Tech Stack:** Python 3.10+, NumPy, existing legacy modules, JSON/JSONL, unittest/pytest.
**Spec:** `docs/superpowers/specs/2026-11-27-asi-foundation-design.md`

## Global Constraints

- Preserve original Python modules and test behavior byte-for-byte.
- New branch only; no main changes, no destructive cleanup, no API calls in defaults.
- Legacy task semantics and per-instance state isolation are required.
- Hide simulator type labels from controller observations; mark privileged forecasts.
- All run artifacts are exclusive-create and versioned; results are measured only.
- Future learning, robust closed-loop guarantees and Qwen benefit remain unclaimed.

## Review Focus

- Terminal checks at the final frame, initial terminal states, and repeated stepping.
- RNG/config/controller isolation between interleaved simulations.
- Model truth accidentally crossing the observable-state interface.
- Tampered, truncated or duplicate run data entering paired benchmark comparisons.
- Delayed candidates evaluated on the wrong detector/target-memory snapshot.

### Task 1: Frozen baseline and simulation migration

**Files:** `pyproject.toml`, `src/shepherding/{configuration,cli}.py`, `src/shepherding/{simulation,observation,controllers,dynamics,detection}/`, `baselines/legacy_manifest.json`, `tests/asi/test_simulation.py`.
**Interfaces:** `ScenarioConfig`, `Simulation`, `RuleController`, `run_episode`.

- [x] Capture original test result and source hashes.
- [x] Write and run parity, terminal-boundary and independence tests; expected failure before implementation.
- [x] Implement local-RNG initialization, per-instance settings, label-free observations and legacy-equivalent updates.
- [x] Run tests; compare normal seed 70 at caps 144 and 145, plus heterogeneous cases.

### Task 2: Dataset and benchmark artifacts

**Files:** `src/shepherding/evaluation/`, `datasets/schemas/`, `datasets/manifests/`, `tests/asi/test_artifacts.py`, `tests/asi/test_evaluation.py`.
**Interfaces:** `write_run`, `validate_run`, `assign_split`, `compare_runs`.

- [x] Test exclusive outputs, hashes, split grouping, non-finite/invalid input rejection and paired statistics.
- [x] Implement full-precision state/action export with privileged truth separate; provenance and explicit task semantics.
- [x] Implement paired scene-level metrics with mismatch and duplicate rejection.
- [x] Verify real run exports and inspect JSON/JSONL contents.

### Task 3: Candidate and intervention boundaries

**Files:** `src/shepherding/controllers/candidates.py`, `src/shepherding/intervention/`, `src/shepherding/world_model/`, `experiments/delay_robustness/`, `tests/asi/test_intervention.py`.
**Interfaces:** immutable `Candidate`, candidate-provider protocol, known-model forecast, robust admission result and single-intervention delay audit.

- [x] Test stale/invalid proposals, strict positive robust advantage, detector-memory cloning, no mutation and no-LLM operation.
- [x] Implement finite numeric candidates, exact legacy commitment/release forecast, known-delay propagation and conservative gate utility.
- [x] Add a CPU-only delay experiment with explicit horizon, delay, truth access and counterfactual assumptions.
- [x] Verify a small actual delay study and compare zero-delay consistency.

### Task 4: Research roadmap and operational documentation

**Files:** `README.md`, `docs/asi/`, per-module/baseline/experiment README files, `configs/`, `deployment/`, `visualization/`.

- [x] Archive original README unchanged, add ASI overview and Mermaid architecture.
- [x] Document the approved phases, themes, acceptance gates, dataset protocol and machine roles.
- [x] Supply CPU commands, optional Spark/model workflow, and explicit implemented/planned status.
- [x] Run documented CLI examples, full legacy/new tests and package installation check.
- [x] Fresh whole-branch review and regression fixes; tested branch ready for the authorized commit/push. Remote publication is verified separately against the Git ref.
