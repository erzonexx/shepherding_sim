# ASI foundation: approved design and delivery boundary

The user approved Adaptive Shepherding Intelligence (ASI), a five-layer research
architecture, and authorized a new branch pushed to their fork. The research line
is independent. This branch establishes the runnable migration foundation; the
multi-month experiments, learned models and scientific conclusions are subsequent
milestones, not results that scaffolding can claim.

## Architecture

Simulation → observable state / behavioral estimation → interchangeable candidate
generators → intervention evaluation and admission → low-level execution. Dataset
and benchmark services record and evaluate the closed loop. Qwen is optional.

## Decisions for this branch

- Keep existing root modules, tests, experiment scripts and research notes byte-for-byte.
  Record upstream commit 799a7ccd55303b10a0923867102aae04dbe37aef and source hashes.
- Add an installable `src/shepherding` package and `asi` CLI, with no network calls
  in default commands. Source checkout remains the supported research workflow.
- Reuse legacy dynamics and low-level rule controller through per-instance settings.
  Isolate RNG, detector and controller memory per episode. Verify every physical
  frame against `SwarmEnv`; keep legacy pre-motion, strict-radius success semantics.
- Record physics in discrete frames. A nominal display frequency does not rescale
  dynamics or establish real-time execution. Retention forces stay explicit.
- Controller observations omit true sheep types. Simulator truth is exported to
  a separate privileged artifact. Known-model forecasts must declare their access.
- Provide rules, finite candidate enumeration, a known-model rollout wrapper and
  a delay-study entry point. Candidate generation and admission have separate
  interfaces. The delay study is single-intervention counterfactual analysis, not
  a deployed robust controller or a global controllability certificate.
- Dataset artifacts carry versions, seed, scenario-family split, code/runtime
  provenance, exact state/action traces, full settings and hashes. Refuse overwrites.
- Provide paired scene-level benchmark comparisons; reject unmatched protocols,
  seeds or duplicates. Failures use the configured cap. No fabricated metrics.
- Reserve estimation/learned-model/Qwen/deployment interfaces with explicit status
  documentation. No placeholder implementation that silently pretends to learn.
- Include the approved research roadmap, five themes, stage gates, machine roles,
  reproducible commands, architecture diagram and migration checklist.

## Alternatives considered in the approved conversation

A complete rewrite risks losing validated semantics. Keeping LLM at the center
couples the research to an unproven source of benefit. Incremental migration with
a frozen reference and interchangeable decision components was selected.

## Acceptance

Original tests remain runnable; new tests establish frame parity, independent RNG
and controller state, truth separation, stale/invalid candidate rejection, artifact
integrity and paired evaluation. A CPU-only run, benchmark and delay-study command
complete locally. Push the tested commit to a new fork branch; leave main intact.
