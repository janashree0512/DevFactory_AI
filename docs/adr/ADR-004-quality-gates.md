# ADR-004: Explicit Quality Gates

**Status**: Accepted  
**Date**: 2026-11-20

## Context

A multi-agent pipeline can silently produce low-quality artifacts if each stage simply passes its output to the next. Requirements with no acceptance criteria, manifests with unmapped requirements, and code with zero test coverage would all propagate to the final deliverable.

## Decision

Six quality gates (G1–G6) are explicit Python functions in `devfactory/orchestrator/gates.py`. Each gate is called by the orchestrator after the corresponding agent finishes. A gate returns `(passed: bool, findings: list[str])`. On failure, the orchestrator retries the stage or escalates to a pipeline stop.

| Gate | Condition | On Failure |
|:-----|:----------|:-----------|
| G1 | Unique requirement IDs, ≥1 acceptance criterion each | Retry analyst |
| G2 | All file paths in src/ or tests/, every R-xxx mapped | Retry architect |
| G3 | All .py files compile, ruff clean | Developer patches |
| G4 | All tests pass, coverage ≥ 70% | Debugger loop |
| G5 | Zero critical security findings | Re-run developer + tester |
| G6 | README and docs exist with required sections | Retry documenter |

## Rationale

1. **Fail fast** — Problems are caught at the stage that creates them, not three stages later.
2. **Clear accountability** — Each gate has a single owner stage.
3. **Never fake success** — The orchestrator never marks a stage complete if its gate fails; `state.json` records the real outcome.

## Consequences

- Stricter gates mean more API calls on failure (cost and latency).
- Coverage gate is a floor (70%), not a ceiling — high coverage does not guarantee test quality.
- Gate functions must be kept lightweight (no LLM calls) to avoid cascading costs.
