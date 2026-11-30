# ADR-005: Human Approval Gates

**Status**: Accepted  
**Date**: 2026-11-21

## Context

Fully autonomous pipelines can proceed through requirements and design phases that contain errors or misinterpretations of the idea. Catching these early (before code is generated) saves significant token cost and avoids having to discard all downstream artifacts.

## Decision

The orchestrator supports optional human approval gates after the Requirements stage and after the Design stage. When `--approve-stages` is passed, the pipeline pauses, displays the artifact (requirements or design manifest), and waits for the user to type `approve`, `edit <section>`, or `reject`.

- `approve`: pipeline continues.
- `edit <section>`: the agent re-runs with the edited context.
- `reject`: pipeline stops with a clean exit, recording the rejection reason in `state.json`.

In non-interactive mode (CI, benchmark harness), `approve_stages=False` auto-approves and logs `"auto_approved": true` in the event log.

## Rationale

1. **Requirement quality** — LLMs sometimes misinterpret ambiguous ideas. A 10-second human check on requirements prevents 10 minutes of wasted generation.
2. **Auditability** — The event log records whether a human approved or the system auto-approved.
3. **Non-blocking for CI** — Auto-approve in CI ensures the pipeline runs fully automated without interactive prompts.

## Consequences

- Interactive mode requires a human to be present at two specific pipeline points.
- The edit flow requires the agent to re-run a stage, increasing token cost.
- Auto-approval in CI is indistinguishable from no approval from a process standpoint — the event log is the only audit record.
