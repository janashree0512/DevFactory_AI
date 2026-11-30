# ADR-003: Least-Privilege Agent Isolation

**Status**: Accepted  
**Date**: 2026-11-19

## Context

DevFactory agents (Developer, Tester, Debugger) all operate on the same project filesystem. Without isolation, any agent can overwrite any file, undermining traceability and correctness guarantees. For example, a Debugger that edits test files could make all tests pass trivially.

## Decision

Each `AgentSpec` declares an explicit `writable_dirs: list[str]` allowlist. `BaseAgent.run()` intercepts every `create_file` and `edit_file` tool call and resolves the target path against the allowlist before dispatching. Writes outside the allowlist raise `PermissionError` and are logged as security events.

The Debugger explicitly cannot write to `tests/`; the Tester cannot write to `src/`. If the Debugger believes a test is wrong, it writes a "dispute" entry to `disputes.json`; the Tester then reviews disputed tests once.

## Rationale

1. **Correctness** — Prevents self-affirmation bias where the same agent writes trivially-passing tests for its own code.
2. **Auditability** — Write events are traced; unexpected writes are security events.
3. **Defense in depth** — Even if the model's output is manipulated, the allowed-write check is in Python, not in the model.

## Consequences

- Each agent needs an explicit `writable_dirs` configuration.
- Cross-agent coordination (e.g., dispute resolution) requires a protocol (the dispute log).
- Error messages must be clear so the agent can understand why a write was rejected.
