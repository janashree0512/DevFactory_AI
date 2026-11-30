# ADR-006: DevFactory Vendors the CodeMate Core

**Status**: Accepted  
**Date**: 2026-11-18

## Context

DevFactory AI (Project 2) needs the same core abstractions as CodeMate AI (Project 1): `Config`, `ToolRegistry`, `GroqClient`, file tools, and the execution engine. The options were:
1. Import from the parent project as a Python package.
2. Copy (vendor) the core into `devfactory/core/`.
3. Merge both projects into a single monorepo with shared code at the top level.

## Decision

Both projects share the same repository. DevFactory imports directly from `agent/`, `tools/`, and `config.py` at the top level. The `devfactory/core/` package contains only thin re-exports and the DevFactory-specific configuration layer. No code is duplicated.

## Rationale

1. **Single source of truth** — Bug fixes in `tools/file_tools.py` (e.g., approval gate improvements from Step 1) automatically apply to DevFactory agents without a copy-paste step.
2. **Monorepo simplicity** — One `requirements.txt`, one CI workflow, one test suite.
3. **Easy diffing** — All changes to the shared core are visible in one `git log`.

## Consequences

- `devfactory/` is not independently installable as a package without also having `agent/` and `tools/` on `sys.path`.
- If the projects were to be released separately, a proper packaging split (`pyproject.toml`, published packages) would be needed.
- Circular import risk: `devfactory/` must only import from `agent/` and `tools/`, never the reverse.
