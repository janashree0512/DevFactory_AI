# ADR-002: Typed Artifacts with Python Dataclasses

**Status**: Accepted  
**Date**: 2026-11-18

## Context

Agent stages pass structured data between them: requirements, design manifests, test reports, review findings. These could be untyped `dict` objects or typed Python dataclasses.

## Decision

All inter-agent artifacts are typed Python `@dataclass` objects defined in `devfactory/artifacts/models.py`. JSON serialization uses `dataclasses.asdict()`. The store (`ArtifactStore`) loads JSON back into typed instances via `from_dict()` class methods.

## Rationale

1. **IDE support** — Type-annotated fields give autocomplete and static analysis.
2. **Validation** — Field types are checked at construction time; missing required fields raise `TypeError` immediately.
3. **Traceability** — Typed classes make it easy to identify what each stage produces and consumes.
4. **Zero extra dependencies** — `dataclasses` is in the Python standard library.

## Consequences

- Each artifact type needs a `from_dict()` deserializer (a few lines of boilerplate).
- Dataclasses with complex nested types need manual nested deserialization.
- No runtime schema validation beyond Python's own type system (validators in `validators.py` fill this gap).
