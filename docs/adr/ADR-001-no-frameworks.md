# ADR-001: No Agent Frameworks

**Status**: Accepted  
**Date**: 2026-11-17

## Context

LangChain, AutoGen, and CrewAI provide high-level abstractions for multi-agent orchestration, tool calling, and memory. The question was whether to build on one of these frameworks or implement the agent loop from first principles.

## Decision

We implement all agent logic directly against the Groq API using Python `dataclasses`, plain `dict` conversation history, and direct function calls. No third-party agent framework is a dependency.

## Rationale

1. **Transparency** — Every step of the ReAct loop, approval gate, and tool dispatch is in our code and readable. Framework magic makes debugging opaque.
2. **Auditability** — The capstone requires demonstrating understanding of the internals. A thin wrapper over a framework would not demonstrate this.
3. **Minimal attack surface** — Each additional framework dependency adds transitive packages and potential security advisories.
4. **Stability** — LangChain and AutoGen have broken their APIs across minor versions. First-principles code has no such dependency.

## Consequences

- More code to write and maintain in `agent/agent.py`, `tools/`, and `devfactory/agents/`.
- No out-of-box features like vector memory or retrieval-augmented generation (acceptable for this scope).
- Full control over the approval gate, secret redaction, and AST scanner.
