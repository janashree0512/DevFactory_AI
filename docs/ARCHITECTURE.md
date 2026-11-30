# DevFactory AI — Architecture Deep Dive

## 1. Overview

DevFactory AI is a multi-agent SDLC pipeline. The key design premise is that **division of labor reduces context pollution**: each agent operates on a small, deterministic slice of the problem, sees only the artifacts it needs, and writes only to paths it owns.

## 2. Project 1 — CodeMate Single Agent

### 2.1 ReAct Loop

```
while iteration < max_iterations:
    response = llm.chat(history)
    if response.tool_calls:
        for call in response.tool_calls:
            result = registry.dispatch(call.name, call.args)
            history.append(tool_result(result))
    elif response.finish_reason == "stop":
        break
```

The loop has three hard stops: iteration budget, repeated-failure guard (3 consecutive identical errors), and explicit model `stop` with no tool calls.

### 2.2 Approval Trust Boundary

`approved` is **never** read from the model's tool call arguments. `agent.py` injects `approved` from its own state (`auto_approve` flag or the user callback) after the tool call is parsed:

```python
args["approved"] = auto_approve or (approval_callback(name, args) if approval_callback else False)
```

### 2.3 Sandboxed File Tools

`resolve_safe_path()` raises `PermissionError` for:
- Absolute paths
- Paths that resolve outside `workspace_dir` (traversal via `../`)
- Empty or whitespace-only paths

### 2.4 AST Security Scan

Before every `execute_python`, `run_tests`, or `run_shell` call, all target `.py` files are parsed with `ast.parse()` and walked. The scanner rejects:
- `eval(...)` / `exec(...)` calls
- `__import__(...)` with dynamic arguments
- `subprocess.run`/`Popen` with literal shell strings
- `os.system(...)` / `os.popen(...)`

## 3. Project 2 — DevFactory Pipeline

### 3.1 State Machine

```
[requirements] → G1 → [design] → G2 → [development] → G3
   → [testing] ↔ G4 ↔ [debugging (max 3)] → [review] → G5 → [documentation] → G6
```

Each stage:
1. Emits a `stage_started` event.
2. Runs `agent.run(ctx)`.
3. Validates artifacts with the gate function.
4. On gate pass: emits `stage_completed`, updates `state.json`.
5. On gate fail: retries up to `max_attempts` or escalates to `stop`.

### 3.2 ArtifactStore

All artifact I/O goes through `ArtifactStore` bound to `runs/<run_id>/`:

```python
store.save_json("requirements", req_doc)   # → runs/<run_id>/requirements.json
store.save_markdown("design", design_md)   # → runs/<run_id>/design.md
store.load_json("test_report")             # ← runs/<run_id>/test_report.json
```

The project workspace is at `runs/<run_id>/project/` — the Developer, Tester, and Debugger operate there.

### 3.3 Agent Isolation

Each `AgentSpec` declares:
- `allowed_tools`: the only tools the agent can call
- `writable_dirs`: the only absolute paths the agent may write to (checked in `BaseAgent.run()` before every tool call)
- `model`: the LLM model (default: same as global config)
- `max_iterations`: per-agent budget

A write attempt to a path outside `writable_dirs` raises `PermissionError` and is logged as a security event.

### 3.4 Traceability Matrix

After the pipeline completes, `traceability.py` builds a matrix:

```
Requirement → Design Module → Source File → Test Function → Pass/Fail
```

Stored as `traceability.json` and rendered as a Markdown table in `RUN_REPORT.md`.

### 3.5 Observability

Events are streamed to `runs/<run_id>/events.jsonl` as newline-delimited JSON. The Streamlit dashboard reads this file with a polling loop to display live progress.

`RunMetrics` aggregates per-stage:
- `prompt_tokens`, `completion_tokens`, `total_tokens`
- `duration_seconds`
- `iterations`
- `correction_attempts`
- `tool_calls`
- `gate_result`

## 4. Secret Handling

`redaction.py` applies a regex over every string before it enters a log line or report:

```python
PATTERNS = [
    (re.compile(r'gsk_[A-Za-z0-9]{10,}'), 'gsk_...xxxx'),
    (re.compile(r'Bearer\s+[A-Za-z0-9\-_]{20,}'), 'Bearer ...xxxx'),
]
```

The pattern list is extensible. Tests verify that a fake key `gsk_FAKEKEYABCDEFGH1234567890` is never present in the report output.

## 5. Benchmark Harness

`benchmarks/evaluate.py` runs both systems against each idea and writes `benchmarks/eval_results.json` after every task (checkpoint). The `--resume` flag skips already-completed tasks. Rate-limit errors are caught, backed off (exponential up to 60s), and recorded honestly — results are never fabricated.

## 6. Technology Stack

| Component | Technology | Rationale |
|:----------|:-----------|:----------|
| LLM API | Groq (`openai/gpt-oss-120b`) | High throughput, tool-calling support |
| Data models | Python `dataclasses` | Typed, zero-dependency, serializable |
| Artifact storage | Plain JSON + Markdown files | Human-readable, git-diffable |
| Test framework | `pytest` + `pytest-cov` | Standard, well-understood |
| Linter | `ruff` | Fast, configurable |
| UI | Streamlit | Rapid prototyping, Python-native |
| CI | GitHub Actions | Zero-cost for public repos |
