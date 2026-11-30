# CodeMate AI & DevFactory AI

> **AIVAR Innovations Capstone — Project 1 & 2**
> Pure-Python autonomous agent and multi-agent SDLC factory, built from first principles.
> No LangChain, AutoGen, or CrewAI.


---

## What it is

**Project 1 — CodeMate AI** is a single-agent autonomous coding assistant that:
- Accepts a plain-English programming task.
- Plans execution steps with `update_plan` / `show_plan`.
- Writes files, executes Python scripts and shell commands, runs tests.
- Self-diagnoses failures and patches code until all tests pass or the iteration budget is spent.
- Uses a strict **ReAct** (Reason → Act → Observe) loop backed directly by the Groq API — no framework wrappers.

**Project 2 — DevFactory AI** is a multi-agent SDLC assembly line that:
- Decomposes an idea into a 7-stage pipeline: Requirements → Design → Development → Testing → Debugging → Review → Documentation.
- Isolates each agent to a minimal, least-privilege toolset and sandboxed filesystem path.
- Enforces 6 quality gates (G1–G6) before promoting artifacts to the next stage.
- Records full structured observability (tokens, duration, traceability, findings) and generates a `RUN_REPORT.md`.
- Provides a CLI (`factory.py`) and a live Streamlit dashboard with approval buttons.

---

## Architecture

```
┌────────────────────────────────────────────────────────────────────┐
│                   User Interfaces                                  │
│         Streamlit UI (app.py)  │  CLI (cli.py / factory.py)        │
└────────────────────┬───────────┴───────────────────┬──────────────┘
                     │                               │
            Project 1│                      Project 2│
                     ▼                               ▼
┌───────────────────────────┐   ┌──────────────────────────────────────┐
│    CodeMate Agent         │   │       DevFactory Orchestrator         │
│  (agent/agent.py)         │   │  (devfactory/orchestrator/pipeline.py)│
│                           │   │                                      │
│  ┌──────────────────────┐ │   │  Requirements Analyst                │
│  │   ReAct Loop         │ │   │      ↓  [Gate G1: unique IDs]        │
│  │  LLM ↔ Tools ↔ Obs  │ │   │  Architect                           │
│  │  Max N iterations    │ │   │      ↓  [Gate G2: manifest valid]    │
│  └──────────────────────┘ │   │  Developer                           │
│                           │   │      ↓  [Gate G3: compile + ruff]   │
│  ┌──────────────────────┐ │   │  Tester                              │
│  │  Groq LLM Client     │ │   │      ↓  [Gate G4: tests ≥70% cov]   │
│  │  (llm_client.py)     │ │   │  Debugger ──┐ (max 3 cycles)        │
│  │  Retry 429 & 5xx     │ │   │      ↑──────┘                       │
│  └──────────────────────┘ │   │  Reviewer                            │
│                           │   │      ↓  [Gate G5: 0 criticals]      │
│  ┌──────────────────────┐ │   │  Documenter                          │
│  │  Tool Registry       │ │   │      ↓  [Gate G6: docs complete]    │
│  │  (tool_registry.py)  │ │   │                                      │
│  │  File / Exec tools   │ │   │  ArtifactStore  │  EventLog          │
│  └──────────────────────┘ │   │  RunMetrics     │  Traceability      │
└───────────────────────────┘   └──────────────────────────────────────┘
                     │                               │
                     └───────────┬───────────────────┘
                                 ▼
                    ┌────────────────────────┐
                    │   Groq API             │
                    │   (openai/gpt-oss-120b)│
                    │   Backoff: 429 & 5xx   │
                    └────────────────────────┘
```

---

## Quick Start

### Prerequisites

```bash
python -m pip install -r requirements.txt
cp .env.example .env        # add GROQ_API_KEY=gsk_...
```

### Project 1 — Run the single agent

```bash
# Interactive Streamlit UI
streamlit run app.py

# CLI
python cli.py "Write a Python function that finds all prime numbers up to N using the Sieve of Eratosthenes, and test it with pytest."
```

### Project 2 — Run the factory pipeline

```bash
# Full 7-stage SDLC run
python factory.py run "Build a URL shortener REST API with analytics"

# With human approval gates after requirements and design
python factory.py run "Build a task manager CLI" --approve-stages

# Resume a failed run
python factory.py run "Build a URL shortener REST API" --resume <run_id>

# List past runs
python factory.py list

# Generate a run report
python factory.py report <run_id>

# Launch the live dashboard
streamlit run devfactory/ui/app.py
```

---

## Example Run

```
$ python factory.py run "Build a library management REST API for books, patrons, and loans"

[Stage 1/7] Requirements Analyst ...  PASSED  (R-001..R-005, 5 acceptance criteria)
[Stage 2/7] Architect            ...  PASSED  (8 files, 3 endpoints, 2 models)
[Stage 3/7] Developer            ...  PASSED  (ruff OK, all 8 files compile)
[Stage 4/7] Tester               ...  PASSED  (13 tests, 71% coverage)
[Stage 5/7] Debugger             ...  SKIPPED (0 failures)
[Stage 6/7] Reviewer             ...  PASSED  (0 critical, 2 minor findings)
[Stage 7/7] Documenter           ...  PASSED  (README.md + docs/ARCHITECTURE.md)

✅ Pipeline completed in 59s  |  99,735 tokens  |  Run ID: run_library_api
   Report: runs/run_library_api/RUN_REPORT.md
```

---

## Agents Table (DevFactory)

| Agent | Reads | Writes | Allowed Tools |
|:------|:------|:-------|:-------------|
| **Requirements Analyst** | Idea (string) | `requirements.md`, `requirements.json` | `create_file`, `read_file`, `update_plan` |
| **Architect** | `requirements.json` | `design.md`, `manifest.json` | `create_file`, `read_file`, `update_plan` |
| **Developer** | `manifest.json`, `design.md` | `src/` only | `create_file`, `edit_file`, `read_file`, `list_files`, `execute_python`, `run_shell` |
| **Tester** | `requirements.json`, `manifest.json`, `src/` | `tests/` only | `create_file`, `edit_file`, `read_file`, `run_tests` |
| **Debugger** | `test_report.json`, `src/`, tracebacks | `src/` only (no tests!) | `edit_file`, `read_file`, `execute_python` |
| **Reviewer** | `src/`, `tests/` | `review.json`, `review.md` (read-only on code) | `read_file`, `list_files`, `create_file` |
| **Documenter** | All artifacts | `README.md`, `docs/` | `create_file`, `read_file`, `list_files` |

---

## Quality Gates

| Gate | Stage | Condition | On Failure |
|:-----|:------|:----------|:-----------|
| **G1** | Requirements | Unique requirement IDs, ≥1 acceptance criterion each | Retry analyst (max 2) |
| **G2** | Design | All file paths in `src/` or `tests/`, every R-xxx mapped | Retry architect (max 2) |
| **G3** | Development | All `.py` files compile (`py_compile`), `ruff` clean | Developer patches and retries |
| **G4** | Testing | All tests pass, line coverage ≥ 70% | Enter Debugger loop (max 3 cycles) |
| **G5** | Review | Zero critical security findings | Send criticals back to Developer, re-run Tester |
| **G6** | Documentation | `README.md` and `docs/` exist with setup/usage/tests sections | Retry documenter |

---

## Safety Model

**What is enforced at runtime:**

| Control | Implementation |
|:--------|:---------------|
| Workspace jail | `resolve_safe_path()` — every file operation resolves against `workspace_dir` and raises `PermissionError` on escape attempts |
| Approval gate | `require_user_approval=True` blocks overwrites and new-file creation until `approved=True` is set by the agent controller (never by the model) |
| AST security scan | All `.py` targets (`execute_python`, `run_tests`, `run_shell`) are AST-scanned before execution for `eval`, `exec`, `__import__`, `subprocess` with literal shell strings |
| Shell allowlist | `run_shell` only permits commands from an explicit allowlist (`py_compile`, `pip install <safe-name>`, `ruff`, `pytest`) |
| Secret redaction | All logs and reports pass through `redact_secrets()` — API keys matching `gsk_[A-Za-z0-9]{40,}` are masked as `gsk_...xxxx` |
| Agent filesystem isolation | Each DevFactory agent's `writable_dirs` is enforced; writes outside the allowed set raise `PermissionError` |
| Model trust boundary | `approved` values supplied by the model in tool call arguments are **ignored**; the agent controller sets `approved` from its own decision |

**Known Limits** — see [docs/SAFETY.md](docs/SAFETY.md).

---

## Limitations (Honest)

1. **Groq free-tier rate limits** — The `openai/gpt-oss-120b` model has a 200,000 tokens-per-day limit on the on-demand tier. Complex factory runs (~100k tokens) can exhaust the daily quota; the harness backs off and checkpoints progress.
2. **No persistent state across process restarts** — The agent's conversation history lives in memory; a crash loses the context. DevFactory partially mitigates this with `--resume` and `state.json`.
3. **AST scan is best-effort** — The scanner catches common dangerous patterns but is not a formal security verifier. Code that dynamically imports modules or uses obfuscated strings is not caught.
4. **Model may hallucinate** — The agent uses the model's own judgment to plan and generate code. Quality gates catch failures, but there is no formal correctness proof.
5. **Single-model dependency** — Both systems depend on `openai/gpt-oss-120b` on Groq. The model family and provider are configurable via `--model`, but no fallback provider is implemented.
6. **Coverage gate is a floor, not a ceiling** — G4 requires ≥ 70% line coverage but does not validate test quality or mutation coverage.

---

## Evaluation Summary

Full results in [docs/EVALUATION.md](docs/EVALUATION.md).

| Idea | Complexity | System A (CodeMate) | System B (DevFactory) |
|:-----|:-----------|:--------------------|:----------------------|
| Expense Tracker CLI | low | ❌ Groq tool-call JSON parse error | ❌ Rate-limited (TPD exhausted) |
| Library Management REST API | high | ❌ Rate-limited (TPD exhausted after prior runs) | ✅ 13/13 tests, 71% cov, 100% reqs |

> **Why only two rows?** The evaluation was run against the Groq on-demand free tier (200k TPD). After the Library API runs consumed the daily quota, remaining benchmarks hit the rate limit. All failures are reported honestly with real error messages — no results are fabricated. Run with `python benchmarks/evaluate.py --resume` after the quota resets (UTC midnight) to complete remaining benchmarks.

---

## Project Structure

```
CodeMate_AI/
├── agent/                        # Project 1 — single-agent core
│   ├── agent.py                  # ReAct loop controller
│   ├── llm_client.py             # Groq API gateway
│   ├── diagnostics.py            # Traceback parser & structured reports
│   └── prompts.py                # System prompt
├── tools/                        # Shared tool implementations
│   ├── file_tools.py             # Sandboxed file operations
│   ├── execution_tool.py         # Python + shell execution engine
│   └── tool_registry.py          # Schema generation & dispatcher
├── devfactory/                   # Project 2 — multi-agent factory
│   ├── agents/                   # One module per agent
│   │   ├── base.py               # AgentSpec + BaseAgent
│   │   ├── requirements.py       # Requirements Analyst
│   │   ├── design.py             # Architect
│   │   ├── coding.py             # Developer
│   │   ├── testing.py            # Tester
│   │   ├── debugging.py          # Debugger
│   │   ├── review.py             # Code Reviewer
│   │   └── documenter.py         # Documenter
│   ├── artifacts/                # Typed data models + store
│   │   ├── models.py             # Requirement, DesignManifest, TestReport, ...
│   │   ├── store.py              # ArtifactStore (JSON + markdown I/O)
│   │   └── validators.py         # G1 & G2 validators
│   ├── orchestrator/             # Pipeline state machine
│   │   ├── pipeline.py           # FactoryPipeline (7 stages)
│   │   ├── gates.py              # Quality gate functions G1–G6
│   │   ├── state.py              # Persistent run state (state.json)
│   │   └── traceability.py       # Requirement → test traceability matrix
│   ├── observability/            # Metrics, events, reports
│   │   ├── events.py             # Structured event log (events.jsonl)
│   │   ├── metrics.py            # Token/duration/iteration aggregation
│   │   ├── redaction.py          # Secret masking in logs & reports
│   │   └── report.py             # RUN_REPORT.md generator
│   ├── prompts/                  # Agent system prompts (Markdown)
│   └── ui/                       # Streamlit dashboard
│       └── app.py
├── benchmarks/                   # Evaluation harness
│   ├── ideas.json                # 4 benchmark tasks (low→very_high)
│   └── evaluate.py               # A vs B comparison runner
├── docs/                         # Formal documentation
│   ├── ARCHITECTURE.md           # Deep-dive system design
│   ├── SAFETY.md                 # Threat model & known limits
│   ├── EVALUATION.md             # Benchmark results
│   └── adr/                      # Architecture Decision Records
│       ├── ADR-001-no-frameworks.md
│       ├── ADR-002-typed-artifacts.md
│       ├── ADR-003-least-privilege-agents.md
│       ├── ADR-004-quality-gates.md
│       ├── ADR-005-human-approval.md
│       └── ADR-006-vendored-core.md
├── tests/                        # Full test suite (241 tests, 1 skipped)
├── runs/                         # Git-ignored agent run outputs
├── workspace/                    # Git-ignored agent workspace
├── app.py                        # Streamlit UI (Project 1)
├── cli.py                        # CLI entry point (Project 1)
├── factory.py                    # CLI entry point (Project 2)
├── config.py                     # Shared configuration dataclass
├── ruff.toml                     # Linter configuration
├── pytest.ini                    # Test configuration with coverage
├── requirements.txt              # Runtime dependencies
├── requirements-dev.txt          # Development dependencies
├── LICENSE                       # MIT License
└── SECURITY.md                   # Responsible disclosure policy
```

---

## Running Tests

```bash
# Full suite (all mocked — no API key needed)
python -m pytest tests -q

# With coverage report
python -m pytest tests --cov=. --cov-report=term-missing -q

# Lint
python -m ruff check .
```

---

## License

MIT — see [LICENSE](LICENSE).
