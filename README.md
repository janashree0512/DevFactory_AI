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
│                           │   │      ↓  [Gate G3: compile+ruff+venv] │
│  ┌──────────────────────┐ │   │  Tester                              │
│  │  Groq LLM Client     │ │   │      ↓  [Gate G4: tests ≥80% cov]   │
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

### 1. Live Pipeline Execution (`runs/run_build_a_library_manageme_1796060079`)

Observed live Groq execution (`openai/gpt-oss-120b`) recorded in `runs/run_build_a_library_manageme_1796060079/state.json`:

```text
$ python factory.py run "Build a library management REST API for books, patrons, and loans"

  ✓ [1/7] Requirements (RequirementsAgent)    ... PASSED (G1, 12,546 tokens, 46.78s)
  ✓ [2/7] Architecture & Design (DesignAgent) ... PASSED (G2, 13,545 tokens, 139.08s)
  ✗ [3/7] Development (DeveloperAgent)        ... FAILED (26,867 tokens, 239.85s)

Run ID: run_build_a_library_manageme_1796060079 | Status: FAILED
Total Duration: 425.72s | Total Tokens: 52,958 (36,607 prompt + 16,351 completion) | Iterations: 17
Stop Reason: Groq 413 TPM rate limit (Limit 8,000, Requested 8,130); --resume failed because .env had placeholder GROQ_API_KEY
```

### 2. Offline / Deterministic Demo Run (`runs/run_library_api`) & Benchmark Record (`benchmarks/eval_results.json`)

The `runs/run_library_api` folder is an **offline / deterministic demo run** (`agent_invoked: no`, `0` tokens, `0.30s` — no live LLM agents were invoked when recording `state.json`). Its saved `RUN_REPORT.md` contains:

```text
Run ID: run_library_api (Offline Demo — no LLM calls) | Idea: Build a library management REST API | Status: COMPLETED
Requirements: R-001..R-015 (15 requirements) | Gate G1: PASSED (deterministic)
Design:       8 modules, 16 manifest files, 11 endpoints, 4 data models | Gate G2: PASSED (deterministic)
Development:  8 src/ files compile + ruff clean | Gate G3: PASSED (deterministic)
Testing:      13/13 passed in 3.45s, 71.0% coverage (under prior 70.0% threshold) | Gate G4: PASSED (deterministic)
Debugging:    SKIPPED (0 defects)
Review:       0 critical, 0 major, 0 minor findings | Gate G5: PASSED (deterministic)
Documentation: README.md + docs/ARCHITECTURE.md | Gate G6: PASSED (deterministic)
Traceability: 6 PASSED, 4 UNTESTED (R-005, R-008, R-009, R-010 keyword/test-name mismatches)
```

In `benchmarks/eval_results.json`, the recorded `Library Management REST API` run for System B (`DevFactory`) completed in `59.0s` with `99,735` tokens, `13/13` tests passing, `71.0%` coverage, `100.0%` requirements covered, and `11` debug cycles.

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
| **G3** | Development | All `.py` files compile (`py_compile`), `ruff` clean, venv requirements install, app import + route contract check | Developer patches and retries |
| **G4** | Testing | All tests pass, line coverage ≥ 80%, non-vacuous tests, every requirement ID covered, manifest test files exist | Tester retry once, then Debugger loop (max 3 cycles) |
| **G5** | Review | Zero critical security findings (static + LLM review) | Send criticals back to Developer, re-run Tester |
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

1. **Groq free-tier rate limits** — On-demand Groq limits on `openai/gpt-oss-120b` include an `8,000` tokens-per-minute (TPM) cap (observed in `runs/run_build_a_library_manageme_1796060079`, which failed in `development` at `52,958` tokens / `425.72s` requesting `8,130` TPM) as well as daily rate-limit retries (recorded in `benchmarks/eval_results.json` after the `99,735`-token benchmark run). The harness backs off and checkpoints progress via `--resume`.
2. **No persistent state across process restarts** — The agent's conversation history lives in memory; a crash loses the context. DevFactory partially mitigates this with `--resume` and `state.json`.
3. **AST scan is best-effort** — The scanner catches common dangerous patterns but is not a formal security verifier. Code that dynamically imports modules or uses obfuscated strings is not caught.
4. **Model may hallucinate** — The agent uses the model's own judgment to plan and generate code. Quality gates catch failures, but there is no formal correctness proof.
5. **Single-model dependency** — Both systems depend on `openai/gpt-oss-120b` on Groq. The model family and provider are configurable via `--model`, but no fallback provider is implemented.
6. **Coverage gate is a floor, not a ceiling** — G4 requires ≥ 80% line coverage plus non-vacuous per-requirement assertions, but does not validate mutation coverage.

---

## Evaluation Summary

Full results in [docs/EVALUATION.md](docs/EVALUATION.md).

| Idea | Complexity | System A (CodeMate) | System B (DevFactory) |
|:-----|:-----------|:--------------------|:----------------------|
| Expense Tracker CLI | low | ❌ Failed (`21.6s`, `0` tokens) — Groq tool-call JSON parse error | ❌ Failed (`16.0s`, `0` tokens) — Rate-limited in `requirements` |
| Library Management REST API | high | ❌ Failed (`14.5s`, `0` tokens) — Rate-limited after 3 retries | ✅ Passed (`59.0s`, `99,735` tokens, `13/13` tests, `71.0%` cov, `100.0%` reqs) |

> **Why only two ideas?** The evaluation in `benchmarks/eval_results.json` ran against the Groq on-demand tier. After the `Library Management REST API` run consumed `99,735` tokens, subsequent runs hit Groq rate limits. All failures are reported honestly with real error messages — no results are fabricated. Run with `python benchmarks/evaluate.py --resume` after rate limits reset to complete remaining benchmarks.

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
├── tests/                        # Full test suite (301 passed, 1 skipped)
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

## Troubleshooting

### Groq Daily Token Quota (TPD — 200,000 tokens/day)

On Groq's on-demand tier, models such as `openai/gpt-oss-120b` and `openai/gpt-oss-20b` enforce both a per-minute limit (`8,000` TPM) and a daily limit (`200,000` TPD):

- **TPM (per-minute) 429 responses** automatically back off and retry.
- **TPD (daily) 429 responses** cannot succeed with short retries, so DevFactory AI stops immediately without retrying, saves all completed stage artifacts and metrics, and marks the run as `paused_quota` (not `failed`).

**How to recover:**

1. **Wait for the daily quota window to reset** (see the wait duration reported in the pause banner or `state.json`), then resume from the exact paused stage without losing completed work:
   ```bash
   python factory.py run --resume <run_id>
   ```
   Or click **`🔄 Resume Run (--resume)`** in the Streamlit dashboard (`streamlit run devfactory/ui/app.py`).
2. **Resume immediately with another model** that has remaining quota (for example `openai/gpt-oss-20b`), either via CLI or via **Resume Model** in the UI:
   ```bash
   python factory.py run --resume <run_id> --model openai/gpt-oss-20b
   ```
   > **Note:** Resuming with a smaller model (`openai/gpt-oss-20b`) uses a different model quota pool and may change code-generation and review output quality compared to `openai/gpt-oss-120b`.

---

## License

MIT — see [LICENSE](LICENSE).


![alt text](mermaid-diagram.svg)
