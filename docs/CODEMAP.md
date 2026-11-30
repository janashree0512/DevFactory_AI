# CodeMate AI & DevFactory AI — Codebase Map (CODEMAP)

> **Architectural File Inventory, Line Counts, and Component Responsibilities**  
> Total active repository files: 114 (excluding temporary run caches and binary artifacts)

---

## 1. Top-Level Entry Points & Configuration

| File | Lines | Purpose |
| :--- | :--- | :--- |
| `factory.py` | 321 | CLI interface for DevFactory (`run`, `list`, `report`) with ANSI stage coloring and stage gates |
| `cli.py` | 177 | CLI interface for Project 1 CodeMate ReAct agent loop |
| `app.py` | 270 | Streamlit interactive UI dashboard for Project 1 CodeMate agent |
| `config.py` | 248 | Single source of truth configuration dataclass (`Config`), `.env` parsing, key validation, path resolution |
| `ruff.toml` | 28 | Ruff linter settings (`line-length = 100`, Python 3.10+, rules `E`, `F`, `W`) |
| `pytest.ini` | 20 | Test runner configuration with automated coverage collection across core, tools, and devfactory |
| `requirements.txt` | 19 | Runtime dependencies (`groq`, `streamlit`, `python-dotenv`, `pytest`, `pytest-cov`, `flask`, `flask-sqlalchemy`) |
| `requirements-dev.txt` | 15 | Development and linting dependencies (`ruff`, `mypy`, `pytest-mock`) |
| `.gitignore` | 60 | Git exclusions (ignores `runs/`, `workspace/*`, `.env`, `venv/`, caches; preserves `.gitkeep`) |
| `LICENSE` | 21 | MIT Open Source License |
| `SECURITY.md` | 32 | Responsible security disclosure policy and response SLAs |
| `README.md` | 291 | Comprehensive project documentation, architecture diagram, quickstart, agents table, and gates |

---

## 2. Project 1 — CodeMate Agent Core

| File | Lines | Purpose |
| :--- | :--- | :--- |
| `agent/__init__.py` | 36 | Re-exports agent controller and client primitives |
| `agent/agent.py` | 632 | ReAct (Reason + Act + Observe) agent loop controller, repeated-failure guards, history compression |
| `agent/llm_client.py` | 323 | Robust Groq API client with backoff retries for 429 rate limits and 5xx server errors |
| `agent/diagnostics.py` | 162 | Python traceback analyzer generating structured diagnostic reports (`SyntaxError`, `RuntimeError`, etc.) |
| `agent/prompts.py` | 66 | System prompt defining ReAct loop rules, tool invocation formats, and recovery protocols |
| `tools/__init__.py` | 20 | Package exports for tool registry and safe file/execution tools |
| `tools/file_tools.py` | 477 | Sandboxed filesystem operations with directory jailing (`resolve_safe_path`) and approval gates |
| `tools/execution_tool.py` | 1427 | Subprocess code execution engine, AST security scanning for all pytest targets, timeout handling |
| `tools/tool_registry.py` | 337 | Central tool repository, Groq schema generation (`Optional[int]` mapping), type inspection |
| `tools/code_executor.py` | 20 | Backward-compatible execution adapter |
| `ui/__init__.py` | 30 | Streamlit UI styling and helper exports |
| `ui/sidebar.py` | 123 | Sidebar controls for model selection, approval toggles, and iteration limits |
| `ui/styles.py` | 142 | CSS styling rules and theme injection for Streamlit |
| `ui/views.py` | 228 | Main conversational message views, plan progress bars, and execution output renderers |

---

## 3. Project 2 — DevFactory Multi-Agent SDLC Assembly Line

### 3.1 Agents (`devfactory/agents/`)

| File | Lines | Purpose |
| :--- | :--- | :--- |
| `devfactory/agents/__init__.py` | 7 | Package marker for factory agents |
| `devfactory/agents/base.py` | 415 | `AgentSpec` dataclass, `BaseAgent` abstraction, tool filtering, and filesystem boundary checks |
| `devfactory/agents/requirements.py` | 20 | Requirements Analyst agent container (reads idea, writes `requirements.json`/`.md`) |
| `devfactory/agents/design.py` | 20 | Software Architect agent container (reads requirements, writes `manifest.json`/`design.md`) |
| `devfactory/agents/coding.py` | 393 | Developer agent implementing files in dependency order with `py_compile` and import verification |
| `devfactory/agents/testing.py` | 368 | Tester agent generating traceability-linked pytest tests in `tests/` with coverage analysis |
| `devfactory/agents/debugging.py` | 261 | Debugger agent fixing test failures in `src/` (cannot edit tests; writes `disputes.json`) |
| `devfactory/agents/review.py` | 322 | Code Reviewer agent checking security, maintainability, and docstrings (Gate G5) |
| `devfactory/agents/documenter.py` | 291 | Documenter agent generating `README.md` and `docs/ARCHITECTURE.md` (Gate G6) |

### 3.2 Prompts (`devfactory/prompts/`)

| File | Lines | Purpose |
| :--- | :--- | :--- |
| `devfactory/prompts/requirements.md` | 115 | Analyst system prompt enforcing unique `R-xxx` IDs and Given/When/Then acceptance criteria |
| `devfactory/prompts/design.md` | 99 | Architect prompt specifying relative file paths, module boundaries, and requirement mappings |
| `devfactory/prompts/developer.md` | 28 | Developer prompt enforcing clean implementation without placeholders |
| `devfactory/prompts/tester.md` | 41 | Tester prompt enforcing requirement ID linking (`test_r001_...`) and edge-case testing |
| `devfactory/prompts/debugger.md` | 37 | Debugger prompt restricting edits to `src/` and forbidding test alterations |
| `devfactory/prompts/reviewer.md` | 54 | Reviewer prompt defining severity tiers (`critical`, `major`, `minor`) and security rules |
| `devfactory/prompts/documenter.md` | 31 | Documenter prompt establishing standard documentation sections |

### 3.3 Artifacts & Store (`devfactory/artifacts/`)

| File | Lines | Purpose |
| :--- | :--- | :--- |
| `devfactory/artifacts/__init__.py` | 23 | Package exports for models, validators, and store |
| `devfactory/artifacts/models.py` | 277 | Dataclasses: `Requirement`, `RequirementsDoc`, `DesignManifest`, `TestReport`, `ReviewReport`, `AgentOutcome` |
| `devfactory/artifacts/store.py` | 130 | `ArtifactStore` managing persistent JSON/Markdown I/O under `runs/<run_id>/` and `runs/<run_id>/project/` |
| `devfactory/artifacts/validators.py` | 223 | Schema and integrity validators for requirements, manifests, test reports, and review reports |

### 3.4 Orchestrator (`devfactory/orchestrator/`)

| File | Lines | Purpose |
| :--- | :--- | :--- |
| `devfactory/orchestrator/__init__.py` | 41 | Orchestrator package exports |
| `devfactory/orchestrator/pipeline.py` | 513 | `FactoryPipeline` 7-stage state machine, human approval pause, resume logic, budget guards |
| `devfactory/orchestrator/gates.py` | 417 | Quality gates G1 through G6 (`evaluate_gate_g1` to `evaluate_gate_g6`) |
| `devfactory/orchestrator/state.py` | 212 | `PipelineState` management, persistence to `state.json`, token/duration tracking |
| `devfactory/orchestrator/traceability.py` | 174 | Traceability matrix builder mapping Requirement → Module → Source → Test → Result |

### 3.5 Observability (`devfactory/observability/`)

| File | Lines | Purpose |
| :--- | :--- | :--- |
| `devfactory/observability/__init__.py` | 27 | Observability exports |
| `devfactory/observability/events.py` | 126 | Structured event logging writing to `runs/<run_id>/events.jsonl` |
| `devfactory/observability/metrics.py` | 317 | Token, duration, iteration, and gate metrics collection across stages and agents |
| `devfactory/observability/redaction.py` | 92 | Regex-based secret masking replacing API keys (`gsk_...xxxx`) in logs and reports |
| `devfactory/observability/report.py` | 274 | Generates `runs/<run_id>/RUN_REPORT.md` with metrics, traceability, and Mermaid diagrams |

### 3.6 Web UI (`devfactory/ui/`)

| File | Lines | Purpose |
| :--- | :--- | :--- |
| `devfactory/ui/__init__.py` | 3 | Package marker for factory UI |
| `devfactory/ui/app.py` | 608 | Streamlit dashboard: 7 stage cards, LIVE RUN banner, approval buttons, 7 artifact tabs, zip export |

---

## 4. Benchmarks & Evaluation

| File | Lines | Purpose |
| :--- | :--- | :--- |
| `benchmarks/ideas.json` | 26 | 4 benchmark software projects of increasing complexity (`low` to `very_high`) |
| `benchmarks/evaluate.py` | 504 | Autonomous benchmark runner comparing System A (`CodeMateAgent`) vs System B (`FactoryPipeline`) |
| `benchmarks/eval_results.json` | 70 | Persistent checkpoint of live benchmark runs and failure diagnostics |
| `docs/EVALUATION.md` | 59 | Comparative analysis report, performance trade-offs, and honest failure root-cause analysis |

---

## 5. Documentation & Architecture Decision Records (`docs/`)

| File | Lines | Purpose |
| :--- | :--- | :--- |
| `docs/ARCHITECTURE.md` | 134 | Technical deep dive: ReAct loop, model trust boundaries, gate mechanics, and isolation |
| `docs/SAFETY.md` | 91 | Threat model, runtime controls (jail, AST scan, allowlist), and explicit known limitations |
| `docs/adr/ADR-001-no-frameworks.md` | 25 | Decision record: Zero external agent frameworks (LangChain, AutoGen, CrewAI) |
| `docs/adr/ADR-002-typed-artifacts.md` | 25 | Decision record: Typed artifacts using standard Python dataclasses |
| `docs/adr/ADR-003-least-privilege-agents.md` | 26 | Decision record: Strict per-agent filesystem write boundaries and dispute protocols |
| `docs/adr/ADR-004-quality-gates.md` | 33 | Decision record: Explicit quality gates G1–G6 halting cascades on failure |
| `docs/adr/ADR-005-human-approval.md` | 30 | Decision record: Human approval gates after requirements and design stages |
| `docs/adr/ADR-006-vendored-core.md` | 27 | Decision record: Shared core abstractions between Project 1 and Project 2 |

---

## 6. Test Suite (`tests/`)

| File | Lines | Purpose |
| :--- | :--- | :--- |
| `tests/__init__.py` | 3 | Package marker for unit tests |
| `tests/test_agent_controller.py` | 351 | Tests for ReAct loop iterations, plan updating, and error handling |
| `tests/test_agent_structure.py` | 84 | Tests for CodeMate architecture and directory layout |
| `tests/test_config.py` | 180 | Tests for config parsing, bounds validation, and boolean casting |
| `tests/test_devfactory_core.py` | 373 | Tests for `ArtifactStore`, dataclass models, and schema validators |
| `tests/test_diagnostics.py` | 108 | Tests for traceback parsing and error classification |
| `tests/test_env_key_loading.py` | 78 | Tests for `.env` loading and BOM sanitization |
| `tests/test_executor.py` | 140 | Tests for subprocess execution and timeout termination |
| `tests/test_file_tools.py` | 230 | Tests for directory jail, traversal prevention, and overwrite approval gates |
| `tests/test_llm_client.py` | 258 | Tests for Groq client error recovery, backoff retries, and schema generation |
| `tests/test_llm_query.py` | 113 | Tests for chat request handling |
| `tests/test_shell_security.py` | 228 | Tests for shell allowlist validation and forbidden command blocking |
| `tests/test_stage1_tools.py` | 277 | Tests for core file operations and tool dispatch |
| `tests/test_stage2_robustness.py` | 158 | Tests for history compression and tool output truncation |
| `tests/test_stage3_safety_cli.py` | 90 | Tests for repository hygiene and `.gitkeep` retention |
| `tests/test_step3_analyst_architect.py` | 337 | Tests for Analyst/Architect outputs, validation, and Gates G1 & G2 |
| `tests/test_step4_developer.py` | 284 | Tests for Developer agent file-by-file coding, py_compile, and Gate G3 |
| `tests/test_step5_tester_debugger.py` | 242 | Tests for Tester/Debugger loop, test dispute flow, and Gate G4 |
| `tests/test_step6_review_documenter.py` | 217 | Tests for Reviewer security scan (Gate G5) and Documenter (Gate G6) |
| `tests/test_step7_orchestrator.py` | 268 | Tests for pipeline state machine, stage transitions, approval gates, and resume |
| `tests/test_step8_observability.py` | 347 | Tests for metrics aggregation, secret redaction, and `RUN_REPORT.md` |
| `tests/test_step9_ui.py` | 191 | AppTest-based unit tests for Streamlit factory dashboard |
| `tests/test_step10_evaluation.py` | 203 | Tests for benchmark harness, checkpoint persistence, and markdown generation |
| `tests/test_tool_registry.py` | 174 | Tests for parameter inspection and `Optional[int]` schema mapping |
| `tests/test_ui.py` | 132 | Tests for Project 1 Streamlit components |

---

## 7. CI & Workflows

| File | Lines | Purpose |
| :--- | :--- | :--- |
| `.github/workflows/ci.yml` | 63 | GitHub Actions workflow matrix (Python 3.10, 3.11, 3.12) running lint and mocked tests |
