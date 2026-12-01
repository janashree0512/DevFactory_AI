# DevFactory AI — Capstone Live Demonstration Script (`DEMO.md`)

> **Estimated Duration**: 6 to 8 minutes  
> **Target Audience**: Examiners, Technical Evaluators, Capstone Committee  
> **Demonstration Objective**: Demonstrate the autonomous multi-agent SDLC assembly line from initial idea input, through human approval gates, autonomous development, strict quality gates (G1–G6), full requirement traceability, automated report generation (`RUN_REPORT.md`), and the interactive Streamlit dashboard.

---

## Pre-Demo Checklist (T-minus 2 minutes)

1. Verify environment and dependencies:
   ```bash
   python -m ruff check .
   python -m pytest tests -q
   ```
2. Verify `.env` contains a valid `GROQ_API_KEY=gsk_...` (or inspect saved runs in `runs/`).

---

## Timeline & Narration Script

### [00:00 – 01:00] Introduction & Architectural Vision
**Speaker:**
> *"Welcome. Today I am presenting DevFactory AI. In Project 1, we built CodeMate AI—a single-agent ReAct coding assistant. While effective for small utility scripts, single-agent loops suffer from context saturation and self-affirmation bias when handling multi-file software projects.*
>
> *DevFactory AI solves this by introducing a multi-agent assembly line where specialized, least-privilege agents own distinct phases of the SDLC. Each agent has restricted filesystem boundaries and quality gates (G1 through G6) enforcing production standards before code moves down the pipeline."*

---

### [01:00 – 02:30] Stage 1 & 2: Requirements, Architect & Human Approval Gates

**Action**: Launch the factory (with optional `--approve-stages` for human review after Requirements and Design):
```bash
python factory.py run "Build a library management REST API for books, patrons, and loans" --approve-stages
```

**Observed Live Stage 1 & 2 Progression** (backed by `runs/run_build_a_library_manageme_1796060079/`):
```text
======================================================================
 DevFactory AI - Multi-Agent Software Factory Execution
======================================================================
 Run ID:      run_build_a_library_manageme_1796060079
 Product Idea: Build a library management REST API for books, patrons, and loans
 Model:        openai/gpt-oss-120b
 Token Budget: 500,000
----------------------------------------------------------------------

  ⏳ [1/7] Requirements (RequirementsAgent) ... RUNNING
  ✓ [1/7] Requirements (RequirementsAgent) ... PASSED (G1, 12,546 tokens, 46.78s) — Gate G1 passed: Requirements specification is valid.
```

Artifacts produced in `runs/run_build_a_library_manageme_1796060079/artifacts/`:
- `requirements.md` and `requirements.json` (`R-001` Add Book, `R-002` Register Patron, `R-003` Checkout Book, `R-004` Return Book, `R-005` Search Books, `R-006` Performance, `R-007` Security).
- When `--approve-stages` is enabled, the CLI prompts the user (`approve` / `edit <note>` / `reject`) before entering Stage 2.

```text
  ⏳ [2/7] Architecture & Design (DesignAgent) ... RUNNING
  ✓ [2/7] Architecture & Design (DesignAgent) ... PASSED (G2, 13,545 tokens, 139.08s) — Gate G2 passed: Design manifest is valid.
```

`manifest.json` defines 7 modules (`models`, `database`, `auth`, `books`, `patrons`, `loans`, `main`), 12 files (`src/` and `tests/`), 10 REST endpoints, and 3 Pydantic models (`Book`, `Patron`, `Loan`).

---

### [02:30 – 04:00] Stage 3: File-by-File Development & Quality Gate G3

**Speaker:**
> *"Notice that instead of dumping the whole repo into a single massive LLM prompt, our Developer Agent implements files in dependency order with sliced context. Furthermore, the Developer is jailed to write only inside `src/`."*

During the live run `runs/run_build_a_library_manageme_1796060079`, the Developer stage generated `src/models.py` and `src/database.py` (consuming `26,867` tokens over `239.85s` and `10` iterations) before hitting Groq's on-demand `8,000` tokens-per-minute (TPM) limit (`Limit 8000, Requested 8130`), demonstrating honest rate-limit failure handling and checkpoint persistence in `state.json` (`52,958` total tokens, `425.72s`).

In the saved **offline / deterministic demo run** `runs/run_library_api/` (`agent_invoked: no`, `0` tokens — no live LLM calls), all 8 modules in `project/src/` compiled cleanly and passed Ruff (`Gate G3 passed: All 8 file(s) compiled successfully and ruff check passed.`).

---

### [04:00 – 06:00] Offline Demo Run Report, Traceability & Benchmark Results

**Action**: Inspect the saved offline demo run report (`runs/run_library_api` — deterministic, no LLM calls, `0` tokens):
```bash
python factory.py report run_library_api
```

**Actual Saved Output (`runs/run_library_api/RUN_REPORT.md` — Offline Demo Run):**
```text
# DevFactory AI - Run Report: `run_library_api`

**Product Idea**: Build a library management REST API
**Run Status**: `COMPLETED` | **Total Duration**: 0.30s | **Total Tokens**: 0 | **Iterations**: 0

| Stage | Agent | Status | Invoked | Duration | Gate Result | Attempts |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `requirements` | RequirementsAgent | deterministic | no | 0.10s | G1 (Passed) | 3 |
| `design` | DesignAgent | deterministic | no | 0.10s | G2 (Passed) | 1 |
| `development` | DeveloperAgent | deterministic | no | 0.10s | G3 (Passed) | 3 |
| `testing` | TesterAgent | deterministic | no | 0.00s | G4 (Passed) | 4 |
| `debugging` | DebuggerAgent | skipped (0 defects) | no | 0.00s | G4 (Passed) | 0 |
| `review` | ReviewerAgent | deterministic | no | 0.00s | G5 (Passed) | 0 |
| `documentation` | DocumenterAgent | deterministic | no | 0.00s | G6 (Passed) | 0 |

Test Execution & Coverage Summary:
- Total Tests: 13 | Passed: 13 | Failed: 0 | Code Coverage: 71.0% | Summary: 13 passed in 3.45s
- Review Findings: 0 critical, 0 major, 0 minor
- Traceability Matrix (R-001..R-010): 6 PASSED (R-001..R-004, R-006..R-007), 4 UNTESTED (R-005, R-008..R-010 keyword mismatch)
```

> **Note on Honest Reporting**: `run_library_api` is an offline/deterministic demo run (`agent_invoked: no`, `0` tokens, no LLM calls), so `RUN_REPORT.md`, `state.json`, and the Streamlit dashboard explicitly label it as an offline demo rather than fabricating token counts, and flag the 4 keyword-mismatched requirements (`R-005`, `R-008`, `R-009`, `R-010`) as `UNTESTED`. Meanwhile, `benchmarks/eval_results.json` records a completed System B (`DevFactory`) benchmark on `Library Management REST API` at `99,735` tokens in `59.0s` (`13/13` tests, `71.0%` coverage, `100.0%` requirements covered, `11` debug cycles).

---

### [06:00 – 08:00] Interactive Streamlit Dashboard Walkthrough

**Action**: Launch the DevFactory dashboard:
```bash
streamlit run devfactory/ui/app.py
```

**Speaker Points while displaying the browser:**
1. **Run History Selector**: By default, the dashboard selects the newest run with real LLM token usage (`> 0`). You can also pick any saved run from `runs/`, including `run_build_a_library_manageme_1796060079` or the offline demo `run_library_api` (which displays an `Offline demo run (no LLM calls)` badge).
2. **Pipeline View**: Inspect the 7 stage cards, honest status badges (`COMPLETED`, `FAILED`, `DETERMINISTIC`, `REUSED`, `SKIPPED`), token counters, and duration meters.
3. **Live Run Banner**: Highlight the header banner showing the active model (`openai/gpt-oss-120b`) and live execution mode.
4. **Approval Controls**: When a run is paused at a human approval gate (`status: stopped_approval`), the dashboard renders **Approve Gate** and **Reject Gate** action buttons alongside the artifact preview.
5. **Artifact Tabs**: Click through the 7 tabs (`Requirements`, `Design`, `Code`, `Tests & Coverage`, `Review`, `Docs`, `Traceability`) plus the metrics charts and `events.jsonl` log viewer.
6. **Project Zip Download**: Click **Download project (.zip)** in the sidebar to export the generated project directory.

**Closing Statement:**
> *"DevFactory AI bridges the gap between conversational code generation and disciplined software engineering through strict least-privilege boundaries, automated quality gates, closed-loop debugging, and honest requirement traceability."*
