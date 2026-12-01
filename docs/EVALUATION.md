# DevFactory AI vs CodeMate AI — Benchmark Evaluation Report

> **Capstone Project 2 — Experimental Evaluation & Comparative Study**  
> **Model**: `openai/gpt-oss-120b` (Groq API) | **Benchmark Data Date**: 2026-11-29 (`benchmarks/eval_results.json`) | **Live Factory Run Date**: 2026-11-30 (`runs/run_build_a_library_manageme_1796060079`)  
> **Rules**: Fully autonomous, zero hardcoded/faked metrics, honest failure reporting.

## 1. Executive Summary

This evaluation compares **System A** (the baseline single-agent ReAct loop from Project 1, `CodeMateAgent`) against **System B** (the multi-agent SDLC assembly line, `DevFactory AI`). Saved evaluation results in `benchmarks/eval_results.json` cover two benchmark ideas across four runs, supplemented by saved pipeline runs in `runs/`.

## 2. Benchmark Results Table (`benchmarks/eval_results.json`)

| Idea | Complexity | System | Status | Reqs Covered (%) | Tests (Passed/Total) | Coverage (%) | Debug Cycles | Tokens | Time (s) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Expense Tracker CLI** | `low` | A (CodeMate) | ❌ Failed | 0.0% | 0/0 | 0.0% | 0 | 0 | 21.6s |
| **Library Management REST API** | `high` | B (DevFactory) | ✅ Passed | 100.0% | 13/13 | 71.0% | 11 | 99,735 | 59.0s |
| **Library Management REST API** | `high` | A (CodeMate) | ❌ Failed | 0.0% | 0/0 | 0.0% | 0 | 0 | 14.5s |
| **Expense Tracker CLI** | `low` | B (DevFactory) | ❌ Failed | 0.0% | 0/0 | 0.0% | 2 | 0 | 16.0s |

## 3. Additional Saved Run Evidence (`runs/`)

### 3.1 Live Pipeline Run (`runs/run_build_a_library_manageme_1796060079`)
Executed via `python factory.py run "Build a library management REST API for books, patrons, and loans"` on `openai/gpt-oss-120b`:
- **Status**: `failed` (stopped in `development`)
- **Totals**: `52,958` tokens (`36,607` prompt + `16,351` completion), `425.72s`, `17` iterations, `7` tool calls
- **Stage Breakdown**:
  - `requirements` (`RequirementsAgent`): `completed`, Gate `G1` passed, `12,546` tokens (`8,067` prompt + `4,479` completion), `46.78s`, `3` iterations
  - `design` (`DesignAgent`): `completed`, Gate `G2` passed, `13,545` tokens (`9,652` prompt + `3,893` completion), `139.08s`, `4` iterations
  - `development` (`DeveloperAgent`): `failed`, `26,867` tokens (`18,888` prompt + `7,979` completion), `239.85s`, `10` iterations — hit Groq HTTP 413 `rate_limit_exceeded` (`Limit 8000` TPM, `Requested 8130`), and a subsequent `--resume` failed on `Missing GROQ_API_KEY` because `.env` contained the placeholder value

### 3.2 Saved Completed Reference Run (`runs/run_library_api`)
- **Status**: `completed` (created prior to per-stage LLM token recording; `state.json` and `RUN_REPORT.md` honestly report `0` tokens, `0.30s`, `agent_invoked: no`)
- **Outputs**: `15` requirements (`R-001`..`R-015`), `8` source modules, `13/13` tests passing in `3.45s` (`71.0%` coverage under the prior `70.0%` Gate G4 threshold), `0` review findings (`review.json`), and `6` `PASSED` / `4` `UNTESTED` rows in the strict `RUN_REPORT.md` traceability matrix (`R-005`, `R-008`, `R-009`, `R-010` flagged for keyword/test-name mismatch).

## 4. Comparative Observations

### 4.1 Architectural Decomposition vs Monolithic Prompting
- **System A (`CodeMateAgent`)**: Uses a single ReAct loop where one prompt must handle planning, implementation, tests, and repair. On `Expense Tracker CLI`, it hit a Groq 400 tool-call JSON parse error while writing `test_expense_tracker.py` in a large single tool call.
- **System B (`DevFactory AI`)**: Splits work across 7 stages (`RequirementsAgent` → `DesignAgent` → `DeveloperAgent` → `TesterAgent` → `DebuggerAgent` → `ReviewerAgent` → `DocumenterAgent`) with least-privilege filesystem boundaries and quality gates G1–G6.

### 4.2 Test Quality, Coverage, and Requirement Traceability
- Under the current Gate **G4** implementation (`devfactory/orchestrator/gates.py`), tests must pass with `>= 80.0%` default line coverage (configurable; `benchmarks/eval_results.json` and `runs/run_library_api` passed at `71.0%` under the earlier `70.0%` threshold), zero vacuous tests, all manifest test files present, and at least one non-vacuous test mentioning each requirement ID.
- Requirement traceability in `devfactory/orchestrator/traceability.py` matches tests solely by explicit `R-XXX` IDs and warns on keyword mismatches.

### 4.3 Observed Token Costs and Durations
- In `benchmarks/eval_results.json`, the only completed run (`System B` on `Library Management REST API`) used `99,735` tokens in `59.0s` (`13/13` tests, `71.0%` coverage); both `System A` runs and the second `System B` run recorded `0` tokens because they failed before completion (`21.6s`, `14.5s`, and `16.0s`).
- In `runs/run_build_a_library_manageme_1796060079`, the live pipeline recorded `52,958` tokens over `425.72s` across Requirements, Design, and partial Development before hitting Groq's `8,000` TPM rate limit.

## 5. Honest Failure & Edge-Case Analysis

The following failures were observed and recorded verbatim in `benchmarks/eval_results.json`:

### ❌ A (CodeMate) on Expense Tracker CLI (`idea_expense_tracker`)
- **Complexity**: `low`
- **Recorded Status**: `failed` (`21.62s`, `0` tokens)
- **Root Cause**: `Groq API error occurred: Error code: 400 - {'error': {'message': 'Failed to parse tool call arguments as JSON', 'type': 'invalid_request_error', 'code': 'tool_use_failed', ...}}` on `test_expense_tracker.py`.
- **Diagnosis**: Single-call output failed Groq's tool argument JSON parser while emitting the entire test suite in one tool call.

### ❌ A (CodeMate) on Library Management REST API (`idea_library_api`)
- **Complexity**: `high`
- **Recorded Status**: `failed` (`14.53s`, `0` tokens)
- **Root Cause**: `Groq API rate limit reached after 3 retries. Please wait before retrying.`
- **Diagnosis**: Groq API rate limit exceeded on `openai/gpt-oss-120b`; the run terminated cleanly after retry backoff.

### ❌ B (DevFactory) on Expense Tracker CLI (`idea_expense_tracker`)
- **Complexity**: `low`
- **Recorded Status**: `failed` (`15.96s`, `0` tokens, `2` debug cycles recorded)
- **Root Cause**: `Stage 'requirements' failed: Groq API rate limit reached after 3 retries. Please wait before retrying.`
- **Diagnosis**: Groq API rate limit exceeded during Stage 1 (`requirements`) after earlier benchmark runs; stopped safely via retry handling.

## 6. Key Design Takeaways
1. **Role Separation**: Isolating `DeveloperAgent` (`src/` only), `TesterAgent` (`tests/` only), and `DebuggerAgent` (`src/` only) prevents a single agent from relaxing assertions to pass failing code.
2. **Gate Enforcement**: Quality gates (G1 through G6) validate schemas, syntax/lint/routes, non-vacuous requirement-mapped tests, security findings, and documentation before stage promotion.
3. **Honest Observability**: Token counts, durations, `agent_invoked`, `reused`, and `UNTESTED` traceability gaps are recorded directly from actual execution paths without synthetic placeholders.
