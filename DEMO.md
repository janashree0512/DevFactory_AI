# DevFactory AI — Capstone Live Demonstration Script (DEMO.md)

> **Estimated Duration**: 6 to 8 minutes  
> **Target Audience**: Examiners, Technical Evaluators, Capstone Committee  
> **Demonstration Objective**: Demonstrate the autonomous multi-agent SDLC assembly line from initial idea input, through human approval gates, autonomous development, automated tester-debugger repair loop, strict quality gates, full traceability matrix, automated report generation, and interactive Streamlit dashboard.

---

## Pre-Demo Checklist (T-minus 2 minutes)

1. Verify environment and dependencies:
   ```bash
   python -m ruff check .
   python -m pytest tests -q
   ```
2. Verify `.env` contains a valid `GROQ_API_KEY=gsk_...` (or test with cached completed runs).

---

## Timeline & Narration Script

### [00:00 – 01:00] Introduction & Architectural Vision
**Speaker:**
> *"Welcome. Today I am presenting DevFactory AI. In Project 1, we built CodeMate AI—a single-agent ReAct coding assistant. While effective for small utility scripts, single-agent loops suffer from context saturation and self-affirmation bias when handling multi-file software projects.*
>
> *DevFactory AI solves this by introducing a multi-agent assembly line where specialized, least-privilege agents own distinct phases of the SDLC. Each agent has restricted filesystem boundaries and quality gates (G1 through G6) enforcing production standards before code moves down the pipeline."*

---

### [01:00 – 02:30] Stage 1 & 2: Requirements, Architect & Human Approval Gates

**Action**: Launch the factory with human approval gates enabled:
```bash
python factory.py run "Build a library management REST API for books, patrons, and loans" --approve-stages
```

**Expected Console Output:**
```text
======================================================================
 DevFactory AI - Multi-Agent Software Factory Execution
======================================================================
 Run ID:      run_library_api
 Model:       openai/gpt-oss-120b
 Approvals:   ENABLED (Human-in-the-loop)
 Idea:        Build a library management REST API for books, patrons, and loans
======================================================================

[STAGE 1/7] Requirements Analyst...
  -> Analyzing idea and extracting functional requirements...
  -> Artifact generated: runs/run_library_api/requirements.json
  -> Artifact generated: runs/run_library_api/requirements.md
  [Gate G1] PASSED: All 5 requirements have unique IDs and acceptance criteria.

======================================================================
 [HUMAN APPROVAL GATE: REQUIREMENTS]
 Artifact: runs/run_library_api/requirements.md
 Requirements:
   [R-001] Book Inventory Management (Priority: HIGH)
   [R-002] Patron Registration & Profile (Priority: HIGH)
   [R-003] Book Checkout & Loan Creation (Priority: CRITICAL)
   [R-004] Book Return & Availability Update (Priority: CRITICAL)
   [R-005] Overdue Loan Detection & Tracking (Priority: MEDIUM)
======================================================================
Approve requirements and proceed? (approve / edit <section> / reject):
```

**Speaker Action**: Type `approve` and press Enter.

**Expected Console Output:**
```text
[✓] Requirements stage approved by user.

[STAGE 2/7] Software Architect...
  -> Drafting system architecture and module dependency graph...
  -> Artifact generated: runs/run_library_api/design.md
  -> Artifact generated: runs/run_library_api/manifest.json
  [Gate G2] PASSED: Manifest valid. All files inside src/ or tests/. All requirements mapped.

======================================================================
 [HUMAN APPROVAL GATE: DESIGN]
 Artifact: runs/run_library_api/design.md
 File Plan:
   - src/models.py
   - src/database.py
   - src/routes.py
======================================================================
Approve architecture design and proceed to code generation? (approve / edit / reject):
```

**Speaker Action**: Type `approve` and press Enter.

---

### [02:30 – 04:00] Stage 3 & 4: File-by-File Development & Quality Gate G3

**Speaker:**
> *"Notice that instead of dumping the whole repo into a single massive LLM prompt, our Developer Agent receives only the sliced dependencies for each individual file. Furthermore, the Developer is jailed to write only inside `src/`."*

**Expected Console Output:**
```text
[STAGE 3/7] Developer Agent (File-by-File Dependency Order)...
  -> Implementing [1/3]: src/models.py
     py_compile: OK | Quick import: OK
  -> Implementing [2/3]: src/database.py
     py_compile: OK | Quick import: OK
  -> Implementing [3/3]: src/routes.py
     py_compile: OK | Quick import: OK
  [Gate G3] Evaluating compilation and ruff linting...
  [Gate G3] PASSED: All 3 source files compile cleanly and pass ruff.
```

---

### [04:00 – 05:30] Stage 5: Tester, Failing Test & Debugger Feedback Loop

**Speaker:**
> *"Now the Tester agent takes over. Under our least-privilege security model, the Tester can write ONLY to `tests/`. It cannot modify `src/`. Conversely, the Debugger can patch ONLY `src/` and cannot alter test assertions.*
>
> *Let us observe how the Debugger diagnoses and repairs an initial status code assertion failure autonomously."*

**Expected Console Output:**
```text
[STAGE 4/7] Tester Agent (Traceability & Coverage)...
  -> Authoring pytest test suite mapped to requirements...
  -> Generated 13 test cases in tests/test_api.py
  -> Running pytest with pytest-cov...
  [Test Run 1] 12 passed, 1 failed (test_r004_return_unavailable_book: expected 400 Bad Request, got 500)
  Coverage: 64.5% (Threshold: >= 70.0%)
  [Gate G4] FAILED: 1 failing test and coverage below 70%. Entering Debugger loop (Cycle 1/3)...

[STAGE 5/7] Debugger Agent (Autonomous Repair Loop)...
  -> Diagnosing failure with diagnostics.py:
     Error: Unhandled KeyError in routes.py line 42 when book is already returned.
  -> Debugger applying patch to src/routes.py with edit_file...
  -> Re-running pytest suite...
  [Test Run 2] 13 passed, 0 failed.
  Line Coverage: 71.0% (Meets >= 70.0% requirement)
  [Gate G4] PASSED: 13/13 tests passing, 71.0% coverage achieved.
```

---

### [05:30 – 06:30] Stage 6 & 7: Code Review, Documentation, Traceability & Report

**Speaker:**
> *"With all tests green, Stage 6 runs our Code Reviewer for static security risks, hardcoded secrets, and missing docstrings. Stage 7 writes comprehensive user and developer documentation.*
>
> *Now, let's examine the generated run report and full requirement traceability matrix."*

**Action**: Display run report from CLI:
```bash
python factory.py report run_library_api
```

**Expected Console Output:**
```text
======================================================================
 DevFactory AI — Run Report Summary
======================================================================
 Run ID:          run_library_api
 Total Duration:  59.0s
 Total Tokens:    99,735
 Status:          COMPLETED (All 6 Quality Gates Passed)

 STAGES SUMMARY:
   1. Requirements:   PASSED (G1 OK, 5 requirements)
   2. Design:         PASSED (G2 OK, 3 modules)
   3. Development:    PASSED (G3 OK, py_compile + ruff clean)
   4. Testing:        PASSED (G4 OK, 13/13 tests passed, 71.0% cov)
   5. Debugging:      PASSED (1 cycle, 0 unresolved failures)
   6. Review:         PASSED (G5 OK, 0 critical findings)
   7. Documentation:  PASSED (G6 OK, README.md + ARCHITECTURE.md)

 TRACEABILITY MATRIX:
   R-001 -> src/models.py, src/database.py -> test_r001_create_book -> PASSED
   R-002 -> src/models.py, src/database.py -> test_r002_patron_registration -> PASSED
   R-003 -> src/routes.py                 -> test_r003_checkout_book -> PASSED
   R-004 -> src/routes.py                 -> test_r004_return_book -> PASSED
   R-005 -> src/routes.py                 -> test_r005_overdue_tracking -> PASSED

 Full report available at: runs/run_library_api/RUN_REPORT.md
```

---

### [06:30 – 08:00] Interactive Streamlit Dashboard Walkthrough

**Action**: Launch the DevFactory dashboard:
```bash
streamlit run devfactory/ui/app.py
```

**Speaker Points while displaying the browser:**
1. **Pipeline View**: Point out the 7 stage cards, real-time stage badges (`PASSED`, `RUNNING`), token counters, and duration meters.
2. **Live Run Banner**: Highlight the visible banner: `LIVE RUN — Model: openai/gpt-oss-120b` (proving zero fake/mocked UI state).
3. **Approval Buttons**: Demonstrate how the interactive approval buttons permit human-in-the-loop validation directly from the web interface.
4. **Artifact Tabs**: Click through the tabs:
   - **Requirements**: R-001 through R-005 with Given/When/Then acceptance criteria.
   - **Design**: Architecture manifest and module relationships.
   - **Code**: File tree explorer and source code viewer.
   - **Tests & Coverage**: Interactive 71.0% coverage report and passing test list.
   - **Review**: Severity breakdown (0 criticals).
   - **Docs**: Formatted `README.md` and `docs/ARCHITECTURE.md`.
   - **Traceability**: Complete bidirectional mapping table.
5. **Project Zip Download**: Click the **Download project (.zip)** button in the sidebar to show one-click export of the fully verified project codebase.

**Closing Statement:**
> *"DevFactory AI bridges the gap between conversational code generation and disciplined software engineering. Through strict least-privilege boundaries, automated quality gates, closed-loop debugging, and full requirement traceability, it produces tested, verified, and production-ready software autonomously."*
