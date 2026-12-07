"""
tests/test_pipeline_reliability.py
==================================
Regression tests verifying end-to-end reliability of the DevFactory AI pipeline:
1. Empty/missing project ideas and missing manifest source files fail cleanly without passing stages.
2. Placeholder/stub code (pass / ... / NotImplementedError) is rejected by DeveloperAgent, and Gate G3
   executes startup verification on non-web/CLI entrypoints too.
3. Failing tests feed real tracebacks into DebuggerAgent and re-test; debug cycle limits halt cleanly.
4. PipelineState, RUN_REPORT.md, and dashboard strictly distinguish:
   - Artifacts generated
   - Application startup verified (G3)
   - Tests passed (G4)
   - Application fully validated (G1-G6)
"""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from agent.llm_client import DailyQuotaExceededError, LLMResponse
from config import DEFAULT_MODEL, Config
from devfactory.agents.base import AgentContext, AgentSpec, BaseAgent
from devfactory.agents.coding import DeveloperAgent
from devfactory.artifacts.models import AgentOutcome
from devfactory.artifacts.store import ArtifactStore
from devfactory.observability.events import EventLogger
from devfactory.observability.report import generate_run_report
from devfactory.orchestrator.gates import evaluate_gate_g3
from devfactory.orchestrator.pipeline import FactoryPipeline, PipelineConfig
from devfactory.orchestrator.state import STAGES, PipelineState, compute_validation_status
from tools.execution_tool import run_tests


def _make_cfg(workspace_dir: Path, project_root: Path | None = None) -> Config:
    return Config(
        groq_api_key="gsk_mock_reliability_key_123456",
        model_name=DEFAULT_MODEL,
        max_iterations=8,
        execution_timeout_seconds=15,
        require_user_approval=False,
        workspace_dir=workspace_dir,
        project_root=project_root or workspace_dir,
        max_tool_output_chars=8000,
        max_history_messages=20,
    )


def test_empty_idea_fails_cleanly_without_claiming_validation(tmp_path):
    """Empty project idea fails requirements upfront with NOT VALIDATED status."""
    base_dir = tmp_path / "runs"
    store = ArtifactStore(run_id="empty_idea_run", base_dir=base_dir)
    el = EventLogger(run_id="empty_idea_run", base_dir=base_dir)

    with patch("devfactory.orchestrator.pipeline.create_requirements_agent") as m_req:
        pipe = FactoryPipeline(
            config=PipelineConfig(idea="   ", run_id="empty_idea_run"),
            store=store,
            event_logger=el,
        )
        state = pipe.run()

    assert m_req.call_count == 0
    assert state.status == "failed"
    assert state.stages["requirements"].status == "failed"
    assert "empty" in (state.stages["requirements"].error or "").lower()
    vs = state.get_validation_status()
    assert vs["startup_verified"] is False
    assert vs["tests_passed"] is False
    assert vs["fully_validated"] is False


def test_placeholder_code_rejected_and_cli_startup_verified_by_g3(tmp_path):
    """DeveloperAgent rejects pass/NotImplementedError stubs; Gate G3 verifies CLI startup imports."""
    proj = tmp_path / "proj"
    (proj / "src").mkdir(parents=True)

    # 1. Stub function with 'pass' must be rejected
    (proj / "src" / "stub_pass.py").write_text(
        '"""Stub."""\n\n\ndef add_expense(amount: float) -> dict:\n    """Add."""\n    pass\n',
        encoding="utf-8",
    )
    ok_pass, err_pass = DeveloperAgent()._verify_file("src/stub_pass.py", proj)
    assert ok_pass is False
    assert "Placeholder" in (err_pass or "")

    # 2. Stub function raising NotImplementedError must be rejected
    (proj / "src" / "stub_nie.py").write_text(
        '"""Stub."""\n\n\ndef get_balance() -> float:\n    """Balance."""\n    raise NotImplementedError("todo")\n',
        encoding="utf-8",
    )
    ok_nie, err_nie = DeveloperAgent()._verify_file("src/stub_nie.py", proj)
    assert ok_nie is False
    assert "NotImplementedError" in (err_nie or "")

    # 3. Empty Exception class is permitted, real function is permitted
    (proj / "src" / "valid_mod.py").write_text(
        '"""Valid."""\n\n\nclass AppError(Exception):\n    """Error."""\n\n    pass\n\n\ndef ok() -> int:\n    """Ok."""\n    return 1\n',
        encoding="utf-8",
    )
    assert DeveloperAgent()._verify_file("src/valid_mod.py", proj) == (True, None)

    # 4. Gate G3 fails when CLI entrypoint src/main.py crashes on module startup import
    cli_proj = tmp_path / "cli_proj"
    (cli_proj / "src").mkdir(parents=True)
    (cli_proj / "src" / "main.py").write_text(
        '"""Broken CLI entrypoint."""\n\n'
        "from src.nonexistent_helper import run_cli\n\n\n"
        "def main() -> int:\n"
        '    """Main."""\n'
        "    return run_cli()\n",
        encoding="utf-8",
    )
    g3_bad = evaluate_gate_g3(cli_proj)
    assert g3_bad.passed is False
    assert "startup verification" in g3_bad.message.lower()

    # Valid CLI entrypoint passes G3 startup check
    (cli_proj / "src" / "main.py").write_text(
        '"""Valid CLI entrypoint."""\n\n\ndef main() -> int:\n    """Main."""\n    return 0\n',
        encoding="utf-8",
    )
    assert evaluate_gate_g3(cli_proj).passed is True


def test_missing_file_detected_and_failing_tests_trigger_debugger_and_cycle_limit(tmp_path):
    """Missing source file fails Development; failing tests trigger Debugger + re-test and obey cycle limits."""
    base_dir = tmp_path / "runs"
    project_root = Path(__file__).resolve().parent.parent

    # Part A: Missing manifest file marks Development failed and stops before Testing
    store_miss = ArtifactStore(run_id="run_missing_src", base_dir=base_dir)
    el_miss = EventLogger(run_id="run_missing_src", base_dir=base_dir)
    store_miss.save_json(
        "requirements.json",
        {
            "project_name": "TodoCLI",
            "summary": "Manage todos",
            "requirements": [
                {
                    "id": "R-001",
                    "title": "Add Todo",
                    "description": "Add",
                    "priority": "P0",
                    "acceptance_criteria": ["Given x When y Then z"],
                }
            ],
        },
    )
    store_miss.save_json(
        "manifest.json",
        {
            "modules": ["todos", "main"],
            "files": ["src/todos.py", "src/main.py"],
            "requirement_map": {"R-001": ["src/todos.py", "src/main.py"]},
        },
    )
    (store_miss.project_dir / "src").mkdir(parents=True, exist_ok=True)

    mock_dev_llm = MagicMock()
    mock_dev_llm.format_tool_schema.return_value = []
    # Refuses to write files -> DeveloperAgent reports verified=False -> stage fails
    mock_dev_llm.chat.return_value = LLMResponse(
        content="Done.", prompt_tokens=10, completion_tokens=5, total_tokens=15
    )

    dev_out = DeveloperAgent().run(
        AgentContext(
            run_id="run_missing_src",
            task="Implement",
            store=store_miss,
            config=_make_cfg(store_miss.project_dir, project_root),
            llm_client=mock_dev_llm,
        )
    )
    assert dev_out.success is False
    assert dev_out.per_file_metrics["src/todos.py"]["verified"] is False

    # Part B: Pipeline runs Debugger + Tester and respects max_debug_cycles on persistent failure
    store_dbg = ArtifactStore(run_id="run_dbg_loop", base_dir=base_dir)
    el_dbg = EventLogger(run_id="run_dbg_loop", base_dir=base_dir)
    store_dbg.save_json(
        "requirements.json",
        {
            "project_name": "ExpenseCLI",
            "summary": "Track expenses",
            "requirements": [
                {
                    "id": "R-001",
                    "title": "Add Expense",
                    "description": "Add",
                    "priority": "P0",
                    "acceptance_criteria": ["Given amt When added Then summed"],
                }
            ],
        },
    )
    store_dbg.save_json(
        "manifest.json",
        {
            "modules": ["expenses"],
            "files": ["src/expenses.py", "tests/test_expenses.py"],
            "requirement_map": {"R-001": ["src/expenses.py", "tests/test_expenses.py"]},
        },
    )
    (store_dbg.project_dir / "src").mkdir(parents=True, exist_ok=True)
    (store_dbg.project_dir / "tests").mkdir(parents=True, exist_ok=True)
    (store_dbg.project_dir / "src" / "expenses.py").write_text(
        '"""Expenses."""\n\n\ndef add_expense(total: int, amt: int) -> int:\n    """Add."""\n    return total - amt\n',
        encoding="utf-8",
    )
    (store_dbg.project_dir / "tests" / "test_expenses.py").write_text(
        'from src.expenses import add_expense\n\n\ndef test_r001_add_expense():\n    """[R-001] Add."""\n    assert add_expense(10, 5) == 15\n',
        encoding="utf-8",
    )

    fail_report = {
        "total": 1,
        "passed": 0,
        "failed": 1,
        "failures": [
            {
                "test": "tests/test_expenses.py::test_r001_add_expense",
                "error": "AssertionError",
                "traceback": "assert 5 == 15",
            }
        ],
        "coverage": 100.0,
        "summary": "1 failed",
    }
    pass_report = {
        "total": 1,
        "passed": 1,
        "failed": 0,
        "failures": [],
        "coverage": 100.0,
        "summary": "1 passed",
    }
    store_dbg.save_json("test_report.json", fail_report)

    with (
        patch("devfactory.orchestrator.pipeline.create_requirements_agent") as m_req,
        patch("devfactory.orchestrator.pipeline.create_design_agent") as m_des,
        patch("devfactory.orchestrator.pipeline.create_developer_agent") as m_dev,
        patch("devfactory.orchestrator.pipeline.create_tester_agent") as m_tst,
        patch("devfactory.orchestrator.pipeline.create_debugger_agent") as m_dbg,
        patch("devfactory.orchestrator.pipeline.create_reviewer_agent") as m_rev,
        patch("devfactory.orchestrator.pipeline.create_documenter_agent") as m_doc,
    ):
        m_req.return_value.run.return_value = AgentOutcome(success=True, tokens=20, duration=0.1)
        m_des.return_value.run.return_value = AgentOutcome(success=True, tokens=20, duration=0.1)
        m_dev.return_value.run.return_value = AgentOutcome(success=True, tokens=30, duration=0.1)
        # Testing fails initially, then debugging runs and re-test passes
        m_tst.return_value.run.side_effect = [
            AgentOutcome(
                success=False, tokens=30, duration=0.1, artifacts={"test_report": fail_report}
            ),
            AgentOutcome(
                success=False, tokens=30, duration=0.1, artifacts={"test_report": fail_report}
            ),
            AgentOutcome(
                success=True, tokens=30, duration=0.1, artifacts={"test_report": pass_report}
            ),
        ]

        def _fix_expenses(ctx):
            (store_dbg.project_dir / "src" / "expenses.py").write_text(
                '"""Expenses."""\n\n\ndef add_expense(total: int, amt: int) -> int:\n    """Add."""\n    return total + amt\n',
                encoding="utf-8",
            )
            store_dbg.save_json("test_report.json", pass_report)
            return AgentOutcome(
                success=True,
                tokens=40,
                duration=0.1,
                artifacts={"patched_files": ["src/expenses.py"]},
            )

        m_dbg.return_value.run.side_effect = _fix_expenses
        store_dbg.save_json("review.json", {"verdict": "pass", "findings": []})
        m_rev.return_value.run.return_value = AgentOutcome(
            success=True, tokens=20, duration=0.1, artifacts={"deterministic": False}
        )
        (store_dbg.project_dir / "README.md").write_text(
            "# ExpenseCLI\n## Setup\nx\n## Usage\nx\n## Tests\nx\n", encoding="utf-8"
        )
        (store_dbg.project_dir / "docs").mkdir(parents=True, exist_ok=True)
        (store_dbg.project_dir / "docs" / "ARCHITECTURE.md").write_text(
            "# Arch\n", encoding="utf-8"
        )
        m_doc.return_value.run.return_value = AgentOutcome(
            success=True, tokens=20, duration=0.1, artifacts={"deterministic": False}
        )

        pipe = FactoryPipeline(
            config=PipelineConfig(
                idea="Build an Expense Tracker CLI", run_id="run_dbg_loop", max_debug_cycles=2
            ),
            store=store_dbg,
            event_logger=el_dbg,
            app_config=_make_cfg(tmp_path, project_root),
        )
        st = pipe.run()

    assert st.status == "completed"
    assert m_dbg.return_value.run.call_count == 1
    assert st.get_validation_status()["fully_validated"] is True
    assert el_miss is not None


def test_validation_status_distinguishes_artifacts_startup_tests_and_full_validation(tmp_path):
    """State and RUN_REPORT distinguish artifacts created from startup, passing tests, and full validation."""
    base_dir = tmp_path / "runs"

    # 1. Artifacts created only (development failed -> not startup verified, not tested, not validated)
    st_art = PipelineState(run_id="r_art", idea="Build Chat API", status="failed")
    st_art.mark_stage_completed(
        "requirements", tokens=10, iterations=1, duration=0.1, gate_name="G1", gate_passed=True
    )
    st_art.mark_stage_completed(
        "design", tokens=10, iterations=1, duration=0.1, gate_name="G2", gate_passed=True
    )
    st_art.mark_stage_failed("development", error="ImportError", gate_name="G3")
    vs_art = st_art.get_validation_status()
    assert vs_art["artifacts_generated"] is True
    assert vs_art["startup_verified"] is False
    assert vs_art["tests_passed"] is False
    assert vs_art["fully_validated"] is False
    assert vs_art["verdict_label"] == "ARTIFACTS GENERATED (UNVALIDATED)"

    # 2. Startup verified (G3 passed), tests failed -> STARTUP VERIFIED only
    st_g3 = PipelineState(run_id="r_g3", idea="Build Chat API", status="failed")
    st_g3.mark_stage_completed(
        "requirements", tokens=10, iterations=1, duration=0.1, gate_name="G1", gate_passed=True
    )
    st_g3.mark_stage_completed(
        "design", tokens=10, iterations=1, duration=0.1, gate_name="G2", gate_passed=True
    )
    st_g3.mark_stage_completed(
        "development", tokens=10, iterations=1, duration=0.1, gate_name="G3", gate_passed=True
    )
    st_g3.mark_stage_completed(
        "testing", tokens=10, iterations=1, duration=0.1, gate_name="G4", gate_passed=False
    )
    st_g3.mark_stage_failed("debugging", error="G4 failed", gate_name="G4")
    vs_g3 = st_g3.get_validation_status()
    assert vs_g3["startup_verified"] is True
    assert vs_g3["tests_passed"] is False
    assert vs_g3["fully_validated"] is False
    assert vs_g3["verdict_label"] == "STARTUP VERIFIED"

    # 3. Tests passed (G4 passed), review failed -> TESTS PASSED, not FULLY VALIDATED
    st_g4 = PipelineState(run_id="r_g4", idea="Build Chat API", status="failed")
    st_g4.mark_stage_completed(
        "requirements", tokens=10, iterations=1, duration=0.1, gate_name="G1", gate_passed=True
    )
    st_g4.mark_stage_completed(
        "design", tokens=10, iterations=1, duration=0.1, gate_name="G2", gate_passed=True
    )
    st_g4.mark_stage_completed(
        "development", tokens=10, iterations=1, duration=0.1, gate_name="G3", gate_passed=True
    )
    st_g4.mark_stage_completed(
        "testing", tokens=10, iterations=1, duration=0.1, gate_name="G4", gate_passed=True
    )
    st_g4.mark_stage_skipped("debugging", reason="zero defects", gate_name="G4", gate_passed=True)
    st_g4.mark_stage_failed("review", error="Critical finding", gate_name="G5")
    vs_g4 = st_g4.get_validation_status()
    assert vs_g4["tests_passed"] is True
    assert vs_g4["fully_validated"] is False
    assert vs_g4["verdict_label"] == "TESTS PASSED"

    # 4. Full validation (G1-G6 passed + completed) persisted to state.json & RUN_REPORT.md
    store = ArtifactStore(run_id="r_full", base_dir=base_dir)
    st_full = PipelineState(run_id="r_full", idea="Build Chat API", status="completed")
    for s, g in (
        ("requirements", "G1"),
        ("design", "G2"),
        ("development", "G3"),
        ("testing", "G4"),
        ("review", "G5"),
        ("documentation", "G6"),
    ):
        st_full.mark_stage_completed(
            s,
            tokens=10,
            iterations=1,
            duration=0.1,
            gate_name=g,
            gate_passed=True,
            agent_invoked=True,
        )
    st_full.mark_stage_skipped("debugging", reason="zero defects", gate_name="G4", gate_passed=True)
    st_full.save(store)

    saved = json.loads((store.run_dir / "state.json").read_text(encoding="utf-8"))
    assert saved["validation_status"]["fully_validated"] is True
    assert saved["validation_status"]["verdict_label"] == "FULLY VALIDATED"

    rep = generate_run_report("r_full", store=store)
    assert "FULLY VALIDATED" in rep
    assert "Startup Verified (G3): Yes" in rep
    assert compute_validation_status({})["verdict_label"] == "NOT VALIDATED"


def test_empty_paused_or_failed_stage_without_artifacts_is_not_validated():
    """Paused/failed stages with zero draft_artifacts must not claim artifacts_generated=True."""
    st = PipelineState(run_id="empty_pause", idea="Online Bookstore", status="paused_quota")
    st.mark_stage_paused_quota(
        "requirements",
        error="TPD reached",
        agent_invoked=True,
        draft_artifacts=[],
    )
    vs = st.get_validation_status()
    assert vs["artifacts_generated"] is False
    assert vs["verdict_label"] == "NOT VALIDATED"

    st_with_draft = PipelineState(run_id="draft_pause", idea="Online Bookstore", status="paused_quota")
    st_with_draft.mark_stage_paused_quota(
        "requirements",
        error="TPD reached",
        agent_invoked=True,
        draft_artifacts=["artifacts/requirements.md"],
    )
    vs_draft = st_with_draft.get_validation_status()
    assert vs_draft["artifacts_generated"] is True
    assert vs_draft["verdict_label"] == "ARTIFACTS GENERATED (UNVALIDATED)"


@pytest.mark.parametrize("pause_stage", STAGES)
def test_seven_stage_ordering_and_pause_resume_at_every_boundary(tmp_path, pause_stage):
    """Pipeline preserves 7-stage order, stops safely on quota pause, and resumes without repeating completed stages."""
    base_dir = tmp_path / "runs"
    run_id = f"run_boundary_{pause_stage}"
    idea = f"Build a Custom Inventory Analytics CLI ({pause_stage})"
    store = ArtifactStore(run_id=run_id, base_dir=base_dir)
    el = EventLogger(run_id=run_id, base_dir=base_dir)

    pass_report = {
        "total": 2,
        "passed": 2,
        "failed": 0,
        "failures": [],
        "coverage": 92.0,
        "summary": "2 passed",
    }
    fail_report = {
        "total": 2,
        "passed": 1,
        "failed": 1,
        "failures": [{"test": "tests/test_inv.py::test_r001_calc", "error": "AssertionError"}],
        "coverage": 85.0,
        "summary": "1 passed, 1 failed",
    }

    call_log_run1: list[str] = []
    call_log_run2: list[str] = []
    active_log = call_log_run1
    paused_once = {"done": False}
    debug_pass_mode = pause_stage == "debugging"

    def _maybe_pause(stg: str):
        if stg == pause_stage and not paused_once["done"]:
            paused_once["done"] = True
            raise DailyQuotaExceededError(
                f"TPD limit at {stg}",
                limit=200000,
                used=200000,
                requested=1000,
            )

    def _req_run(ctx: AgentContext):
        active_log.append("requirements")
        assert ctx.project_idea == idea
        _maybe_pause("requirements")
        store.save_json(
            "requirements.json",
            {
                "project_name": "InventoryAnalytics",
                "summary": f"Analytics for {ctx.project_idea}",
                "constraints": ["Python 3.10+", "Local SQLite only"],
                "requirements": [
                    {
                        "id": "R-001",
                        "title": "Calculate Totals",
                        "description": "Compute totals",
                        "priority": "P0",
                        "acceptance_criteria": ["Given items When totaled Then exact sum"],
                    }
                ],
                "non_functional_requirements": [
                    {
                        "id": "R-002",
                        "title": "Query Latency",
                        "description": "Fast query response",
                        "priority": "P1",
                        "acceptance_criteria": ["Given 1000 rows When queried Then < 200ms"],
                    }
                ],
            },
        )
        store.save_markdown("requirements", "# InventoryAnalytics\n")
        return AgentOutcome(success=True, tokens=50, duration=0.1)

    def _des_run(ctx: AgentContext):
        active_log.append("design")
        assert ctx.project_idea == idea
        _maybe_pause("design")
        store.save_json(
            "manifest.json",
            {
                "modules": ["inv"],
                "files": ["src/inv.py", "tests/test_inv.py"],
                "endpoints": [],
                "data_models": ["Item(id: int, qty: int)"],
                "requirement_map": {
                    "R-001": ["src/inv.py", "tests/test_inv.py"],
                    "R-002": ["src/inv.py", "tests/test_inv.py"],
                },
            },
        )
        store.save_markdown("design", "# Design\n")
        return AgentOutcome(success=True, tokens=50, duration=0.1)

    def _dev_run(ctx: AgentContext):
        active_log.append("development")
        assert ctx.project_idea == idea
        _maybe_pause("development")
        store.save_project_file(
            "src/inv.py",
            '"""Inventory module."""\n\n\ndef calc_total(vals: list[int]) -> int:\n    """Sum."""\n    return sum(vals)\n',
        )
        return AgentOutcome(success=True, tokens=80, duration=0.1)

    def _tst_run(ctx: AgentContext):
        if ctx.stage == "testing":
            active_log.append("testing")
        assert ctx.project_idea == idea
        if ctx.stage == "testing":
            _maybe_pause("testing")
        store.save_project_file(
            "tests/test_inv.py",
            "from src.inv import calc_total\n\n\n"
            "def test_r001_calculate_totals():\n"
            '    """[R-001] Calculate totals accurately."""\n'
            "    assert calc_total([2, 3]) == 5\n\n\n"
            "def test_r002_query_latency():\n"
            '    """[R-002] Query latency benchmark."""\n'
            "    assert calc_total([1, 1]) == 2\n",
        )
        rep = fail_report if (debug_pass_mode and len(call_log_run2) == 0 and active_log is call_log_run1) else pass_report
        store.save_json("test_report.json", rep)
        return AgentOutcome(
            success=(rep["failed"] == 0),
            tokens=60,
            duration=0.1,
            artifacts={"test_report": rep},
        )

    def _dbg_run(ctx: AgentContext):
        active_log.append("debugging")
        assert ctx.project_idea == idea
        _maybe_pause("debugging")
        store.save_json("test_report.json", pass_report)
        return AgentOutcome(success=True, tokens=40, duration=0.1)

    def _rev_run(ctx: AgentContext):
        active_log.append("review")
        assert ctx.project_idea == idea
        _maybe_pause("review")
        store.save_json("review.json", {"verdict": "pass", "findings": []})
        store.save_markdown("review", "# Review\nClean.\n")
        return AgentOutcome(success=True, tokens=30, duration=0.1, artifacts={"deterministic": False})

    def _doc_run(ctx: AgentContext):
        active_log.append("documentation")
        assert ctx.project_idea == idea
        _maybe_pause("documentation")
        store.save_project_file(
            "README.md",
            f"# InventoryAnalytics\n{idea}\n## Setup\nx\n## Usage\nx\n## Tests\nx\n",
        )
        store.save_project_file("docs/ARCHITECTURE.md", "# Architecture\n")
        return AgentOutcome(success=True, tokens=30, duration=0.1, artifacts={"deterministic": False})

    with (
        patch("devfactory.orchestrator.pipeline.create_requirements_agent") as m_req,
        patch("devfactory.orchestrator.pipeline.create_design_agent") as m_des,
        patch("devfactory.orchestrator.pipeline.create_developer_agent") as m_dev,
        patch("devfactory.orchestrator.pipeline.create_tester_agent") as m_tst,
        patch("devfactory.orchestrator.pipeline.create_debugger_agent") as m_dbg,
        patch("devfactory.orchestrator.pipeline.create_reviewer_agent") as m_rev,
        patch("devfactory.orchestrator.pipeline.create_documenter_agent") as m_doc,
    ):
        m_req.return_value.run.side_effect = _req_run
        m_des.return_value.run.side_effect = _des_run
        m_dev.return_value.run.side_effect = _dev_run
        m_tst.return_value.run.side_effect = _tst_run
        m_dbg.return_value.run.side_effect = _dbg_run
        m_rev.return_value.run.side_effect = _rev_run
        m_doc.return_value.run.side_effect = _doc_run

        cfg1 = PipelineConfig(
            idea=idea,
            run_id=run_id,
            auto_fallback=False,
            use_stage_routing=False,
            max_debug_cycles=1,
        )
        st1 = FactoryPipeline(
            config=cfg1, store=store, event_logger=el, app_config=_make_cfg(tmp_path, tmp_path)
        ).run()

        assert st1.status == "paused_quota"
        assert st1.current_stage == pause_stage
        assert st1.stages[pause_stage].status == "paused_quota"
        assert st1.stages[pause_stage].gate_passed is not True

        pause_idx = STAGES.index(pause_stage)
        for prior_stage in STAGES[:pause_idx]:
            if prior_stage == "debugging" and not debug_pass_mode:
                assert st1.stages[prior_stage].status == "skipped"
            else:
                assert st1.stages[prior_stage].status == "completed"
        for later_stage in STAGES[pause_idx + 1 :]:
            assert st1.stages[later_stage].status == "pending"

        # Resume from saved checkpoint with stale/different caller idea -> state.json idea wins
        active_log = call_log_run2
        cfg2 = PipelineConfig(
            idea="",
            run_id=run_id,
            resume=True,
            auto_fallback=False,
            use_stage_routing=False,
            max_debug_cycles=1,
        )
        st2 = FactoryPipeline(
            config=cfg2, store=store, event_logger=el, app_config=_make_cfg(tmp_path, tmp_path)
        ).run()

    assert st2.status == "completed"
    assert st2.idea == idea
    assert st2.get_validation_status()["fully_validated"] is True
    # Already-completed/skipped stages before pause_stage must NOT re-execute on resume
    for prior_stage in STAGES[:pause_idx]:
        assert prior_stage not in call_log_run2, f"{prior_stage} repeated unnecessarily on resume"
    assert pause_stage in call_log_run2

    # Traceability must include both R-001 and NFR R-002
    trace_data = json.loads((store.artifacts_dir / "traceability.json").read_text(encoding="utf-8"))
    trace_ids = [row["requirement_id"] for row in trace_data]
    assert trace_ids == ["R-001", "R-002"]
    assert all(row["status"] == "PASSED" for row in trace_data)


def test_base_agent_preserves_tool_calls_on_quota_pause_and_run_tests_parses_count(tmp_path):
    """BaseAgent preserves tool_calls on DailyQuotaExceededError and run_tests reports exact count."""
    base_dir = tmp_path / "runs"
    store = ArtifactStore(run_id="run_partial_tools", base_dir=base_dir)
    el = EventLogger(run_id="run_partial_tools", base_dir=base_dir)
    cfg = _make_cfg(store.run_dir, tmp_path)

    mock_llm = MagicMock()
    mock_llm.format_tool_schema.return_value = []
    # First turn creates requirements.md; second turn raises DailyQuotaExceededError
    from agent.llm_client import ToolCallRequest

    mock_llm.chat.side_effect = [
        LLMResponse(
            content=None,
            tool_calls=[
                ToolCallRequest(
                    id="tc1",
                    tool_name="create_file",
                    arguments={"filename": "artifacts/requirements.md", "content": "# Reqs\n"},
                )
            ],
            prompt_tokens=100,
            completion_tokens=40,
            total_tokens=140,
        ),
        DailyQuotaExceededError("TPD reached", limit=200000, used=200000, requested=500),
    ]

    agent = BaseAgent(
        AgentSpec(
            name="RequirementsAgent",
            allowed_tools=["create_file"],
            writable_dirs=["artifacts"],
            max_iterations=3,
        )
    )
    ctx = AgentContext(
        run_id="run_partial_tools",
        task="Produce requirements",
        store=store,
        stage="requirements",
        event_logger=el,
        config=cfg,
        llm_client=mock_llm,
        project_idea="Build a Podcast Manager CLI",
    )
    with pytest.raises(DailyQuotaExceededError) as exc_info:
        agent.run(ctx)

    partial = getattr(exc_info.value, "_partial_metrics", {})
    assert partial["tokens"] == 140
    assert partial["tool_calls"] == 1
    assert partial["tool_calls_by_tool"] == {"create_file": 1}

    # Verify run_tests() parses exact multi-test pass counts even with coverage enabled
    proj = tmp_path / "mini_proj"
    (proj / "src").mkdir(parents=True)
    (proj / "tests").mkdir(parents=True)
    (proj / "src" / "calc.py").write_text(
        '"""Calc."""\n\n\ndef add(a: int, b: int) -> int:\n    """Add."""\n    return a + b\n',
        encoding="utf-8",
    )
    (proj / "tests" / "test_calc.py").write_text(
        "from src.calc import add\n\n\n"
        "def test_r001_one():\n    assert add(1, 2) == 3\n\n\n"
        "def test_r001_two():\n    assert add(3, 4) == 7\n",
        encoding="utf-8",
    )
    t_cfg = _make_cfg(proj, tmp_path)
    res = run_tests(path="tests", approved=True, timeout=30, config=t_cfg, coverage=True, cov_path="src")
    assert res["success"] is True
    assert res["total"] == 2
    assert res["passed"] == 2
    assert res["failed"] == 0
    assert res["coverage"] == 100.0

