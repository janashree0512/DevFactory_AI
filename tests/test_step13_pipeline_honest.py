"""
tests/test_step13_pipeline_honest.py
=====================================
Step 13 integration-test suite: exercises ALL 7 canonical stage runners
(requirements, design, development, testing, debugging, review, documentation)
through the REAL FactoryPipeline code paths with mocked agents.

Coverage targets: pipeline.py >= 85%, gates.py >= 85%.
"""

import json
import time
from unittest.mock import MagicMock, patch

import pytest

from agent.llm_client import DailyQuotaExceededError
from devfactory.artifacts.models import AgentOutcome, ReviewFinding, ReviewReport, TestReport
from devfactory.artifacts.store import ArtifactStore
from devfactory.observability.events import EventLogger
from devfactory.observability.metrics import collect_run_metrics
from devfactory.observability.report import generate_run_report
from devfactory.orchestrator.gates import (
    evaluate_gate_g1,
    evaluate_gate_g2,
    evaluate_gate_g3,
    evaluate_gate_g4,
    evaluate_gate_g5,
    evaluate_gate_g6,
)
from devfactory.orchestrator.pipeline import FactoryPipeline, PipelineConfig
from devfactory.orchestrator.state import STAGES, PipelineState
from factory import STAGE_DISPLAY_META, handle_run_command


# ---------------------------------------------------------------------------
# Valid artifact payloads matching validators.py schemas
# ---------------------------------------------------------------------------

VALID_REQUIREMENTS = {
    "project_name": "Library API",
    "summary": "REST API for managing library books and loans.",
    "requirements": [
        {
            "id": "R-001",
            "title": "List books",
            "description": "Users can list all books",
            "priority": "P0",
            "acceptance_criteria": [
                "Given books exist, when GET /books is called, then return 200 OK"
            ],
        }
    ],
    "non_functional_requirements": [],
    "assumptions": ["Uses SQLite or in-memory storage."],
}

VALID_MANIFEST = {
    "modules": ["models", "api"],
    "files": ["src/models.py", "src/api.py"],
    "endpoints": [],
    "data_models": ["Book"],
    "requirement_map": {"R-001": ["models", "api"]},
    "architecture_notes": "Simple modular REST API",
}

VALID_REVIEW_REPORT = {
    "summary": "No critical issues found.",
    "verdict": "pass",
    "findings": [],
}

CRITICAL_REVIEW_REPORT = {
    "summary": "Hardcoded secret found.",
    "verdict": "fail",
    "findings": [
        {
            "id": "SEC-001",
            "severity": "critical",
            "category": "security",
            "description": "API key hardcoded in source",
            "file": "src/api.py",
            "line": 10,
            "recommendation": "Use environment variable instead.",
        }
    ],
}

PASSING_TEST_REPORT = {
    "total": 4,
    "passed": 4,
    "failed": 0,
    "failures": [],
    "coverage": 88.0,
    "summary": "4 passed in 0.12s",
}

FAILING_TEST_REPORT = {
    "total": 4,
    "passed": 2,
    "failed": 2,
    "failures": [{"test": "tests/test_api.py::test_r001", "error": "AssertionError"}],
    "coverage": 60.0,
    "summary": "2 passed, 2 failed",
}


def _make_outcome(
    tokens: int = 100,
    iters: int = 1,
    duration: float = 0.25,
    success: bool = True,
    artifacts: dict | None = None,
) -> AgentOutcome:
    return AgentOutcome(
        success=success,
        tokens=tokens,
        iterations=iters,
        duration=duration,
        artifacts=artifacts or {},
        per_file_metrics={},
    )


@pytest.fixture
def tmp_run(tmp_path):
    """Create an isolated run directory and return (run_id, store, event_logger)."""
    run_id = f"test_run_{int(time.time() * 1000)}"
    store = ArtifactStore(run_id=run_id, base_dir=tmp_path)
    store.artifacts_dir.mkdir(parents=True, exist_ok=True)
    store.project_dir.mkdir(parents=True, exist_ok=True)
    el = EventLogger(run_id=run_id, base_dir=tmp_path)
    return run_id, store, el


def _write_valid_requirements(store: ArtifactStore) -> None:
    (store.artifacts_dir / "requirements.json").write_text(
        json.dumps(VALID_REQUIREMENTS), encoding="utf-8"
    )
    (store.artifacts_dir / "requirements.md").write_text(
        "# Requirements\n\n- R-001: List books\n", encoding="utf-8"
    )


def _write_valid_manifest(store: ArtifactStore) -> None:
    (store.artifacts_dir / "manifest.json").write_text(json.dumps(VALID_MANIFEST), encoding="utf-8")
    (store.artifacts_dir / "design.md").write_text(
        "# Design\n\nModular REST API.\n", encoding="utf-8"
    )


def _write_valid_src(store: ArtifactStore) -> None:
    src = store.project_dir / "src"
    src.mkdir(parents=True, exist_ok=True)
    (src / "models.py").write_text(
        '"""Models module."""\n\n\nclass Book:\n    """Book entity."""\n\n    pass\n',
        encoding="utf-8",
    )
    tests = store.project_dir / "tests"
    tests.mkdir(parents=True, exist_ok=True)
    (tests / "test_models.py").write_text(
        '"""Requirement-traced tests."""\n\n'
        "from src.models import Book\n\n\n"
        "def test_r001_list_books():\n"
        '    """[R-001] Verify Book model instantiates cleanly."""\n'
        "    book = Book()\n"
        '    assert book.__class__.__name__ == "Book"\n',
        encoding="utf-8",
    )


def _write_valid_tests_report(store: ArtifactStore, report: dict | None = None) -> None:
    (store.artifacts_dir / "test_report.json").write_text(
        json.dumps(report or PASSING_TEST_REPORT), encoding="utf-8"
    )


def _write_valid_review(store: ArtifactStore, report: dict | None = None) -> None:
    (store.artifacts_dir / "review.json").write_text(
        json.dumps(report or VALID_REVIEW_REPORT), encoding="utf-8"
    )
    (store.artifacts_dir / "review.md").write_text("# Review\n\nClean review.\n", encoding="utf-8")


def _write_valid_docs(store: ArtifactStore) -> None:
    (store.project_dir / "README.md").write_text(
        "# My Project\n\n## Setup\nInstall deps.\n\n## Usage\nRun CLI.\n\n## Tests\nRun pytest.\n",
        encoding="utf-8",
    )
    docs = store.project_dir / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "ARCHITECTURE.md").write_text("# Architecture\n\nLayered modules.\n", encoding="utf-8")


def _build_pipeline(run_id, store, el, **kwargs) -> FactoryPipeline:
    defaults = {
        "idea": "test library api",
        "run_id": run_id,
        "approve_stages": False,
        "global_max_tokens": 500_000,
        "max_stage_retries": 1,
    }
    defaults.update(kwargs)
    cfg = PipelineConfig(**defaults)
    return FactoryPipeline(config=cfg, store=store, event_logger=el, llm_client=None)


# ===========================================================================
# T1 - All 7 stages happy path through REAL stage runners
# ===========================================================================


class TestHappyPath:
    """Every stage runner executes cleanly, evaluates real gates, and persists state.json."""

    def test_all_7_stages_complete(self, tmp_run):
        run_id, store, el = tmp_run
        _write_valid_requirements(store)
        _write_valid_manifest(store)
        _write_valid_src(store)
        _write_valid_tests_report(store, PASSING_TEST_REPORT)
        _write_valid_review(store, VALID_REVIEW_REPORT)
        _write_valid_docs(store)

        events_seen = []

        with (
            patch("devfactory.orchestrator.pipeline.create_requirements_agent") as m_req,
            patch("devfactory.orchestrator.pipeline.create_design_agent") as m_des,
            patch("devfactory.orchestrator.pipeline.create_developer_agent") as m_dev,
            patch("devfactory.orchestrator.pipeline.create_tester_agent") as m_tst,
            patch("devfactory.orchestrator.pipeline.create_debugger_agent") as m_dbg,
            patch("devfactory.orchestrator.pipeline.create_reviewer_agent") as m_rev,
            patch("devfactory.orchestrator.pipeline.create_documenter_agent") as m_doc,
            patch("devfactory.orchestrator.pipeline.build_traceability_matrix") as m_trace,
        ):
            m_req.return_value.run.return_value = _make_outcome(tokens=120)
            m_des.return_value.run.return_value = _make_outcome(tokens=150)
            m_dev.return_value.run.return_value = _make_outcome(tokens=200)
            m_tst.return_value.run.return_value = _make_outcome(
                tokens=110, artifacts={"test_report": PASSING_TEST_REPORT}
            )
            m_rev.return_value.run.return_value = _make_outcome(tokens=80)
            m_doc.return_value.run.return_value = _make_outcome(tokens=60)
            m_trace.return_value = ([], "| R-001 | models | src/models.py |")

            pipeline = _build_pipeline(
                run_id,
                store,
                el,
                stage_callback=lambda s, a, d: events_seen.append((s, a)),
            )
            final_state = pipeline.run()

        assert final_state.status == "completed"
        assert m_dbg.return_value.run.call_count == 0  # debugging skipped when tests pass

        # Canonical stages only
        assert tuple(final_state.stages.keys()) == STAGES

        for stg in ("requirements", "design", "development", "testing", "review", "documentation"):
            assert final_state.stages[stg].status == "completed"
            assert final_state.stages[stg].agent_invoked is True
            assert final_state.stages[stg].reused is False
            assert final_state.stages[stg].tokens > 0

        dbg = final_state.stages["debugging"]
        assert dbg.status == "skipped"
        assert dbg.agent_invoked is False
        assert dbg.reused is False

        assert final_state.total_tokens == 120 + 150 + 200 + 110 + 80 + 60
        assert ("debugging", "skipped") in events_seen

        saved = json.loads((store.run_dir / "state.json").read_text(encoding="utf-8"))
        assert saved["stages"]["review"]["agent_invoked"] is True
        report_md = generate_run_report(run_id, store=store)
        assert "| `debugging` | DebuggerAgent | skipped (0 defects) |" in report_md

    def test_mocked_agent_with_zero_tokens_still_records_agent_invoked_true(self, tmp_run):
        """agent_invoked must come from the code path (run() called), NOT tokens > 0."""
        run_id, store, el = tmp_run
        _write_valid_requirements(store)
        _write_valid_manifest(store)
        _write_valid_src(store)
        _write_valid_tests_report(store, PASSING_TEST_REPORT)
        _write_valid_review(store, VALID_REVIEW_REPORT)
        _write_valid_docs(store)

        with (
            patch("devfactory.orchestrator.pipeline.create_requirements_agent") as m_req,
            patch("devfactory.orchestrator.pipeline.create_design_agent") as m_des,
            patch("devfactory.orchestrator.pipeline.create_developer_agent") as m_dev,
            patch("devfactory.orchestrator.pipeline.create_tester_agent") as m_tst,
            patch("devfactory.orchestrator.pipeline.create_reviewer_agent") as m_rev,
            patch("devfactory.orchestrator.pipeline.create_documenter_agent") as m_doc,
            patch("devfactory.orchestrator.pipeline.build_traceability_matrix"),
        ):
            # All mocked agents return 0 tokens
            m_req.return_value.run.return_value = _make_outcome(tokens=0)
            m_des.return_value.run.return_value = _make_outcome(tokens=0)
            m_dev.return_value.run.return_value = _make_outcome(tokens=0)
            m_tst.return_value.run.return_value = _make_outcome(
                tokens=0, artifacts={"test_report": PASSING_TEST_REPORT}
            )
            m_rev.return_value.run.return_value = _make_outcome(tokens=0)
            m_doc.return_value.run.return_value = _make_outcome(tokens=0)

            final_state = _build_pipeline(run_id, store, el).run()

        assert final_state.status == "completed"
        assert final_state.total_tokens == 0
        for stg in ("requirements", "design", "development", "testing", "review", "documentation"):
            assert final_state.stages[stg].agent_invoked is True, (
                f"{stg} should be agent_invoked=True even with tokens=0"
            )
            assert final_state.stages[stg].reused is False

        # Debugging took the skipped code path -> False
        assert final_state.stages["debugging"].agent_invoked is False

        # Report respects agent_invoked=True and does NOT mark invoked stages as deterministic
        report_md = generate_run_report(run_id, store=store)
        assert "| `requirements` | RequirementsAgent | completed |" in report_md
        assert "| `debugging` | DebuggerAgent | skipped (0 defects) |" in report_md

    def test_deterministic_stage_reports_agent_invoked_false(self, tmp_run):
        """Real deterministic stages (review AST scan, documenter templates, skipped debug) report agent_invoked=False."""
        run_id, store, el = tmp_run
        _write_valid_requirements(store)
        _write_valid_manifest(store)
        _write_valid_src(store)
        _write_valid_tests_report(store, PASSING_TEST_REPORT)

        with (
            patch("devfactory.orchestrator.pipeline.create_requirements_agent") as m_req,
            patch("devfactory.orchestrator.pipeline.create_design_agent") as m_des,
            patch("devfactory.orchestrator.pipeline.create_developer_agent") as m_dev,
            patch("devfactory.orchestrator.pipeline.create_tester_agent") as m_tst,
            # Note: create_reviewer_agent and create_documenter_agent are NOT mocked:
            # they run their real deterministic AST / template implementations.
            patch("devfactory.orchestrator.pipeline.build_traceability_matrix"),
        ):
            m_req.return_value.run.return_value = _make_outcome(tokens=100)
            m_des.return_value.run.return_value = _make_outcome(tokens=100)
            m_dev.return_value.run.return_value = _make_outcome(tokens=100)
            m_tst.return_value.run.return_value = _make_outcome(
                tokens=100, artifacts={"test_report": PASSING_TEST_REPORT}
            )

            final_state = _build_pipeline(run_id, store, el).run()

        assert final_state.status == "completed"
        for stg in ("requirements", "design", "development", "testing"):
            assert final_state.stages[stg].agent_invoked is True

        # Skipped debugging stage
        assert final_state.stages["debugging"].status == "skipped"
        assert final_state.stages["debugging"].agent_invoked is False

        # Real deterministic review and documentation stages
        for stg in ("review", "documentation"):
            assert final_state.stages[stg].status == "completed"
            assert final_state.stages[stg].agent_invoked is False
            assert final_state.stages[stg].reused is False

        report_md = generate_run_report(run_id, store=store)
        assert "| `review` | ReviewerAgent | deterministic |" in report_md
        assert "| `documentation` | DocumenterAgent | deterministic |" in report_md
        assert "| `debugging` | DebuggerAgent | skipped (0 defects) |" in report_md

    def test_stage_invocation_order(self, tmp_run):
        run_id, store, el = tmp_run
        _write_valid_requirements(store)
        _write_valid_manifest(store)
        _write_valid_src(store)
        _write_valid_tests_report(store, PASSING_TEST_REPORT)
        _write_valid_review(store, VALID_REVIEW_REPORT)
        _write_valid_docs(store)

        call_order = []

        def track(label, tokens=100, artifacts=None):
            def run_fn(*a, **kw):
                call_order.append(label)
                return _make_outcome(tokens=tokens, artifacts=artifacts)

            return run_fn

        with (
            patch("devfactory.orchestrator.pipeline.create_requirements_agent") as mr,
            patch("devfactory.orchestrator.pipeline.create_design_agent") as md,
            patch("devfactory.orchestrator.pipeline.create_developer_agent") as mdev,
            patch("devfactory.orchestrator.pipeline.create_tester_agent") as mtst,
            patch("devfactory.orchestrator.pipeline.create_reviewer_agent") as mrev,
            patch("devfactory.orchestrator.pipeline.create_documenter_agent") as mdoc,
            patch("devfactory.orchestrator.pipeline.build_traceability_matrix"),
        ):
            mr.return_value.run.side_effect = track("requirements")
            md.return_value.run.side_effect = track("design")
            mdev.return_value.run.side_effect = track("development")
            mtst.return_value.run.side_effect = track(
                "testing", artifacts={"test_report": PASSING_TEST_REPORT}
            )
            mrev.return_value.run.side_effect = track("review", tokens=0)
            mdoc.return_value.run.side_effect = track("documentation", tokens=0)

            pipeline = _build_pipeline(run_id, store, el)
            pipeline.run()

        assert call_order == [
            "requirements",
            "design",
            "development",
            "testing",
            "review",
            "documentation",
        ]


# ===========================================================================
# T2 - G3 failure stops pipeline
# ===========================================================================


class TestG3Failure:
    """Development gate G3 failure halts pipeline cleanly and records tokens spent."""

    def test_pipeline_stops_on_g3_failure_no_src(self, tmp_run):
        run_id, store, el = tmp_run
        _write_valid_requirements(store)
        _write_valid_manifest(store)
        # Empty src/ -> Gate G3 fails

        with (
            patch("devfactory.orchestrator.pipeline.create_requirements_agent") as mr,
            patch("devfactory.orchestrator.pipeline.create_design_agent") as md,
            patch("devfactory.orchestrator.pipeline.create_developer_agent") as mdev,
            patch("devfactory.orchestrator.pipeline.create_tester_agent") as mtst,
        ):
            mr.return_value.run.return_value = _make_outcome(tokens=100)
            md.return_value.run.return_value = _make_outcome(tokens=100)
            mdev.return_value.run.return_value = _make_outcome(tokens=250)

            pipeline = _build_pipeline(run_id, store, el)
            final_state = pipeline.run()

        assert final_state.status == "failed"
        dev = final_state.stages["development"]
        assert dev.status == "failed"
        assert dev.tokens == 250
        assert dev.agent_invoked is True
        assert dev.gate_passed is False
        assert "No Python" in (dev.error or "")
        assert final_state.stages["testing"].status == "pending"
        assert mtst.call_count == 0

    def test_pipeline_stops_on_g3_syntax_error(self, tmp_run):
        run_id, store, el = tmp_run
        _write_valid_requirements(store)
        _write_valid_manifest(store)
        src = store.project_dir / "src"
        src.mkdir(parents=True, exist_ok=True)
        (src / "broken.py").write_text("def broken(:\n    pass\n", encoding="utf-8")

        with (
            patch("devfactory.orchestrator.pipeline.create_requirements_agent") as mr,
            patch("devfactory.orchestrator.pipeline.create_design_agent") as md,
            patch("devfactory.orchestrator.pipeline.create_developer_agent") as mdev,
        ):
            mr.return_value.run.return_value = _make_outcome()
            md.return_value.run.return_value = _make_outcome()
            mdev.return_value.run.return_value = _make_outcome(tokens=80)

            pipeline = _build_pipeline(run_id, store, el)
            final_state = pipeline.run()

        assert final_state.status == "failed"
        assert final_state.stages["development"].status == "failed"
        assert "compilation" in (final_state.stages["development"].error or "").lower()


# ===========================================================================
# T3 - G4 failure after 3 cycles (and cycle-2 recovery)
# ===========================================================================


class TestG4DebuggingLoop:
    """Testing failure triggers up to 3 Debugger -> Tester cycles."""

    def test_debugging_fails_after_3_cycles(self, tmp_run):
        run_id, store, el = tmp_run
        _write_valid_requirements(store)
        _write_valid_manifest(store)
        _write_valid_src(store)
        _write_valid_tests_report(store, FAILING_TEST_REPORT)

        with (
            patch("devfactory.orchestrator.pipeline.create_requirements_agent") as mr,
            patch("devfactory.orchestrator.pipeline.create_design_agent") as md,
            patch("devfactory.orchestrator.pipeline.create_developer_agent") as mdev,
            patch("devfactory.orchestrator.pipeline.create_tester_agent") as mtst,
            patch("devfactory.orchestrator.pipeline.create_debugger_agent") as mdbg,
            patch("devfactory.orchestrator.pipeline.create_reviewer_agent") as mrev,
        ):
            mr.return_value.run.return_value = _make_outcome(tokens=50)
            md.return_value.run.return_value = _make_outcome(tokens=50)
            mdev.return_value.run.return_value = _make_outcome(tokens=50)
            # Initial test + 1 G4 failure Tester retry + 3 debug re-runs all fail
            mtst.return_value.run.return_value = _make_outcome(
                tokens=40, artifacts={"test_report": FAILING_TEST_REPORT}
            )
            mdbg.return_value.run.return_value = _make_outcome(tokens=60)

            pipeline = _build_pipeline(run_id, store, el, max_debug_cycles=3)
            final_state = pipeline.run()

        assert final_state.status == "failed"
        assert final_state.stages["testing"].status == "completed"
        assert final_state.stages["testing"].gate_passed is False
        assert final_state.stages["debugging"].status == "failed"
        assert final_state.stages["debugging"].agent_invoked is True
        assert final_state.stages["debugging"].tokens == 3 * (60 + 40)
        assert mdbg.return_value.run.call_count == 3
        assert (
            mtst.return_value.run.call_count == 5
        )  # 1 testing + 1 G4 tester retry + 3 debugging re-runs
        assert mrev.return_value.run.call_count == 0

    def test_debugging_recovers_on_cycle_2(self, tmp_run):
        run_id, store, el = tmp_run
        _write_valid_requirements(store)
        _write_valid_manifest(store)
        _write_valid_src(store)
        _write_valid_review(store, VALID_REVIEW_REPORT)
        _write_valid_docs(store)

        with (
            patch("devfactory.orchestrator.pipeline.create_requirements_agent") as mr,
            patch("devfactory.orchestrator.pipeline.create_design_agent") as md,
            patch("devfactory.orchestrator.pipeline.create_developer_agent") as mdev,
            patch("devfactory.orchestrator.pipeline.create_tester_agent") as mtst,
            patch("devfactory.orchestrator.pipeline.create_debugger_agent") as mdbg,
            patch("devfactory.orchestrator.pipeline.create_reviewer_agent") as mrev,
            patch("devfactory.orchestrator.pipeline.create_documenter_agent") as mdoc,
            patch("devfactory.orchestrator.pipeline.build_traceability_matrix"),
        ):
            mr.return_value.run.return_value = _make_outcome(tokens=50)
            md.return_value.run.return_value = _make_outcome(tokens=50)
            mdev.return_value.run.return_value = _make_outcome(tokens=50)
            mdbg.return_value.run.return_value = _make_outcome(tokens=70)
            mrev.return_value.run.return_value = _make_outcome(tokens=0)
            mdoc.return_value.run.return_value = _make_outcome(tokens=0)

            # testing fails -> G4 tester retry fails -> dbg cycle 1 fails -> dbg cycle 2 passes
            mtst.return_value.run.side_effect = [
                _make_outcome(tokens=30, artifacts={"test_report": FAILING_TEST_REPORT}),
                _make_outcome(tokens=30, artifacts={"test_report": FAILING_TEST_REPORT}),
                _make_outcome(tokens=30, artifacts={"test_report": FAILING_TEST_REPORT}),
                _make_outcome(tokens=30, artifacts={"test_report": PASSING_TEST_REPORT}),
            ]

            pipeline = _build_pipeline(run_id, store, el, max_debug_cycles=3)
            final_state = pipeline.run()

        assert final_state.status == "completed"
        assert final_state.stages["debugging"].status == "completed"
        assert final_state.stages["debugging"].gate_passed is True
        assert final_state.stages["debugging"].agent_invoked is True
        assert mdbg.return_value.run.call_count == 2


# ===========================================================================
# T4 - G5 critical -> Developer once -> Tester re-run -> pass
# ===========================================================================


class TestG5CriticalFeedbackLoop:
    """Critical review finding triggers Developer once -> Tester re-run -> Reviewer re-check."""

    def test_g5_critical_triggers_fix_and_passes(self, tmp_run):
        run_id, store, el = tmp_run
        _write_valid_requirements(store)
        _write_valid_manifest(store)
        _write_valid_src(store)
        _write_valid_tests_report(store, PASSING_TEST_REPORT)
        _write_valid_docs(store)

        with (
            patch("devfactory.orchestrator.pipeline.create_requirements_agent") as mr,
            patch("devfactory.orchestrator.pipeline.create_design_agent") as md,
            patch("devfactory.orchestrator.pipeline.create_developer_agent") as mdev,
            patch("devfactory.orchestrator.pipeline.create_tester_agent") as mtst,
            patch("devfactory.orchestrator.pipeline.create_reviewer_agent") as mrev,
            patch("devfactory.orchestrator.pipeline.create_documenter_agent") as mdoc,
            patch("devfactory.orchestrator.pipeline.build_traceability_matrix"),
        ):
            mr.return_value.run.return_value = _make_outcome(tokens=50)
            md.return_value.run.return_value = _make_outcome(tokens=50)
            mdev.return_value.run.return_value = _make_outcome(tokens=80)
            mtst.return_value.run.return_value = _make_outcome(
                tokens=30, artifacts={"test_report": PASSING_TEST_REPORT}
            )
            mrev.return_value.run.side_effect = [
                _make_outcome(tokens=40, artifacts={"review_report": CRITICAL_REVIEW_REPORT}),
                _make_outcome(tokens=40, artifacts={"review_report": VALID_REVIEW_REPORT}),
            ]
            mdoc.return_value.run.return_value = _make_outcome(tokens=0)

            pipeline = _build_pipeline(run_id, store, el)
            final_state = pipeline.run()

        assert final_state.status == "completed"
        assert final_state.stages["review"].status == "completed"
        assert final_state.stages["review"].gate_passed is True
        # Developer: 1 for development + 1 for G5 fix = 2
        assert mdev.return_value.run.call_count == 2
        # Tester: 1 for testing + 1 for G5 re-run = 2
        assert mtst.return_value.run.call_count == 2
        # Reviewer: 1 initial + 1 re-check = 2
        assert mrev.return_value.run.call_count == 2

    def test_g5_critical_still_fails_after_fix(self, tmp_run):
        run_id, store, el = tmp_run
        _write_valid_requirements(store)
        _write_valid_manifest(store)
        _write_valid_src(store)
        _write_valid_tests_report(store, PASSING_TEST_REPORT)

        with (
            patch("devfactory.orchestrator.pipeline.create_requirements_agent") as mr,
            patch("devfactory.orchestrator.pipeline.create_design_agent") as md,
            patch("devfactory.orchestrator.pipeline.create_developer_agent") as mdev,
            patch("devfactory.orchestrator.pipeline.create_tester_agent") as mtst,
            patch("devfactory.orchestrator.pipeline.create_reviewer_agent") as mrev,
        ):
            mr.return_value.run.return_value = _make_outcome(tokens=50)
            md.return_value.run.return_value = _make_outcome(tokens=50)
            mdev.return_value.run.return_value = _make_outcome(tokens=80)
            mtst.return_value.run.return_value = _make_outcome(
                tokens=30, artifacts={"test_report": PASSING_TEST_REPORT}
            )
            mrev.return_value.run.return_value = _make_outcome(
                tokens=40, artifacts={"review_report": CRITICAL_REVIEW_REPORT}
            )

            pipeline = _build_pipeline(run_id, store, el)
            final_state = pipeline.run()

        assert final_state.status == "failed"
        assert final_state.stages["review"].status == "failed"

    def test_g5_fix_breaks_tests_fails_review(self, tmp_run):
        run_id, store, el = tmp_run
        _write_valid_requirements(store)
        _write_valid_manifest(store)
        _write_valid_src(store)

        with (
            patch("devfactory.orchestrator.pipeline.create_requirements_agent") as mr,
            patch("devfactory.orchestrator.pipeline.create_design_agent") as md,
            patch("devfactory.orchestrator.pipeline.create_developer_agent") as mdev,
            patch("devfactory.orchestrator.pipeline.create_tester_agent") as mtst,
            patch("devfactory.orchestrator.pipeline.create_reviewer_agent") as mrev,
        ):
            mr.return_value.run.return_value = _make_outcome(tokens=50)
            md.return_value.run.return_value = _make_outcome(tokens=50)
            mdev.return_value.run.return_value = _make_outcome(tokens=80)
            mtst.return_value.run.side_effect = [
                _make_outcome(tokens=30, artifacts={"test_report": PASSING_TEST_REPORT}),
                _make_outcome(tokens=30, artifacts={"test_report": FAILING_TEST_REPORT}),
            ]
            mrev.return_value.run.return_value = _make_outcome(
                tokens=40, artifacts={"review_report": CRITICAL_REVIEW_REPORT}
            )

            pipeline = _build_pipeline(run_id, store, el)
            final_state = pipeline.run()

        assert final_state.status == "failed"
        assert "Tester re-run after G5 fix failed" in (final_state.stages["review"].error or "")


# ===========================================================================
# T5 - Budget stop mid-stage
# ===========================================================================


class TestBudgetStop:
    """Budget limit stops pipeline cleanly between stages or mid-stage inside loops."""

    def test_budget_stop_before_design(self, tmp_run):
        run_id, store, el = tmp_run
        _write_valid_requirements(store)

        with (
            patch("devfactory.orchestrator.pipeline.create_requirements_agent") as mr,
            patch("devfactory.orchestrator.pipeline.create_design_agent") as md,
        ):
            mr.return_value.run.return_value = _make_outcome(tokens=5_000)

            pipeline = _build_pipeline(run_id, store, el, global_max_tokens=1_000)
            final_state = pipeline.run()

        assert final_state.status == "stopped_budget"
        assert "budget" in (final_state.stop_reason or "").lower()
        assert md.call_count == 0
        saved = json.loads((store.run_dir / "state.json").read_text(encoding="utf-8"))
        assert saved["status"] == "stopped_budget"

    def test_budget_stop_mid_debugging_stage(self, tmp_run):
        run_id, store, el = tmp_run
        _write_valid_requirements(store)
        _write_valid_manifest(store)
        _write_valid_src(store)

        with (
            patch("devfactory.orchestrator.pipeline.create_requirements_agent") as mr,
            patch("devfactory.orchestrator.pipeline.create_design_agent") as md,
            patch("devfactory.orchestrator.pipeline.create_developer_agent") as mdev,
            patch("devfactory.orchestrator.pipeline.create_tester_agent") as mtst,
            patch("devfactory.orchestrator.pipeline.create_debugger_agent") as mdbg,
        ):
            mr.return_value.run.return_value = _make_outcome(tokens=100)
            md.return_value.run.return_value = _make_outcome(tokens=100)
            mdev.return_value.run.return_value = _make_outcome(tokens=100)
            mtst.return_value.run.return_value = _make_outcome(
                tokens=100, artifacts={"test_report": FAILING_TEST_REPORT}
            )
            # Debugger blows budget during cycle 1 before Tester re-run
            mdbg.return_value.run.return_value = _make_outcome(tokens=900)

            pipeline = _build_pipeline(
                run_id, store, el, global_max_tokens=1_000, max_debug_cycles=3
            )
            final_state = pipeline.run()

        assert final_state.status == "stopped_budget"
        assert mdbg.return_value.run.call_count == 1
        assert (
            mtst.return_value.run.call_count == 2
        )  # 1 initial + 1 G4 retry; stopped before debug re-test!

    def test_budget_stop_mid_review_stage(self, tmp_run):
        run_id, store, el = tmp_run
        _write_valid_requirements(store)
        _write_valid_manifest(store)
        _write_valid_src(store)

        with (
            patch("devfactory.orchestrator.pipeline.create_requirements_agent") as mr,
            patch("devfactory.orchestrator.pipeline.create_design_agent") as md,
            patch("devfactory.orchestrator.pipeline.create_developer_agent") as mdev,
            patch("devfactory.orchestrator.pipeline.create_tester_agent") as mtst,
            patch("devfactory.orchestrator.pipeline.create_reviewer_agent") as mrev,
        ):
            mr.return_value.run.return_value = _make_outcome(tokens=100)
            md.return_value.run.return_value = _make_outcome(tokens=100)
            mdev.return_value.run.return_value = _make_outcome(tokens=100)
            mtst.return_value.run.return_value = _make_outcome(
                tokens=100, artifacts={"test_report": PASSING_TEST_REPORT}
            )
            mrev.return_value.run.return_value = _make_outcome(
                tokens=800, artifacts={"review_report": CRITICAL_REVIEW_REPORT}
            )

            pipeline = _build_pipeline(run_id, store, el, global_max_tokens=1_000)
            final_state = pipeline.run()

        assert final_state.status == "stopped_budget"
        # Developer called once for development, NOT for G5 fix
        assert mdev.return_value.run.call_count == 1


# ===========================================================================
# T6 - Resume after failure
# ===========================================================================


class TestResumeAfterFailure:
    """With --resume, completed stages are marked reused=True, agent_invoked=False."""

    def test_resume_after_development_failure(self, tmp_run):
        run_id, store, el = tmp_run
        _write_valid_requirements(store)
        _write_valid_manifest(store)
        _write_valid_review(store, VALID_REVIEW_REPORT)
        _write_valid_docs(store)

        # Run 1: requirements + design succeed, development fails G3 (no src)
        with (
            patch("devfactory.orchestrator.pipeline.create_requirements_agent") as mr,
            patch("devfactory.orchestrator.pipeline.create_design_agent") as md,
            patch("devfactory.orchestrator.pipeline.create_developer_agent") as mdev,
        ):
            mr.return_value.run.return_value = _make_outcome(tokens=120)
            md.return_value.run.return_value = _make_outcome(tokens=140)
            mdev.return_value.run.return_value = _make_outcome(tokens=90)

            s1 = _build_pipeline(run_id, store, el).run()
            assert s1.status == "failed"
            assert s1.stages["development"].status == "failed"

        # Fix src/ and resume
        _write_valid_src(store)
        _write_valid_tests_report(store, PASSING_TEST_REPORT)

        with (
            patch("devfactory.orchestrator.pipeline.create_requirements_agent") as mr2,
            patch("devfactory.orchestrator.pipeline.create_design_agent") as md2,
            patch("devfactory.orchestrator.pipeline.create_developer_agent") as mdev2,
            patch("devfactory.orchestrator.pipeline.create_tester_agent") as mtst2,
            patch("devfactory.orchestrator.pipeline.create_reviewer_agent") as mrev2,
            patch("devfactory.orchestrator.pipeline.create_documenter_agent") as mdoc2,
            patch("devfactory.orchestrator.pipeline.build_traceability_matrix"),
        ):
            mdev2.return_value.run.return_value = _make_outcome(tokens=200)
            mtst2.return_value.run.return_value = _make_outcome(
                tokens=80, artifacts={"test_report": PASSING_TEST_REPORT}
            )
            mrev2.return_value.run.return_value = _make_outcome(tokens=0)
            mdoc2.return_value.run.return_value = _make_outcome(tokens=0)

            s2 = _build_pipeline(run_id, store, el, resume=True).run()

        assert s2.status == "completed"
        assert mr2.return_value.run.call_count == 0
        assert md2.return_value.run.call_count == 0
        assert s2.stages["requirements"].reused is True
        assert s2.stages["requirements"].agent_invoked is False
        assert s2.stages["design"].reused is True
        assert s2.stages["design"].agent_invoked is False
        assert s2.stages["development"].agent_invoked is True
        assert s2.stages["development"].reused is False

        report_md = generate_run_report(run_id, store=store)
        assert "| `requirements` | RequirementsAgent | reused |" in report_md


# ===========================================================================
# T7 - Approval reject and non-interactive auto-approve
# ===========================================================================


class TestApprovalGates:
    """Human approval rejection halts pipeline cleanly; non-interactive auto-approves."""

    def test_approval_reject_at_requirements(self, tmp_run):
        run_id, store, el = tmp_run
        _write_valid_requirements(store)

        with (
            patch("devfactory.orchestrator.pipeline.create_requirements_agent") as mr,
            patch("devfactory.orchestrator.pipeline.create_design_agent") as md,
        ):
            mr.return_value.run.return_value = _make_outcome(tokens=100)

            pipeline = _build_pipeline(
                run_id,
                store,
                el,
                approve_stages=True,
                approval_callback=lambda s, _: "reject" if s == "requirements" else "accept",
            )
            final_state = pipeline.run()

        assert final_state.status == "stopped_approval"
        assert "requirements" in (final_state.stop_reason or "").lower()
        assert md.call_count == 0

    def test_approval_reject_at_design(self, tmp_run):
        run_id, store, el = tmp_run
        _write_valid_requirements(store)
        _write_valid_manifest(store)

        with (
            patch("devfactory.orchestrator.pipeline.create_requirements_agent") as mr,
            patch("devfactory.orchestrator.pipeline.create_design_agent") as md,
            patch("devfactory.orchestrator.pipeline.create_developer_agent") as mdev,
        ):
            mr.return_value.run.return_value = _make_outcome(tokens=100)
            md.return_value.run.return_value = _make_outcome(tokens=100)

            pipeline = _build_pipeline(
                run_id,
                store,
                el,
                approve_stages=True,
                approval_callback=lambda s, _: "reject" if s == "design" else "accept",
            )
            final_state = pipeline.run()

        assert final_state.status == "stopped_approval"
        assert "design" in (final_state.stop_reason or "").lower()
        assert mdev.call_count == 0

    def test_non_interactive_auto_approves_and_logs(self, tmp_run):
        run_id, store, el = tmp_run
        _write_valid_requirements(store)
        _write_valid_manifest(store)
        _write_valid_src(store)
        _write_valid_tests_report(store, PASSING_TEST_REPORT)
        _write_valid_review(store, VALID_REVIEW_REPORT)
        _write_valid_docs(store)

        with (
            patch("devfactory.orchestrator.pipeline.create_requirements_agent") as mr,
            patch("devfactory.orchestrator.pipeline.create_design_agent") as md,
            patch("devfactory.orchestrator.pipeline.create_developer_agent") as mdev,
            patch("devfactory.orchestrator.pipeline.create_tester_agent") as mtst,
            patch("devfactory.orchestrator.pipeline.create_reviewer_agent") as mrev,
            patch("devfactory.orchestrator.pipeline.create_documenter_agent") as mdoc,
            patch("devfactory.orchestrator.pipeline.build_traceability_matrix"),
        ):
            mr.return_value.run.return_value = _make_outcome()
            md.return_value.run.return_value = _make_outcome()
            mdev.return_value.run.return_value = _make_outcome()
            mtst.return_value.run.return_value = _make_outcome(
                artifacts={"test_report": PASSING_TEST_REPORT}
            )
            mrev.return_value.run.return_value = _make_outcome(tokens=0)
            mdoc.return_value.run.return_value = _make_outcome(tokens=0)

            final_state = _build_pipeline(
                run_id, store, el, approve_stages=True, interactive=False
            ).run()

        assert final_state.status == "completed"
        events_text = (store.run_dir / "events.jsonl").read_text(encoding="utf-8")
        assert "approval_auto_accepted" in events_text


# ===========================================================================
# Transient exception retry + gate failures on requirements/design/docs
# ===========================================================================


class TestRetriesAndRemainingStageFailures:
    """Verify transient API retry behavior and G1/G2/G6 gate failures."""

    def test_transient_exception_retries_and_recovers(self, tmp_run):
        run_id, store, el = tmp_run
        _write_valid_requirements(store)
        _write_valid_manifest(store)
        _write_valid_src(store)
        _write_valid_tests_report(store, PASSING_TEST_REPORT)
        _write_valid_review(store, VALID_REVIEW_REPORT)
        _write_valid_docs(store)

        with (
            patch("devfactory.orchestrator.pipeline.create_requirements_agent") as mr,
            patch("devfactory.orchestrator.pipeline.create_design_agent") as md,
            patch("devfactory.orchestrator.pipeline.create_developer_agent") as mdev,
            patch("devfactory.orchestrator.pipeline.create_tester_agent") as mtst,
            patch("devfactory.orchestrator.pipeline.create_reviewer_agent") as mrev,
            patch("devfactory.orchestrator.pipeline.create_documenter_agent") as mdoc,
            patch("devfactory.orchestrator.pipeline.build_traceability_matrix"),
        ):
            mr.return_value.run.side_effect = [
                RuntimeError("Transient 429"),
                _make_outcome(tokens=100),
            ]
            md.return_value.run.return_value = _make_outcome(tokens=100)
            mdev.return_value.run.return_value = _make_outcome(tokens=100)
            mtst.return_value.run.return_value = _make_outcome(
                artifacts={"test_report": PASSING_TEST_REPORT}
            )
            mrev.return_value.run.return_value = _make_outcome(tokens=0)
            mdoc.return_value.run.return_value = _make_outcome(tokens=0)

            final_state = _build_pipeline(run_id, store, el, max_stage_retries=2).run()

        assert final_state.status == "completed"
        assert mr.return_value.run.call_count == 2

    def test_g1_g2_g6_gate_failures(self, tmp_run):
        run_id, store, el = tmp_run
        # 1. G1 fail
        with patch("devfactory.orchestrator.pipeline.create_requirements_agent") as mr:
            mr.return_value.run.return_value = _make_outcome(tokens=25)
            s = _build_pipeline(run_id, store, el).run()
            assert s.status == "failed"
            assert s.stages["requirements"].tokens == 25

        # 2. G6 fail
        run_id2, store2, el2 = (
            f"{run_id}_2",
            ArtifactStore(f"{run_id}_2", base_dir=store.base_dir),
            EventLogger(f"{run_id}_2", base_dir=store.base_dir),
        )
        store2.artifacts_dir.mkdir(parents=True, exist_ok=True)
        store2.project_dir.mkdir(parents=True, exist_ok=True)
        _write_valid_requirements(store2)
        _write_valid_manifest(store2)
        _write_valid_src(store2)
        _write_valid_tests_report(store2, PASSING_TEST_REPORT)
        _write_valid_review(store2, VALID_REVIEW_REPORT)
        # Missing README/docs -> G6 fails

        with (
            patch("devfactory.orchestrator.pipeline.create_requirements_agent") as mr,
            patch("devfactory.orchestrator.pipeline.create_design_agent") as md,
            patch("devfactory.orchestrator.pipeline.create_developer_agent") as mdev,
            patch("devfactory.orchestrator.pipeline.create_tester_agent") as mtst,
            patch("devfactory.orchestrator.pipeline.create_reviewer_agent") as mrev,
            patch("devfactory.orchestrator.pipeline.create_documenter_agent") as mdoc,
        ):
            mr.return_value.run.return_value = _make_outcome()
            md.return_value.run.return_value = _make_outcome()
            mdev.return_value.run.return_value = _make_outcome()
            mtst.return_value.run.return_value = _make_outcome(
                artifacts={"test_report": PASSING_TEST_REPORT}
            )
            mrev.return_value.run.return_value = _make_outcome(tokens=0)
            mdoc.return_value.run.return_value = _make_outcome(tokens=0)

            s2 = _build_pipeline(run_id2, store2, el2).run()
            assert s2.status == "failed"
            assert s2.stages["documentation"].status == "failed"


# ===========================================================================
# Single STAGES constant, no phantom stages, and unique run folder per `run`
# ===========================================================================


class TestCanonicalStagesAndUniqueRuns:
    """Single STAGES truth across state/metrics/report/CLI/UI + unique CLI run folder."""

    def test_stages_single_source_of_truth(self):
        expected = (
            "requirements",
            "design",
            "development",
            "testing",
            "debugging",
            "review",
            "documentation",
        )
        assert STAGES == expected
        assert tuple(STAGE_DISPLAY_META.keys()) == STAGES

    def test_metrics_ignore_phantom_stages(self, tmp_run):
        run_id, store, el = tmp_run
        # Write events carrying legacy phantom stage names
        el.log(stage="orchestrator", agent="orchestrator", event_type="pipeline_start", details={})
        el.log(
            stage="coding",
            agent="DeveloperAgent",
            event_type="tool_call",
            details={"tool": "create_file"},
        )
        metrics = collect_run_metrics(run_id, store=store)
        assert tuple(metrics.stages.keys()) == STAGES
        assert "orchestrator" not in metrics.stages
        assert "coding" not in metrics.stages

    def test_factory_run_always_creates_new_folder(self, tmp_path):
        created_runs = []

        def fake_pipeline_run(self):
            self.state.status = "completed"
            self.state.save(self.store)
            created_runs.append(self.config.run_id)
            return self.state

        with patch("factory.FactoryPipeline.run", autospec=True, side_effect=fake_pipeline_run):
            rc1 = handle_run_command(idea="Demo CLI app", run_id="same_id", base_dir=str(tmp_path))
            rc2 = handle_run_command(idea="Demo CLI app", run_id="same_id", base_dir=str(tmp_path))

        assert rc1 == 0 and rc2 == 0
        assert len(created_runs) == 2
        assert created_runs[0] != created_runs[1]
        assert (tmp_path / created_runs[0]).exists()
        assert (tmp_path / created_runs[1]).exists()


# ===========================================================================
# Direct Gate Unit Tests (gates.py >= 85%)
# ===========================================================================


class TestGateUnitCoverage:
    """Comprehensive unit tests covering all gate code paths in gates.py."""

    def test_g1_all_paths(self, tmp_path):
        assert evaluate_gate_g1(tmp_path).passed is False
        (tmp_path / "requirements.json").write_text("{bad", encoding="utf-8")
        assert evaluate_gate_g1(tmp_path).passed is False
        (tmp_path / "requirements.json").write_text(json.dumps({"foo": 1}), encoding="utf-8")
        assert evaluate_gate_g1(tmp_path).passed is False
        (tmp_path / "requirements.json").write_text(
            json.dumps(VALID_REQUIREMENTS), encoding="utf-8"
        )
        g1 = evaluate_gate_g1(tmp_path)
        assert g1.passed is True
        assert g1.to_dict()["name"] == "G1"

    def test_g2_all_paths(self, tmp_path):
        assert evaluate_gate_g2(tmp_path).passed is False
        (tmp_path / "manifest.json").write_text("{bad", encoding="utf-8")
        assert evaluate_gate_g2(tmp_path).passed is False
        (tmp_path / "manifest.json").write_text(json.dumps({"only": "x"}), encoding="utf-8")
        assert evaluate_gate_g2(tmp_path).passed is False
        (tmp_path / "manifest.json").write_text(json.dumps(VALID_MANIFEST), encoding="utf-8")
        assert evaluate_gate_g2(tmp_path).passed is True

    def test_g3_all_paths(self, tmp_path):
        (tmp_path / "src").mkdir()
        assert evaluate_gate_g3(tmp_path).passed is False
        (tmp_path / "src" / "bad.py").write_text("def x(:\n pass\n", encoding="utf-8")
        assert evaluate_gate_g3(tmp_path).passed is False
        (tmp_path / "src" / "bad.py").write_text(
            '"""Good module."""\n\n\ndef ok() -> int:\n    """Return 1."""\n    return 1\n',
            encoding="utf-8",
        )
        with patch(
            "subprocess.run", return_value=MagicMock(returncode=1, stdout="E501", stderr="")
        ):
            assert evaluate_gate_g3(tmp_path).passed is False
        with patch("subprocess.run", return_value=MagicMock(returncode=0, stdout="", stderr="")):
            assert evaluate_gate_g3(tmp_path).passed is True

    def test_g4_all_paths(self, tmp_path):
        assert evaluate_gate_g4(tmp_path / "missing.json").passed is False
        bad_file = tmp_path / "bad.json"
        bad_file.write_text("{bad", encoding="utf-8")
        assert evaluate_gate_g4(bad_file).passed is False
        assert evaluate_gate_g4("invalid_type").passed is False  # type: ignore[arg-type]
        assert (
            evaluate_gate_g4(TestReport(total=0, passed=0, failed=0, coverage=80.0)).passed is False
        )
        assert (
            evaluate_gate_g4(
                TestReport(total=2, passed=1, failed=1, coverage=80.0, failures=[{"test": "x"}])
            ).passed
            is False
        )
        assert (
            evaluate_gate_g4(
                TestReport(total=2, passed=2, failed=0, coverage=50.0), min_coverage=70.0
            ).passed
            is False
        )
        assert evaluate_gate_g4(PASSING_TEST_REPORT, min_coverage=70.0).passed is True
        ok_file = tmp_path / "ok.json"
        ok_file.write_text(json.dumps(PASSING_TEST_REPORT), encoding="utf-8")
        assert evaluate_gate_g4(ok_file, min_coverage=70.0).passed is True

    def test_g5_all_paths(self, tmp_path):
        assert evaluate_gate_g5(tmp_path / "missing.json").passed is False
        bad_file = tmp_path / "bad.json"
        bad_file.write_text("{bad", encoding="utf-8")
        assert evaluate_gate_g5(bad_file).passed is False
        assert evaluate_gate_g5(123).passed is False  # type: ignore[arg-type]
        crit = ReviewReport(
            verdict="fail",
            summary="critical",
            findings=[
                ReviewFinding(id="S1", severity="critical", category="security", description="bad")
            ],
        )
        assert evaluate_gate_g5(crit).passed is False
        maj = ReviewReport(
            verdict="pass",
            summary="major",
            findings=[
                ReviewFinding(id="M1", severity="major", category="style", description="warn")
            ],
        )
        assert evaluate_gate_g5(maj).passed is True
        assert evaluate_gate_g5(VALID_REVIEW_REPORT).passed is True

    def test_g6_all_paths(self, tmp_path):
        assert evaluate_gate_g6(tmp_path).passed is False
        (tmp_path / "README.md").write_text("# Hi\n", encoding="utf-8")
        assert evaluate_gate_g6(tmp_path).passed is False
        (tmp_path / "docs").mkdir()
        assert evaluate_gate_g6(tmp_path).passed is False
        (tmp_path / "README.md").write_text(
            "# App\n\n## Setup\nPip\n\n## Usage\nRun\n\n## Tests\nPytest\n",
            encoding="utf-8",
        )
        assert evaluate_gate_g6(tmp_path).passed is True

    def test_daily_quota_pauses_pipeline_and_resumes_same_stage(self, tmp_path):
        """TPD error marks pipeline paused_quota, keeps artifacts, creates no extra dirs, and --resume continues."""
        base_dir = tmp_path / "runs"
        run_id = "run_tpd_resume_test"
        store = ArtifactStore(run_id=run_id, base_dir=base_dir)
        el = EventLogger(run_id=run_id, base_dir=base_dir)

        _write_valid_requirements(store)
        _write_valid_manifest(store)
        _write_valid_src(store)
        _write_valid_tests_report(store, PASSING_TEST_REPORT)
        _write_valid_review(store, VALID_REVIEW_REPORT)
        _write_valid_docs(store)

        callbacks: list[tuple[str, str]] = []
        with (
            patch("devfactory.orchestrator.pipeline.create_requirements_agent") as m_req,
            patch("devfactory.orchestrator.pipeline.create_design_agent") as m_des,
        ):
            m_req.return_value.run.return_value = _make_outcome(tokens=120)
            m_des.return_value.run.side_effect = DailyQuotaExceededError(
                "Groq daily token quota (TPD) reached",
                limit=200000,
                used=199100,
                requested=1500,
                retry_after="5m25.728s",
                model="openai/gpt-oss-120b",
            )
            p1 = FactoryPipeline(
                config=PipelineConfig(
                    idea="Build API",
                    run_id=run_id,
                    resume=False,
                    reuse_existing=False,
                    auto_fallback=False,
                    stage_callback=lambda s, a, d: callbacks.append((s, a)),
                ),
                store=store,
                event_logger=el,
            )
            state1 = p1.run()

        assert state1.status == "paused_quota"
        assert state1.stages["requirements"].status == "completed"
        assert state1.stages["design"].status == "paused_quota"
        assert state1.stages["design"].duration > 0.0
        assert state1.total_duration > 0.0
        assert (
            m_des.return_value.run.call_count == 1
        )  # No pipeline stage retries when auto_fallback=False
        assert ("design", "paused_quota") in callbacks
        assert (store.artifacts_dir / "requirements.json").exists()
        assert len(list(base_dir.iterdir())) == 1

        # Resume same run with another model from the paused stage (design)
        with (
            patch("devfactory.orchestrator.pipeline.create_requirements_agent") as m_req2,
            patch("devfactory.orchestrator.pipeline.create_design_agent") as m_des2,
            patch("devfactory.orchestrator.pipeline.create_developer_agent") as m_dev2,
            patch("devfactory.orchestrator.pipeline.create_tester_agent") as m_tst2,
            patch("devfactory.orchestrator.pipeline.create_reviewer_agent") as m_rev2,
            patch("devfactory.orchestrator.pipeline.create_documenter_agent") as m_doc2,
            patch(
                "devfactory.orchestrator.pipeline.build_traceability_matrix", return_value=([], "")
            ),
        ):
            m_des2.return_value.run.return_value = _make_outcome(tokens=150)
            m_dev2.return_value.run.return_value = _make_outcome(tokens=200)
            m_tst2.return_value.run.return_value = _make_outcome(
                tokens=100, artifacts={"test_report": PASSING_TEST_REPORT}
            )
            m_rev2.return_value.run.return_value = _make_outcome(tokens=80)
            m_doc2.return_value.run.return_value = _make_outcome(tokens=60)

            p2 = FactoryPipeline(
                config=PipelineConfig(
                    idea="Build API",
                    run_id=run_id,
                    resume=True,
                    reuse_existing=False,
                    model_name="openai/gpt-oss-20b",
                ),
                store=ArtifactStore(run_id=run_id, base_dir=base_dir),
                event_logger=EventLogger(run_id=run_id, base_dir=base_dir),
            )
            state2 = p2.run()

        assert state2.status == "completed"
        assert m_req2.return_value.run.call_count == 0
        assert state2.stages["requirements"].reused is True
        assert m_des2.return_value.run.call_count == 1
        assert state2.stages["design"].status == "completed"
        assert len(list(base_dir.iterdir())) == 1

    def test_fallback_model_succeeds_and_records_models_and_events(self, tmp_path):
        """When primary model hits TPD quota and auto_fallback=True, pipeline retries once with fallback model."""
        base_dir = tmp_path / "runs"
        run_id = "run_fallback_success_test"
        store = ArtifactStore(run_id=run_id, base_dir=base_dir)
        el = EventLogger(run_id=run_id, base_dir=base_dir)

        _write_valid_requirements(store)
        _write_valid_manifest(store)
        _write_valid_src(store)
        _write_valid_tests_report(store, PASSING_TEST_REPORT)
        _write_valid_review(store, VALID_REVIEW_REPORT)
        _write_valid_docs(store)

        with (
            patch("devfactory.orchestrator.pipeline.create_requirements_agent") as m_req,
            patch("devfactory.orchestrator.pipeline.create_design_agent") as m_des,
            patch("devfactory.orchestrator.pipeline.create_developer_agent") as m_dev,
            patch("devfactory.orchestrator.pipeline.create_tester_agent") as m_tst,
            patch("devfactory.orchestrator.pipeline.create_reviewer_agent") as m_rev,
            patch("devfactory.orchestrator.pipeline.create_documenter_agent") as m_doc,
            patch(
                "devfactory.orchestrator.pipeline.build_traceability_matrix", return_value=([], "")
            ),
        ):
            m_req.return_value.run.return_value = _make_outcome(tokens=120)
            m_des.return_value.run.side_effect = [
                DailyQuotaExceededError(
                    "Groq daily token quota (TPD) reached",
                    limit=200000,
                    used=199800,
                    requested=1200,
                    retry_after="5m",
                    model="openai/gpt-oss-120b",
                ),
                _make_outcome(tokens=150),
            ]
            m_dev.return_value.run.return_value = _make_outcome(tokens=200)
            m_tst.return_value.run.return_value = _make_outcome(
                tokens=100, artifacts={"test_report": PASSING_TEST_REPORT}
            )
            m_rev.return_value.run.return_value = _make_outcome(tokens=80)
            m_doc.return_value.run.return_value = _make_outcome(tokens=60)

            pipeline = FactoryPipeline(
                config=PipelineConfig(
                    idea="Build API",
                    run_id=run_id,
                    model_name="openai/gpt-oss-120b",
                    auto_fallback=True,
                    use_stage_routing=False,
                ),
                store=store,
                event_logger=el,
            )
            final_state = pipeline.run()

        assert final_state.status == "completed"
        assert m_des.call_args_list[0].kwargs["model"] == "openai/gpt-oss-120b"
        assert m_des.call_args_list[1].kwargs["model"] == "openai/gpt-oss-20b"
        assert m_des.return_value.run.call_count == 2
        assert final_state.stages["requirements"].model == "openai/gpt-oss-120b"
        assert final_state.stages["design"].model == "openai/gpt-oss-20b"
        assert final_state.stages["documentation"].model == "openai/gpt-oss-20b"

        metrics_data = json.loads((store.run_dir / "metrics.json").read_text(encoding="utf-8"))
        assert metrics_data["stages"]["requirements"]["model"] == "openai/gpt-oss-120b"
        assert metrics_data["stages"]["design"]["model"] == "openai/gpt-oss-20b"

        report_md = (store.run_dir / "RUN_REPORT.md").read_text(encoding="utf-8")
        assert "openai/gpt-oss-120b" in report_md
        assert "openai/gpt-oss-20b" in report_md

        events = [
            json.loads(line)
            for line in (store.run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        fb_attempts = [e for e in events if e["event_type"] == "fallback_model_attempt"]
        fb_results = [e for e in events if e["event_type"] == "fallback_model_result"]
        assert len(fb_attempts) == 1
        assert fb_attempts[0]["details"]["from_model"] == "openai/gpt-oss-120b"
        assert fb_attempts[0]["details"]["to_model"] == "openai/gpt-oss-20b"
        assert len(fb_results) == 1
        assert fb_results[0]["details"]["success"] is True
        assert fb_results[0]["details"]["to_model"] == "openai/gpt-oss-20b"

    def test_fallback_also_hits_quota_records_duration_and_draft_artifacts(self, tmp_path):
        """If fallback model also hits quota, stage pauses with real duration, fallback events, and draft artifacts."""
        base_dir = tmp_path / "runs"
        run_id = "run_fallback_both_quota"
        store = ArtifactStore(run_id=run_id, base_dir=base_dir)
        el = EventLogger(run_id=run_id, base_dir=base_dir)

        _write_valid_requirements(store)

        def _des_side_effect(*args, **kwargs):
            # Simulate partial artifact written before TPD interrupts stage
            store.artifacts_dir.mkdir(parents=True, exist_ok=True)
            (store.artifacts_dir / "design.md").write_text("# Draft Design", encoding="utf-8")
            time.sleep(0.02)
            raise DailyQuotaExceededError(
                "Groq daily token quota (TPD) reached",
                limit=200000,
                used=199900,
                requested=1500,
                retry_after="5m",
            )

        with (
            patch("devfactory.orchestrator.pipeline.create_requirements_agent") as m_req,
            patch("devfactory.orchestrator.pipeline.create_design_agent") as m_des,
        ):
            m_req.return_value.run.return_value = _make_outcome(tokens=120, duration=0.5)
            m_des.return_value.run.side_effect = _des_side_effect

            pipeline = FactoryPipeline(
                config=PipelineConfig(
                    idea="Build API",
                    run_id=run_id,
                    model_name="openai/gpt-oss-120b",
                    auto_fallback=True,
                    use_stage_routing=False,
                ),
                store=store,
                event_logger=el,
            )
            state = pipeline.run()

        assert state.status == "paused_quota"
        assert m_des.return_value.run.call_count == 2
        des_stg = state.stages["design"]
        assert des_stg.status == "paused_quota"
        assert des_stg.duration >= 0.03
        assert des_stg.model == "openai/gpt-oss-20b"
        assert des_stg.artifact_status == "draft"
        assert "artifacts/design.md" in des_stg.draft_artifacts
        assert des_stg.gate_passed is not True

        saved_state = json.loads((store.run_dir / "state.json").read_text(encoding="utf-8"))
        assert saved_state["stages"]["design"]["artifact_status"] == "draft"
        assert "artifacts/design.md" in saved_state["stages"]["design"]["draft_artifacts"]

        metrics_data = json.loads((store.run_dir / "metrics.json").read_text(encoding="utf-8"))
        assert metrics_data["stages"]["design"]["duration"] >= 0.03
        assert metrics_data["total_duration"] > 0.5

        report_md = (store.run_dir / "RUN_REPORT.md").read_text(encoding="utf-8")
        assert "Draft (Not Passed)" in report_md
        assert (
            "| `G2` | Architecture Design & Manifest | `design` | Draft (Not Passed) |" in report_md
        )

        events = [
            json.loads(line)
            for line in (store.run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        fb_attempts = [e for e in events if e["event_type"] == "fallback_model_attempt"]
        fb_results = [e for e in events if e["event_type"] == "fallback_model_result"]
        assert len(fb_attempts) == 1
        assert len(fb_results) == 1
        assert fb_results[0]["details"]["success"] is False
        assert fb_results[0]["details"]["status"] == "paused_quota"

    def test_failed_stage_records_elapsed_duration_and_draft_artifacts(self, tmp_path):
        """A stage failing gate or exception records non-zero duration and marks produced artifacts as draft."""
        base_dir = tmp_path / "runs"
        run_id = "run_failed_draft_duration"
        store = ArtifactStore(run_id=run_id, base_dir=base_dir)
        el = EventLogger(run_id=run_id, base_dir=base_dir)

        def _req_fail(*args, **kwargs):
            store.artifacts_dir.mkdir(parents=True, exist_ok=True)
            (store.artifacts_dir / "requirements.md").write_text("# Draft Reqs", encoding="utf-8")
            time.sleep(0.02)
            return _make_outcome(tokens=45, duration=0.0)

        with patch("devfactory.orchestrator.pipeline.create_requirements_agent") as m_req:
            m_req.return_value.run.side_effect = _req_fail
            pipeline = FactoryPipeline(
                config=PipelineConfig(
                    idea="Build API",
                    run_id=run_id,
                    max_stage_retries=1,
                ),
                store=store,
                event_logger=el,
            )
            state = pipeline.run()

        assert state.status == "failed"
        req_stg = state.stages["requirements"]
        assert req_stg.duration >= 0.015
        assert state.total_duration >= 0.015
        assert req_stg.artifact_status == "draft"
        assert "artifacts/requirements.md" in req_stg.draft_artifacts
        assert req_stg.gate_passed is False

        metrics_data = json.loads((store.run_dir / "metrics.json").read_text(encoding="utf-8"))
        assert metrics_data["stages"]["requirements"]["duration"] >= 0.015
        assert metrics_data["stages"]["requirements"]["artifact_status"] == "draft"
