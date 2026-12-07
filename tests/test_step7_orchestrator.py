"""
tests/test_step7_orchestrator.py
================================
Unit tests for Step 7: DevFactory Multi-Agent Pipeline Orchestrator:
1. Happy path: full pipeline transitions through all stages, generates state.json & traceability matrix.
2. Gate failure stops pipeline cleanly with informative failure report.
3. Resume works: continues from last completed stage without re-running earlier stages.
4. Budget stop: stops cleanly when global token budget is exceeded.
5. Human approval gate: rejection stops pipeline cleanly and records decision in state/events.
6. Traceability matrix: verifies requirement -> module -> source -> test -> result mapping.
"""

import json
from unittest.mock import MagicMock

import pytest

from config import DEFAULT_MODEL, Config
from devfactory.artifacts.store import ArtifactStore
from devfactory.observability.events import EventLogger
from devfactory.orchestrator import (
    FactoryPipeline,
    PipelineConfig,
    PipelineState,
    build_traceability_matrix,
)


@pytest.fixture
def run_env(tmp_path):
    """Sets up an isolated run environment for testing."""
    run_id = "step7_test_run"
    store = ArtifactStore(run_id=run_id, base_dir=tmp_path / "runs")
    event_logger = EventLogger(run_id=run_id, base_dir=tmp_path / "runs")
    cfg = Config(
        groq_api_key="gsk_mock_valid_key",
        model_name=DEFAULT_MODEL,
        max_iterations=5,
        execution_timeout_seconds=5,
        require_user_approval=False,
        workspace_dir=store.project_dir,
        project_root=tmp_path,
        max_tool_output_chars=4000,
        max_history_messages=15,
    )
    return {
        "run_id": run_id,
        "store": store,
        "event_logger": event_logger,
        "config": cfg,
        "tmp_path": tmp_path,
    }


class TestFactoryPipeline:
    """Tests covering multi-agent orchestration, state persistence, resume, and gates."""

    def test_pipeline_happy_path_mocked(self, run_env):
        """Verify full pipeline runs through all stages, persists state.json, and builds traceability."""
        store: ArtifactStore = run_env["store"]
        event_logger: EventLogger = run_env["event_logger"]
        app_cfg: Config = run_env["config"]

        p_cfg = PipelineConfig(
            idea="Build a task tracking CLI",
            run_id=run_env["run_id"],
            approve_stages=False,
            global_max_tokens=100000,
        )

        pipeline = FactoryPipeline(
            config=p_cfg, store=store, event_logger=event_logger, app_config=app_cfg
        )

        # Mock each stage execution to simulate clean agent completions
        pipeline._run_requirements_stage = MagicMock(return_value=(True, None))
        pipeline._run_design_stage = MagicMock(return_value=(True, None))
        pipeline._run_development_stage = MagicMock(return_value=(True, None))
        pipeline._run_testing_stage = MagicMock(return_value=(True, None))
        pipeline._run_debugging_stage = MagicMock(return_value=(True, None))
        pipeline._run_review_stage = MagicMock(return_value=(True, None))
        pipeline._run_documentation_stage = MagicMock(return_value=(True, None))

        final_state = pipeline.run()

        # Check final pipeline status
        assert final_state.status == "completed"

        # Check state.json persisted on disk
        state_file = store.run_dir / "state.json"
        assert state_file.exists()
        saved_data = json.loads(state_file.read_text(encoding="utf-8"))
        assert saved_data["status"] == "completed"
        assert saved_data["run_id"] == run_env["run_id"]

        # Check traceability matrix artifacts created
        assert (store.artifacts_dir / "traceability.json").exists()
        assert (store.artifacts_dir / "traceability.md").exists()

    def test_gate_failure_stops_pipeline(self, run_env):
        """Verify that a gate failure halts the pipeline with an explicit failure report."""
        store: ArtifactStore = run_env["store"]
        event_logger: EventLogger = run_env["event_logger"]
        app_cfg: Config = run_env["config"]

        p_cfg = PipelineConfig(idea="Build a weather dashboard", run_id=run_env["run_id"])
        pipeline = FactoryPipeline(
            config=p_cfg, store=store, event_logger=event_logger, app_config=app_cfg
        )

        pipeline._run_requirements_stage = MagicMock(return_value=(True, None))
        # Design stage fails Gate G2
        pipeline._run_design_stage = MagicMock(
            return_value=(False, "Gate G2 failed: manifest missing endpoints.")
        )
        pipeline._run_development_stage = MagicMock(return_value=(True, None))

        final_state = pipeline.run()

        assert final_state.status == "failed"
        assert final_state.current_stage == "design"
        assert "Gate G2 failed" in final_state.stop_reason
        assert final_state.stages["design"].status == "failed"
        # Development was not run
        assert final_state.stages["development"].status == "pending"

    def test_pipeline_resume_works(self, run_env):
        """Verify --resume continues from the last completed stage without re-running completed ones."""
        store: ArtifactStore = run_env["store"]
        event_logger: EventLogger = run_env["event_logger"]
        app_cfg: Config = run_env["config"]

        # Pre-seed state.json with requirements and design completed
        pre_state = PipelineState(run_id=run_env["run_id"], idea="Build a notes app")
        pre_state.mark_stage_completed(
            "requirements", tokens=1000, iterations=2, duration=1.5, gate_passed=True
        )
        pre_state.mark_stage_completed(
            "design", tokens=1500, iterations=2, duration=2.0, gate_passed=True
        )
        pre_state.save(store)

        p_cfg = PipelineConfig(idea="Build a notes app", run_id=run_env["run_id"], resume=True)
        pipeline = FactoryPipeline(
            config=p_cfg, store=store, event_logger=event_logger, app_config=app_cfg
        )

        pipeline._run_requirements_stage = MagicMock(return_value=(True, None))
        pipeline._run_design_stage = MagicMock(return_value=(True, None))
        pipeline._run_development_stage = MagicMock(return_value=(True, None))
        pipeline._run_testing_stage = MagicMock(return_value=(True, None))
        pipeline._run_debugging_stage = MagicMock(return_value=(True, None))
        pipeline._run_review_stage = MagicMock(return_value=(True, None))
        pipeline._run_documentation_stage = MagicMock(return_value=(True, None))

        final_state = pipeline.run()

        # Requirements and design should NOT have been executed again
        pipeline._run_requirements_stage.assert_not_called()
        pipeline._run_design_stage.assert_not_called()
        # Later stages should have been executed
        pipeline._run_development_stage.assert_called_once()
        assert final_state.status == "completed"

    def test_pipeline_budget_stop(self, run_env):
        """Verify pipeline stops cleanly when global token budget is exceeded."""
        store: ArtifactStore = run_env["store"]
        event_logger: EventLogger = run_env["event_logger"]
        app_cfg: Config = run_env["config"]

        # Budget is 2000 tokens
        p_cfg = PipelineConfig(
            idea="Build an expense tracker", run_id=run_env["run_id"], global_max_tokens=2000
        )
        pipeline = FactoryPipeline(
            config=p_cfg, store=store, event_logger=event_logger, app_config=app_cfg
        )

        def mock_req():
            # Exceed the budget in stage 1
            pipeline.state.total_tokens = 2500
            pipeline.state.mark_stage_completed(
                "requirements", tokens=2500, iterations=3, duration=1.0, gate_passed=True
            )
            return True, None

        pipeline._run_requirements_stage = mock_req
        pipeline._run_design_stage = MagicMock(return_value=(True, None))

        final_state = pipeline.run()

        assert final_state.status == "stopped_budget"
        assert "Global token budget exceeded" in final_state.stop_reason
        # Design was never executed
        pipeline._run_design_stage.assert_not_called()

    def test_approval_reject_stops(self, run_env):
        """Verify human approval gate rejection halts the pipeline cleanly."""
        store: ArtifactStore = run_env["store"]
        event_logger: EventLogger = run_env["event_logger"]
        app_cfg: Config = run_env["config"]

        # Rejection callback on requirements stage
        def reject_callback(stage_name: str, summary: str) -> str:
            if stage_name == "requirements":
                return "reject"
            return "accept"

        p_cfg = PipelineConfig(
            idea="Build an inventory system",
            run_id=run_env["run_id"],
            approve_stages=True,
            approval_callback=reject_callback,
        )
        pipeline = FactoryPipeline(
            config=p_cfg, store=store, event_logger=event_logger, app_config=app_cfg
        )

        pipeline._run_requirements_stage = MagicMock(return_value=(True, None))
        pipeline._run_design_stage = MagicMock(return_value=(True, None))

        final_state = pipeline.run()

        assert final_state.status == "stopped_approval"
        assert "rejected at human approval gate" in final_state.stop_reason
        pipeline._run_design_stage.assert_not_called()

    def test_traceability_matrix_generation(self, run_env):
        """Verify traceability matrix correctly links requirements, modules, tests, and outcomes."""
        store: ArtifactStore = run_env["store"]

        # Setup sample requirements
        store.save_json(
            "requirements.json",
            {
                "requirements": [
                    {"id": "R-001", "title": "Add Book", "priority": "P0"},
                    {"id": "R-002", "title": "Loan Book", "priority": "P0"},
                ]
            },
        )

        # Setup sample manifest
        store.save_json(
            "manifest.json",
            {
                "requirement_map": {
                    "R-001": ["src/models.py", "src/db.py"],
                    "R-002": ["src/loans.py"],
                }
            },
        )

        # Setup sample test report with 1 passing, 1 failure
        store.save_json(
            "test_report.json",
            {
                "total": 2,
                "passed": 1,
                "failed": 1,
                "failures": [
                    {"test": "tests/test_loans.py::test_r002_loan", "error": "AssertionError"}
                ],
            },
        )

        # Create dummy test files
        tests_dir = store.project_dir / "tests"
        tests_dir.mkdir(parents=True, exist_ok=True)
        (tests_dir / "test_books.py").write_text("def test_r001_add(): pass\n", encoding="utf-8")
        (tests_dir / "test_loans.py").write_text("def test_r002_loan(): pass\n", encoding="utf-8")

        matrix, md_table = build_traceability_matrix(store)

        assert len(matrix) == 2
        entry_r001 = next(m for m in matrix if m["requirement_id"] == "R-001")
        entry_r002 = next(m for m in matrix if m["requirement_id"] == "R-002")

        assert entry_r001["status"] == "PASSED"
        assert entry_r002["status"] == "FAILED"
        assert "R-001" in md_table
        assert "R-002" in md_table
        assert "| Requirement ID | Title |" in md_table
