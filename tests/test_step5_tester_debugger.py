"""
tests/test_step5_tester_debugger.py
===================================
Tests for Step 5: Tester and Debugger agents and their feedback loop:
1. Least-privilege write boundaries: Tester cannot write to src/.
2. Least-privilege write boundaries: Debugger cannot write to tests/.
3. Dispute flow: Debugger raises a dispute, Tester reviews and resolves it.
4. Feedback loop termination: stops at max_cycles (cap).
5. Feedback loop termination: stops early as soon as all tests pass.
6. Gate G4 evaluation: verifies 0 failures and >= 70% coverage requirement.
"""

import json
from unittest.mock import MagicMock

import pytest

from config import DEFAULT_MODEL, Config
from devfactory.agents.base import AgentContext
from devfactory.agents.debugging import DebuggerAgent, create_debugger_agent
from devfactory.agents.testing import TesterAgent, create_tester_agent, run_test_debug_loop
from devfactory.artifacts.models import TestReport
from devfactory.artifacts.store import ArtifactStore
from devfactory.observability.events import EventLogger
from devfactory.orchestrator.gates import evaluate_gate_g4


@pytest.fixture
def run_env(tmp_path):
    """Sets up an isolated run environment for testing."""
    run_id = "step5_test_run"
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


class TestStep5TesterDebugger:
    """Unit tests for Tester, Debugger, feedback loop, and Gate G4."""

    def test_tester_cannot_write_src(self, run_env):
        """Verify that Tester Agent is strictly forbidden from writing to src/."""
        run_env["store"]
        cfg: Config = run_env["config"]
        tester: TesterAgent = create_tester_agent()

        # Build scoped registry for TesterAgent (writable_dirs=["tests/"])
        registry = tester.build_scoped_registry(cfg)

        # Attempt to create file in src/
        res = registry.dispatch(
            "create_file",
            filename="src/malicious_patch.py",
            content="# Unauthorized source modification\n",
            approved=True,
        )
        assert res["success"] is False
        assert "Permission denied" in res["error"]
        assert "Allowed write directories" in res["error"]
        assert "tests/" in str(res["error"])

    def test_debugger_cannot_write_tests(self, run_env):
        """Verify that Debugger Agent is strictly forbidden from writing to tests/."""
        run_env["store"]
        cfg: Config = run_env["config"]
        debugger: DebuggerAgent = create_debugger_agent()

        # Build scoped registry for DebuggerAgent (writable_dirs=["src/"])
        registry = debugger.build_scoped_registry(cfg)

        # Attempt to create/edit file in tests/
        res = registry.dispatch(
            "create_file",
            filename="tests/test_hacked.py",
            content="def test_hacked(): assert True\n",
            approved=True,
        )
        assert res["success"] is False
        assert "Permission denied" in res["error"]
        assert "Allowed write directories" in res["error"]
        assert "src/" in str(res["error"])

    def test_dispute_flow(self, run_env):
        """Verify the dispute workflow: Debugger records dispute, Tester reviews."""
        store: ArtifactStore = run_env["store"]
        cfg: Config = run_env["config"]
        debugger: DebuggerAgent = create_debugger_agent()
        tester: TesterAgent = create_tester_agent()

        # Setup test file
        tests_dir = store.project_dir / "tests"
        tests_dir.mkdir(parents=True, exist_ok=True)
        test_file = tests_dir / "test_api.py"
        test_file.write_text("def test_disputed(): assert 1 == 2\n", encoding="utf-8")

        # 1. Debugger raises a dispute
        disp = debugger.file_dispute(
            test_name="test_disputed",
            reasoning="Test expects 2 instead of 1 based on R-001 specification.",
            store=store,
        )
        assert disp["test"] == "test_disputed"
        assert disp["status"] == "pending_tester_review"

        # Check disputes.json artifact on disk
        disputes_path = store.artifacts_dir / "disputes.json"
        assert disputes_path.exists()
        recorded = json.loads(disputes_path.read_text(encoding="utf-8"))
        assert len(recorded) == 1
        assert recorded[0]["test"] == "test_disputed"

        # 2. Tester reviews and resolves the dispute
        mock_llm = MagicMock()
        mock_llm.format_tool_schema.return_value = []
        mock_llm.chat.return_value = MagicMock(
            content="Dispute accepted. Test updated.", tool_calls=[]
        )

        scoped_reg = tester.build_scoped_registry(cfg)
        reviewed = tester.review_disputed_tests(
            project_dir=store.project_dir,
            store=store,
            agent_config=cfg,
            scoped_registry=scoped_reg,
            llm_client=mock_llm,
        )
        assert len(reviewed) == 1
        assert reviewed[0]["status"] == "resolved"

    def test_loop_stops_at_cap(self, run_env):
        """Verify feedback loop executes up to max_cycles and stops at the cap if tests fail."""
        store: ArtifactStore = run_env["store"]
        cfg: Config = run_env["config"]

        # Create failing test in project tests/
        tests_dir = store.project_dir / "tests"
        tests_dir.mkdir(parents=True, exist_ok=True)
        (tests_dir / "test_broken.py").write_text(
            "def test_always_fails():\n    assert False, 'Deliberate test failure'\n",
            encoding="utf-8",
        )

        ctx = AgentContext(
            run_id=run_env["run_id"],
            task="Run test debug loop on broken tests",
            store=store,
            config=cfg,
            llm_client=MagicMock(),
            state={"generate_tests": False},
        )

        loop_result = run_test_debug_loop(ctx, max_cycles=3, min_coverage=70.0)

        # Loop must stop exactly at the cap of 3 cycles
        assert loop_result["cycles_run"] == 3
        assert loop_result["success"] is False
        assert loop_result["gate_g4"]["passed"] is False
        assert loop_result["test_report"]["failed"] >= 1

    def test_loop_stops_early_on_pass(self, run_env):
        """Verify feedback loop stops early on Cycle 1 when all tests pass."""
        store: ArtifactStore = run_env["store"]
        cfg: Config = run_env["config"]

        # Create passing module in src/ and passing test in tests/
        src_dir = store.project_dir / "src"
        src_dir.mkdir(parents=True, exist_ok=True)
        (src_dir / "math_ops.py").write_text(
            "def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8"
        )

        tests_dir = store.project_dir / "tests"
        tests_dir.mkdir(parents=True, exist_ok=True)
        (tests_dir / "test_math.py").write_text(
            "from src.math_ops import add\n\n"
            "def test_r001_addition():\n"
            '    """[R-001] Verify addition."""\n'
            "    assert add(2, 3) == 5\n",
            encoding="utf-8",
        )

        ctx = AgentContext(
            run_id=run_env["run_id"],
            task="Run test debug loop on passing tests",
            store=store,
            config=cfg,
            llm_client=MagicMock(),
            state={"generate_tests": False},
        )

        loop_result = run_test_debug_loop(ctx, max_cycles=3, min_coverage=70.0)

        # Must terminate early on cycle 1
        assert loop_result["cycles_run"] == 1
        assert loop_result["test_report"]["failed"] == 0
        assert loop_result["test_report"]["passed"] >= 1
        assert loop_result["success"] is True
        assert loop_result["gate_g4"]["passed"] is True

    def test_gate_g4_evaluations(self):
        """Verify Gate G4 requirements: 0 failures and >= 70% coverage."""
        # 1. Passes when 0 failures and coverage >= 70%
        good_report = TestReport(total=10, passed=10, failed=0, failures=[], coverage=85.0)
        res_good = evaluate_gate_g4(good_report, min_coverage=70.0)
        assert res_good.passed is True
        assert "passed" in res_good.message

        # 2. Fails when any test fails, even with high coverage
        failing_report = TestReport(
            total=10,
            passed=9,
            failed=1,
            failures=[{"test": "test_auth", "error": "AssertionError"}],
            coverage=90.0,
        )
        res_fail = evaluate_gate_g4(failing_report, min_coverage=70.0)
        assert res_fail.passed is False
        assert "1 test(s) failed" in res_fail.message

        # 3. Fails when coverage is below threshold
        low_cov_report = TestReport(total=10, passed=10, failed=0, failures=[], coverage=65.5)
        res_low_cov = evaluate_gate_g4(low_cov_report, min_coverage=70.0)
        assert res_low_cov.passed is False
        assert "below the required threshold" in res_low_cov.message

        # 4. Fails when no tests were executed (total == 0)
        empty_report = TestReport(total=0, passed=0, failed=0, failures=[], coverage=100.0)
        res_empty = evaluate_gate_g4(empty_report, min_coverage=70.0)
        assert res_empty.passed is False
        assert "No tests were executed" in res_empty.message
