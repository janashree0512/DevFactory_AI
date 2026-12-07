"""
tests/test_step13_reporting_honest.py
=====================================
Step 13 honest-reporting test suite (all tests use mocked LLM):
1. Traceability strict R-ID mapping & title-keyword mismatch rejection/warnings
   (reproducing the test_r005_search_books vs "Delete Book" bug).
2. One source of truth between state.json and observability/metrics.py (metrics.json):
   no pseudo-stages, each stage records prompt_tokens, completion_tokens, tool_calls,
   and real duration; state.json totals strictly equal metrics.json totals.
3. Developer token/duration accounting (never 84,654 tokens in 0.00s; partial failure
   also preserves spent tokens and duration).
"""

import json
import time
import warnings
from unittest.mock import MagicMock, patch

import pytest

from agent.llm_client import LLMResponse, ToolCallRequest
from config import DEFAULT_MODEL, Config
from devfactory.agents.base import AgentContext
from devfactory.agents.coding import create_developer_agent
from devfactory.artifacts.store import ArtifactStore
from devfactory.observability.events import EventLogger
from devfactory.observability.metrics import collect_run_metrics, save_run_metrics
from devfactory.observability.redaction import REDACTED_PLACEHOLDER, redact_secrets, sanitize_data
from devfactory.observability.report import generate_run_report
from devfactory.orchestrator.pipeline import FactoryPipeline, PipelineConfig
from devfactory.orchestrator.state import STAGES
from devfactory.orchestrator.traceability import build_traceability_matrix


@pytest.fixture
def isolated_env(tmp_path):
    """Create an isolated run directory, ArtifactStore, EventLogger, and Config."""
    run_id = "step13_honest_reporting_run"
    base_dir = tmp_path / "runs"
    store = ArtifactStore(run_id=run_id, base_dir=base_dir)
    store.artifacts_dir.mkdir(parents=True, exist_ok=True)
    store.project_dir.mkdir(parents=True, exist_ok=True)
    el = EventLogger(run_id=run_id, base_dir=base_dir)
    cfg = Config(
        groq_api_key="gsk_mock_valid_key_1234567890abcdef1234567890",
        model_name=DEFAULT_MODEL,
        max_iterations=8,
        execution_timeout_seconds=10,
        require_user_approval=False,
        workspace_dir=store.project_dir,
        project_root=tmp_path,
        max_tool_output_chars=8000,
        max_history_messages=15,
    )
    return {
        "run_id": run_id,
        "base_dir": base_dir,
        "store": store,
        "event_logger": el,
        "config": cfg,
        "tmp_path": tmp_path,
    }


# ===========================================================================
# 1. Honest Traceability Tests
# ===========================================================================


class TestHonestTraceability:
    """Verify strict explicit R-ID mapping, no fallbacks, UNTESTED status, and keyword check."""

    def test_no_fallback_to_first_file_or_convention(self, isolated_env):
        """Missing tests must stay UNTESTED even when tests pass overall or test_r_002.py exists."""
        store: ArtifactStore = isolated_env["store"]
        store.save_json(
            "requirements.json",
            {
                "requirements": [
                    {
                        "id": "R-001",
                        "title": "Add Book",
                        "description": "Add a book",
                        "priority": "P0",
                    },
                    {
                        "id": "R-002",
                        "title": "Delete Book",
                        "description": "Delete a book",
                        "priority": "P1",
                    },
                    {
                        "id": "R-003",
                        "title": "Export Report",
                        "description": "Export CSV",
                        "priority": "P2",
                    },
                ]
            },
        )
        store.save_json(
            "manifest.json",
            {
                "requirement_map": {
                    "R-001": ["src/books.py"],
                    "R-002": ["src/books.py"],
                    "R-003": ["src/report.py"],
                }
            },
        )
        store.save_json(
            "test_report.json",
            {
                "total": 2,
                "passed": 2,
                "failed": 0,
                "failures": [],
            },
        )

        tests_dir = store.project_dir / "tests"
        tests_dir.mkdir(parents=True, exist_ok=True)
        # File mentions R-001..R-003 in module docstring ONLY, and test_unrelated has no ID
        (tests_dir / "test_api.py").write_text(
            '"""Tests for R-001, R-002, R-003."""\n\n'
            "def test_add_book():\n"
            '    """Verify adding a book without mentioning any R-ID."""\n'
            "    assert True\n",
            encoding="utf-8",
        )
        # Convention-named file exists for R-002, but contains no R-002 in test name/docstring
        (tests_dir / "test_r_002.py").write_text(
            "def test_something_else():\n    assert True\n",
            encoding="utf-8",
        )

        matrix, _ = build_traceability_matrix(store)
        by_id = {m["requirement_id"]: m for m in matrix}

        for rid in ("R-001", "R-002", "R-003"):
            assert by_id[rid]["tests"] == [], f"{rid} must not use file/convention fallback"
            assert by_id[rid]["status"] == "UNTESTED", (
                f"{rid} without explicit ID test must never be PASSED"
            )

    def test_explicit_docstring_id_maps_correctly_and_prefix_does_not_collide(self, isolated_env):
        """[R-001] in docstring maps test_add_book; R-001 must NOT match test_r0010_other."""
        store: ArtifactStore = isolated_env["store"]
        store.save_json(
            "requirements.json",
            {
                "requirements": [
                    {
                        "id": "R-001",
                        "title": "Add Book",
                        "description": "Create book",
                        "priority": "P0",
                    },
                    {
                        "id": "R-010",
                        "title": "Search Books",
                        "description": "Search catalog",
                        "priority": "P1",
                    },
                ]
            },
        )
        store.save_json(
            "manifest.json",
            {"requirement_map": {"R-001": ["src/books.py"], "R-010": ["src/books.py"]}},
        )
        store.save_json("test_report.json", {"total": 2, "passed": 2, "failed": 0, "failures": []})

        tests_dir = store.project_dir / "tests"
        tests_dir.mkdir(parents=True, exist_ok=True)
        (tests_dir / "test_books.py").write_text(
            "def test_add_book():\n"
            '    """[R-001] Create a new book record."""\n'
            "    assert True\n\n"
            "def test_r0010_search():\n"
            "    assert True\n",
            encoding="utf-8",
        )

        matrix, _ = build_traceability_matrix(store)
        by_id = {m["requirement_id"]: m for m in matrix}

        assert by_id["R-001"]["tests"] == ["tests/test_books.py::test_add_book"]
        assert by_id["R-001"]["status"] == "PASSED"
        assert by_id["R-010"]["tests"] == []
        assert by_id["R-010"]["status"] == "UNTESTED"

    def test_reproduces_r005_search_books_not_attributed_to_delete_book(self, isolated_env, caplog):
        """
        Reproduces the run_library_api bug:
        test_r005_search_books must NOT be attributed to R-005 ("Delete Book")
        if R-005's text does not match, and must emit a title-keyword mismatch warning.
        """
        store: ArtifactStore = isolated_env["store"]
        store.save_json(
            "requirements.json",
            {
                "requirements": [
                    {
                        "id": "R-005",
                        "title": "Delete Book",
                        "description": "Remove a book from the catalog.",
                        "priority": "P1",
                        "acceptance_criteria": [
                            "Given an existing book ID When DELETE /api/v1/books/{id} is called Then 204 is returned."
                        ],
                    }
                ]
            },
        )
        store.save_json("manifest.json", {"requirement_map": {"R-005": ["src/routers_books.py"]}})
        store.save_json(
            "test_report.json",
            {
                "total": 1,
                "passed": 1,
                "failed": 0,
                "failures": [],
            },
        )

        tests_dir = store.project_dir / "tests"
        tests_dir.mkdir(parents=True, exist_ok=True)
        (tests_dir / "test_api.py").write_text(
            "def test_r005_search_books():\n"
            '    """[R-005] Verify searching books by title or author query."""\n'
            "    assert True\n",
            encoding="utf-8",
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with caplog.at_level("WARNING"):
                matrix, md_table = build_traceability_matrix(store)

        assert len(matrix) == 1
        entry = matrix[0]
        assert entry["requirement_id"] == "R-005"
        assert entry["title"] == "Delete Book"
        assert entry["tests"] == []
        assert entry["status"] == "UNTESTED"
        assert entry["warnings"], "Expected keyword mismatch warning on entry"
        assert any("Keyword mismatch" in str(w.message) for w in caught)
        assert any("Keyword mismatch" in rec.message for rec in caplog.records)
        assert "UNTESTED" in md_table
        assert "test_r005_search_books" not in md_table.split("UNTESTED")[0].split("| R-005 |")[1]

    def test_title_keyword_warning_when_test_name_has_no_title_keyword(self, isolated_env):
        """A test named test_r001() with [R-001] docstring shares no keyword with 'Add Book' -> warn."""
        store: ArtifactStore = isolated_env["store"]
        store.save_json(
            "requirements.json",
            {
                "requirements": [
                    {
                        "id": "R-001",
                        "title": "Add Book",
                        "description": "Add a book",
                        "priority": "P0",
                    }
                ]
            },
        )
        store.save_json("manifest.json", {"requirement_map": {"R-001": ["src/books.py"]}})
        store.save_json("test_report.json", {"total": 1, "passed": 1, "failed": 0, "failures": []})

        tests_dir = store.project_dir / "tests"
        tests_dir.mkdir(parents=True, exist_ok=True)
        (tests_dir / "test_books.py").write_text(
            'def test_r001():\n    """[R-001]"""\n    assert True\n',
            encoding="utf-8",
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            matrix, _ = build_traceability_matrix(store)

        assert matrix[0]["tests"] == ["tests/test_books.py::test_r001"]
        assert matrix[0]["status"] == "PASSED"
        assert len(matrix[0]["warnings"]) == 1
        assert any("shares no keyword" in str(w.message) for w in caught)

    def test_cross_requirement_mislabeled_test_rejected(self, isolated_env):
        """
        If R-009 ('Return Book (Close Loan)') has test_r009_checkout_book while R-008 is
        'Checkout Book (Create Loan)', the mislabeled test must NOT be attributed to R-009.
        """
        store: ArtifactStore = isolated_env["store"]
        store.save_json(
            "requirements.json",
            {
                "requirements": [
                    {
                        "id": "R-008",
                        "title": "Checkout Book (Create Loan)",
                        "description": "Create loan",
                        "priority": "P0",
                    },
                    {
                        "id": "R-009",
                        "title": "Return Book (Close Loan)",
                        "description": "Mark loan returned",
                        "priority": "P0",
                    },
                ]
            },
        )
        store.save_json(
            "manifest.json",
            {"requirement_map": {"R-008": ["src/loans.py"], "R-009": ["src/loans.py"]}},
        )
        store.save_json("test_report.json", {"total": 2, "passed": 2, "failed": 0, "failures": []})

        tests_dir = store.project_dir / "tests"
        tests_dir.mkdir(parents=True, exist_ok=True)
        (tests_dir / "test_api.py").write_text(
            "def test_r008_checkout_book():\n"
            '    """[R-008] Checkout book."""\n'
            "    assert True\n\n"
            "def test_r009_checkout_book():\n"
            '    """[R-009] Verify checking out a book creates a loan record."""\n'
            "    assert True\n",
            encoding="utf-8",
        )

        matrix, _ = build_traceability_matrix(store)
        by_id = {m["requirement_id"]: m for m in matrix}

        assert by_id["R-008"]["status"] == "PASSED"
        assert by_id["R-009"]["tests"] == []
        assert by_id["R-009"]["status"] == "UNTESTED"
        assert by_id["R-009"]["warnings"]


# ===========================================================================
# 2. One Source of Truth: state.json == metrics.json (Mocked LLM End-to-End)
# ===========================================================================


class TestStateAndMetricsSingleSourceOfTruth:
    """Verify state.json and metrics.json have canonical stages only and identical totals."""

    def test_end_to_end_pipeline_mocked_llm_state_equals_metrics(self, isolated_env):
        store: ArtifactStore = isolated_env["store"]
        el: EventLogger = isolated_env["event_logger"]
        app_cfg: Config = isolated_env["config"]
        run_id: str = isolated_env["run_id"]

        req_payload = {
            "project_name": "Mini Calc",
            "summary": "Simple calculator module.",
            "requirements": [
                {
                    "id": "R-001",
                    "title": "Add Numbers",
                    "description": "Add two integers.",
                    "priority": "P0",
                    "acceptance_criteria": ["Given 2 and 3 When add(2, 3) is called Then return 5"],
                }
            ],
            "non_functional_requirements": [],
            "assumptions": ["Pure Python 3"],
        }
        manifest_payload = {
            "modules": ["calc"],
            "files": ["src/calc.py", "tests/test_calc.py"],
            "endpoints": [],
            "data_models": [],
            "requirement_map": {"R-001": ["src/calc.py"]},
            "architecture_notes": "Single module calculator.",
        }
        calc_code = (
            '"""Calculator module."""\n\n\n'
            "def add(a: int, b: int) -> int:\n"
            '    """Add two integers."""\n'
            "    return a + b\n"
        )
        test_code = (
            "from src.calc import add\n\n\n"
            "def test_r001_add_numbers():\n"
            '    """[R-001] Verify add_numbers returns sum."""\n'
            "    assert add(2, 3) == 5\n"
        )

        mock_llm = MagicMock()
        mock_llm.format_tool_schema.return_value = []

        def mocked_chat(messages, tools=None, temperature=0.2):
            sys_msg = str(messages[0].get("content", ""))
            user_msg = str(messages[1].get("content", "")) if len(messages) > 1 else ""
            # Check if a tool result already ran in this agent loop
            has_tool_result = any(m.get("role") == "tool" for m in messages)

            if "Requirements Analyst" in sys_msg or "Produce requirements" in user_msg:
                if not has_tool_result:
                    return LLMResponse(
                        content=None,
                        tool_calls=[
                            ToolCallRequest(
                                id="tc_req",
                                tool_name="create_file",
                                arguments={
                                    "filename": "artifacts/requirements.json",
                                    "content": json.dumps(req_payload),
                                    "overwrite": True,
                                },
                            )
                        ],
                        prompt_tokens=120,
                        completion_tokens=40,
                        total_tokens=160,
                    )
                return LLMResponse(
                    content=json.dumps(req_payload),
                    tool_calls=[],
                    prompt_tokens=80,
                    completion_tokens=30,
                    total_tokens=110,
                )

            if "Architect" in sys_msg or "Create technical design" in user_msg:
                if not has_tool_result:
                    return LLMResponse(
                        content=None,
                        tool_calls=[
                            ToolCallRequest(
                                id="tc_des",
                                tool_name="create_file",
                                arguments={
                                    "filename": "artifacts/manifest.json",
                                    "content": json.dumps(manifest_payload),
                                    "overwrite": True,
                                },
                            )
                        ],
                        prompt_tokens=140,
                        completion_tokens=50,
                        total_tokens=190,
                    )
                return LLMResponse(
                    content=json.dumps(manifest_payload),
                    tool_calls=[],
                    prompt_tokens=90,
                    completion_tokens=35,
                    total_tokens=125,
                )

            if "Author comprehensive pytest" in user_msg:
                if not has_tool_result:
                    return LLMResponse(
                        content=None,
                        tool_calls=[
                            ToolCallRequest(
                                id="tc_tst",
                                tool_name="create_file",
                                arguments={
                                    "filename": "tests/test_calc.py",
                                    "content": test_code,
                                    "overwrite": True,
                                },
                            )
                        ],
                        prompt_tokens=150,
                        completion_tokens=55,
                        total_tokens=205,
                    )
                return LLMResponse(
                    content="Created tests/test_calc.py.",
                    tool_calls=[],
                    prompt_tokens=70,
                    completion_tokens=15,
                    total_tokens=85,
                )

            if "Target File: src/calc.py" in user_msg:
                if not has_tool_result:
                    return LLMResponse(
                        content=None,
                        tool_calls=[
                            ToolCallRequest(
                                id="tc_dev",
                                tool_name="create_file",
                                arguments={
                                    "filename": "src/calc.py",
                                    "content": calc_code,
                                    "overwrite": True,
                                },
                            )
                        ],
                        prompt_tokens=200,
                        completion_tokens=60,
                        total_tokens=260,
                    )
                return LLMResponse(
                    content="Created src/calc.py.",
                    tool_calls=[],
                    prompt_tokens=100,
                    completion_tokens=20,
                    total_tokens=120,
                )

            return LLMResponse(
                content="Done.",
                tool_calls=[],
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
            )

        mock_llm.chat.side_effect = mocked_chat

        p_cfg = PipelineConfig(
            idea="Build a simple calculator",
            run_id=run_id,
            approve_stages=False,
            global_max_tokens=500_000,
            max_stage_retries=1,
        )
        pipeline = FactoryPipeline(
            config=p_cfg,
            store=store,
            event_logger=el,
            llm_client=mock_llm,
            app_config=app_cfg,
        )
        # Note: Mock ruff in evaluate_gate_g3 if ruff isn't on PATH in some CI, or let real ruff run;
        # real ruff is installed in this env, so let real G1..G6 run end-to-end!
        final_state = pipeline.run()
        assert final_state.status == "completed"

        state_data = json.loads((store.run_dir / "state.json").read_text(encoding="utf-8"))
        metrics_data = json.loads((store.run_dir / "metrics.json").read_text(encoding="utf-8"))

        # 1. No pseudo-stages anywhere (only the 7 canonical STAGES)
        assert tuple(state_data["stages"].keys()) == STAGES
        assert tuple(metrics_data["stages"].keys()) == STAGES
        for forbidden in ("orchestrator", "coding", "testing_debugging"):
            assert forbidden not in state_data["stages"]
            assert forbidden not in metrics_data["stages"]
            assert forbidden not in metrics_data["agents"]

        # 2. Numeric tokens were NOT redacted by redaction.py
        assert isinstance(metrics_data["total_prompt_tokens"], int)
        assert isinstance(metrics_data["total_completion_tokens"], int)
        assert isinstance(metrics_data["total_tokens"], int)
        assert metrics_data["total_tokens"] > 0

        # 3. Every active LLM stage recorded prompt_tokens, completion_tokens, tool_calls, duration > 0
        for active_stg in ("requirements", "design", "development", "testing"):
            ss = state_data["stages"][active_stg]
            ms = metrics_data["stages"][active_stg]
            assert ss["prompt_tokens"] > 0
            assert ss["completion_tokens"] > 0
            assert ss["tokens"] == ss["prompt_tokens"] + ss["completion_tokens"]
            assert ss["tool_calls"] >= 1
            assert ss["duration"] > 0.0
            assert ms["prompt_tokens"] == ss["prompt_tokens"]
            assert ms["completion_tokens"] == ss["completion_tokens"]
            assert ms["total_tokens"] == ss["tokens"]
            assert ms["tool_calls"] == ss["tool_calls"]
            assert ms["duration"] == ss["duration"]

        # 4. state.json totals STRICTLY EQUAL metrics.json totals
        assert state_data["total_prompt_tokens"] == metrics_data["total_prompt_tokens"]
        assert state_data["total_completion_tokens"] == metrics_data["total_completion_tokens"]
        assert state_data["total_tokens"] == metrics_data["total_tokens"]
        assert state_data["total_tool_calls"] == metrics_data["total_tool_calls"]
        assert state_data["total_iterations"] == metrics_data["total_iterations"]
        assert state_data["total_correction_attempts"] == metrics_data["total_correction_attempts"]
        assert state_data["total_duration"] == metrics_data["total_duration"]

        # 5. Traceability matrix generated honestly
        trace_data = json.loads(
            (store.artifacts_dir / "traceability.json").read_text(encoding="utf-8")
        )
        assert trace_data[0]["requirement_id"] == "R-001"
        assert trace_data[0]["status"] == "PASSED"
        assert trace_data[0]["tests"] == ["tests/test_calc.py::test_r001_add_numbers"]

    def test_pseudo_stages_and_pending_states_stripped_from_legacy_runs(self, isolated_env):
        """collect_run_metrics strips orchestrator, coding, and testing_debugging pseudo-stages."""
        store: ArtifactStore = isolated_env["store"]
        el: EventLogger = isolated_env["event_logger"]
        run_id: str = isolated_env["run_id"]

        el.log(stage="orchestrator", agent="orchestrator", event_type="pipeline_start", details={})
        el.log(
            stage="coding",
            agent="DeveloperAgent",
            event_type="file_finish",
            details={"tokens": 84654},
        )
        el.log(
            stage="testing",
            agent="tester",
            event_type="test_run_complete",
            details={"total": 1, "passed": 1},
        )

        legacy_state = {
            "run_id": run_id,
            "idea": "Legacy run",
            "status": "completed",
            "total_prompt_tokens": 100,
            "total_completion_tokens": 50,
            "total_tokens": 150,
            "total_iterations": 2,
            "total_correction_attempts": 0,
            "total_tool_calls": 1,
            "total_duration": 1.25,
            "stages": {
                "requirements": {
                    "name": "requirements",
                    "status": "completed",
                    "attempts": 1,
                    "prompt_tokens": 100,
                    "completion_tokens": 50,
                    "tokens": 150,
                    "iterations": 2,
                    "correction_attempts": 0,
                    "tool_calls": 1,
                    "tool_calls_by_tool": {"create_file": 1},
                    "duration": 1.25,
                },
                "testing_debugging": {
                    "name": "testing_debugging",
                    "status": "completed",
                    "tokens": 999,
                    "duration": 5.0,
                },
            },
        }
        (store.run_dir / "state.json").write_text(json.dumps(legacy_state), encoding="utf-8")

        metrics = collect_run_metrics(run_id, store=store)
        saved_path = save_run_metrics(metrics, store=store)
        metrics_json = json.loads(saved_path.read_text(encoding="utf-8"))

        assert tuple(metrics_json["stages"].keys()) == STAGES
        assert "orchestrator" not in metrics_json["stages"]
        assert "coding" not in metrics_json["stages"]
        assert "testing_debugging" not in metrics_json["stages"]
        assert metrics_json["total_tokens"] == legacy_state["total_tokens"]
        assert metrics_json["total_prompt_tokens"] == legacy_state["total_prompt_tokens"]
        assert metrics_json["total_completion_tokens"] == legacy_state["total_completion_tokens"]
        assert metrics_json["total_tool_calls"] == legacy_state["total_tool_calls"]
        assert metrics_json["total_duration"] == legacy_state["total_duration"]

        report_md = generate_run_report(run_id, store=store)
        assert "| `coding` |" not in report_md
        assert "| `orchestrator` |" not in report_md

    def test_debugging_loop_keeps_state_and_metrics_equal(self, isolated_env):
        """When debugging invokes TesterAgent, all tokens/tool_calls/duration stay in debugging and totals match."""
        store: ArtifactStore = isolated_env["store"]
        el: EventLogger = isolated_env["event_logger"]
        app_cfg: Config = isolated_env["config"]
        run_id: str = isolated_env["run_id"]

        (store.artifacts_dir / "requirements.json").write_text(
            json.dumps(
                {
                    "project_name": "Debug Sync",
                    "summary": "Test",
                    "requirements": [
                        {
                            "id": "R-001",
                            "title": "Add Item",
                            "description": "Add",
                            "priority": "P0",
                            "acceptance_criteria": ["Given x When y Then z"],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        (store.artifacts_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "modules": ["app"],
                    "files": ["src/app.py"],
                    "requirement_map": {"R-001": ["src/app.py"]},
                }
            ),
            encoding="utf-8",
        )
        (store.project_dir / "src").mkdir(parents=True, exist_ok=True)
        (store.project_dir / "src" / "app.py").write_text(
            '"""App."""\n\n\ndef ok() -> int:\n    """Return 1."""\n    return 1\n',
            encoding="utf-8",
        )
        (store.project_dir / "tests").mkdir(parents=True, exist_ok=True)
        (store.project_dir / "tests" / "test_app.py").write_text(
            "def test_r001_add_item():\n    assert True\n", encoding="utf-8"
        )

        from devfactory.artifacts.models import AgentOutcome

        failing_rep = {
            "total": 1,
            "passed": 0,
            "failed": 1,
            "failures": [{"test": "t1", "error": "fail"}],
            "coverage": 50.0,
        }
        passing_rep = {"total": 1, "passed": 1, "failed": 0, "failures": [], "coverage": 90.0}

        with (
            patch("devfactory.orchestrator.pipeline.create_requirements_agent") as mr,
            patch("devfactory.orchestrator.pipeline.create_design_agent") as md,
            patch("devfactory.orchestrator.pipeline.create_developer_agent") as mdev,
            patch("devfactory.orchestrator.pipeline.create_tester_agent") as mtst,
            patch("devfactory.orchestrator.pipeline.create_debugger_agent") as mdbg,
        ):
            mr.return_value.run.return_value = AgentOutcome(
                success=True,
                tokens=100,
                prompt_tokens=70,
                completion_tokens=30,
                iterations=1,
                tool_calls=1,
                duration=0.1,
            )
            md.return_value.run.return_value = AgentOutcome(
                success=True,
                tokens=120,
                prompt_tokens=80,
                completion_tokens=40,
                iterations=1,
                tool_calls=1,
                duration=0.2,
            )
            mdev.return_value.run.return_value = AgentOutcome(
                success=True,
                tokens=300,
                prompt_tokens=200,
                completion_tokens=100,
                iterations=2,
                tool_calls=2,
                duration=0.5,
            )
            mtst.return_value.run.side_effect = [
                # Initial testing run fails G4 -> feeds Tester once -> still fails -> Debugger loop fixes & retests
                AgentOutcome(
                    success=False,
                    tokens=50,
                    prompt_tokens=35,
                    completion_tokens=15,
                    iterations=1,
                    tool_calls=1,
                    duration=0.15,
                    artifacts={"test_report": failing_rep},
                ),
                AgentOutcome(
                    success=False,
                    tokens=40,
                    prompt_tokens=25,
                    completion_tokens=15,
                    iterations=1,
                    tool_calls=1,
                    duration=0.15,
                    artifacts={"test_report": failing_rep},
                ),
                AgentOutcome(
                    success=True,
                    tokens=40,
                    prompt_tokens=30,
                    completion_tokens=10,
                    iterations=1,
                    tool_calls=1,
                    duration=0.15,
                    artifacts={"test_report": passing_rep},
                ),
            ]
            mdbg.return_value.run.return_value = AgentOutcome(
                success=True,
                tokens=150,
                prompt_tokens=100,
                completion_tokens=50,
                iterations=1,
                tool_calls=2,
                duration=0.4,
            )

            pipeline = FactoryPipeline(
                config=PipelineConfig(idea="Debug sync", run_id=run_id, max_stage_retries=1),
                store=store,
                event_logger=el,
                llm_client=None,
                app_config=app_cfg,
            )
            final_state = pipeline.run()

        assert final_state.status == "completed"
        state_data = json.loads((store.run_dir / "state.json").read_text(encoding="utf-8"))
        metrics_data = json.loads((store.run_dir / "metrics.json").read_text(encoding="utf-8"))

        # Debugging absorbed dbg(150) + retest(40) = 190 tokens, testing stayed 90
        assert state_data["stages"]["testing"]["tokens"] == 90
        assert state_data["stages"]["debugging"]["tokens"] == 190
        assert state_data["stages"]["debugging"]["tool_calls"] == 3
        assert state_data["total_prompt_tokens"] == metrics_data["total_prompt_tokens"] == 540
        assert (
            state_data["total_completion_tokens"] == metrics_data["total_completion_tokens"] == 260
        )
        assert state_data["total_tokens"] == metrics_data["total_tokens"] == 800
        assert state_data["total_tool_calls"] == metrics_data["total_tool_calls"] == 9
        assert state_data["total_duration"] == metrics_data["total_duration"]
        assert tuple(metrics_data["stages"].keys()) == STAGES


# ===========================================================================
# 3. Developer Token & Duration Accounting
# ===========================================================================


class TestDeveloperTokenDurationAccounting:
    """Ensure DeveloperAgent never records non-zero tokens with 0.00s duration."""

    def test_developer_records_real_duration_prompt_completion_and_tool_calls(self, isolated_env):
        store: ArtifactStore = isolated_env["store"]
        el: EventLogger = isolated_env["event_logger"]
        cfg: Config = isolated_env["config"]

        store.save_json(
            "manifest",
            {
                "modules": ["alpha", "beta"],
                "files": ["src/alpha.py", "src/beta.py"],
                "endpoints": [],
                "data_models": [],
                "requirement_map": {"R-001": ["src/alpha.py", "src/beta.py"]},
                "architecture_notes": "Two modules",
            },
        )

        mock_llm = MagicMock()
        mock_llm.format_tool_schema.return_value = []
        created: set[str] = set()

        def mock_chat(messages, tools=None, temperature=0.2):
            time.sleep(0.01)  # Real non-zero work duration
            user_text = str(messages[1].get("content", "")) if len(messages) > 1 else ""
            for target, code in (
                (
                    "src/alpha.py",
                    '"""Alpha."""\n\n\ndef f() -> int:\n    """Return 1."""\n    return 1\n',
                ),
                (
                    "src/beta.py",
                    '"""Beta."""\n\nfrom src.alpha import f\n\n\ndef g() -> int:\n    """Return 2."""\n    return f() + 1\n',
                ),
            ):
                if target in user_text and target not in created:
                    created.add(target)
                    return LLMResponse(
                        content=None,
                        tool_calls=[
                            ToolCallRequest(
                                id=f"call_{target}",
                                tool_name="create_file",
                                arguments={"filename": target, "content": code},
                            )
                        ],
                        prompt_tokens=400,
                        completion_tokens=120,
                        total_tokens=520,
                    )
            return LLMResponse(
                content="Done.",
                tool_calls=[],
                prompt_tokens=100,
                completion_tokens=20,
                total_tokens=120,
            )

        mock_llm.chat.side_effect = mock_chat

        agent = create_developer_agent()
        ctx = AgentContext(
            run_id=isolated_env["run_id"],
            task="Implement source files",
            store=store,
            stage="development",
            event_logger=el,
            config=cfg,
            llm_client=mock_llm,
        )
        outcome = agent.run(ctx)

        assert outcome.success is True
        assert outcome.prompt_tokens == 2 * (400 + 100)
        assert outcome.completion_tokens == 2 * (120 + 20)
        assert outcome.tokens == 2 * (520 + 120)
        assert outcome.tool_calls == 2
        assert outcome.tool_calls_by_tool == {"create_file": 2}
        assert outcome.duration > 0.0, "Developer with non-zero tokens must never report 0.00s"

        for fpath in ("src/alpha.py", "src/beta.py"):
            fm = outcome.per_file_metrics[fpath]
            assert fm["tokens"] == 640
            assert fm["prompt_tokens"] == 500
            assert fm["completion_tokens"] == 140
            assert fm["tool_calls"] == 1
            assert fm["duration"] > 0.0

        events = el.read_events()
        dev_finishes = [e for e in events if e["event_type"] == "developer_finish"]
        assert len(dev_finishes) == 1
        assert dev_finishes[0]["details"]["duration"] == outcome.duration
        assert dev_finishes[0]["details"]["tokens"] == outcome.tokens

    def test_developer_even_with_zero_sleep_never_logs_zero_duration_for_positive_tokens(
        self, isolated_env
    ):
        """Even with instant mocked LLM, tokens > 0 guarantees duration > 0."""
        store: ArtifactStore = isolated_env["store"]
        el: EventLogger = isolated_env["event_logger"]
        cfg: Config = isolated_env["config"]

        store.save_json(
            "manifest",
            {
                "modules": ["fast"],
                "files": ["src/fast.py"],
                "endpoints": [],
                "data_models": [],
                "requirement_map": {"R-001": ["src/fast.py"]},
                "architecture_notes": "Fast",
            },
        )

        mock_llm = MagicMock()
        mock_llm.format_tool_schema.return_value = []
        mock_llm.chat.side_effect = [
            LLMResponse(
                content=None,
                tool_calls=[
                    ToolCallRequest(
                        id="call_fast",
                        tool_name="create_file",
                        arguments={
                            "filename": "src/fast.py",
                            "content": '"""Fast."""\n\n\ndef ok() -> bool:\n    """True."""\n    return True\n',
                        },
                    )
                ],
                prompt_tokens=80000,
                completion_tokens=4654,
                total_tokens=84654,
            ),
            LLMResponse(
                content="Done", tool_calls=[], prompt_tokens=0, completion_tokens=0, total_tokens=0
            ),
        ]

        agent = create_developer_agent()
        ctx = AgentContext(
            run_id=isolated_env["run_id"],
            task="Implement fast.py",
            store=store,
            stage="development",
            event_logger=el,
            config=cfg,
            llm_client=mock_llm,
        )
        outcome = agent.run(ctx)

        assert outcome.tokens == 84654
        assert outcome.duration > 0.0
        assert outcome.per_file_metrics["src/fast.py"]["duration"] > 0.0

    def test_partial_developer_failure_preserves_tokens_and_duration_in_state_and_metrics(
        self, isolated_env
    ):
        """If DeveloperAgent crashes mid-stage, spent tokens and duration still match across state & metrics."""
        store: ArtifactStore = isolated_env["store"]
        el: EventLogger = isolated_env["event_logger"]
        cfg: Config = isolated_env["config"]
        run_id: str = isolated_env["run_id"]

        (store.artifacts_dir / "requirements.json").write_text(
            json.dumps(
                {
                    "project_name": "Partial Fail",
                    "summary": "Test",
                    "requirements": [
                        {
                            "id": "R-001",
                            "title": "Do Work",
                            "description": "Work",
                            "priority": "P0",
                            "acceptance_criteria": ["Given x When y Then z"],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        (store.artifacts_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "modules": ["one", "two"],
                    "files": ["src/one.py", "src/two.py"],
                    "requirement_map": {"R-001": ["src/one.py", "src/two.py"]},
                }
            ),
            encoding="utf-8",
        )

        mock_llm = MagicMock()
        mock_llm.format_tool_schema.return_value = []

        def side_effect(messages, tools=None, temperature=0.2):
            user_text = str(messages[1].get("content", "")) if len(messages) > 1 else ""
            has_tool_result = any(m.get("role") == "tool" for m in messages)
            if "src/one.py" in user_text:
                if not has_tool_result:
                    return LLMResponse(
                        content=None,
                        tool_calls=[
                            ToolCallRequest(
                                id="c1",
                                tool_name="create_file",
                                arguments={
                                    "filename": "src/one.py",
                                    "content": '"""One."""\n\n\ndef one() -> int:\n    """1."""\n    return 1\n',
                                },
                            )
                        ],
                        prompt_tokens=300,
                        completion_tokens=100,
                        total_tokens=400,
                    )
                return LLMResponse(
                    content="ok",
                    tool_calls=[],
                    prompt_tokens=50,
                    completion_tokens=10,
                    total_tokens=60,
                )
            if "src/two.py" in user_text:
                raise RuntimeError("Simulated mid-stage network failure")
            return LLMResponse(
                content="ok", tool_calls=[], prompt_tokens=10, completion_tokens=5, total_tokens=15
            )

        mock_llm.chat.side_effect = side_effect

        p_cfg = PipelineConfig(
            idea="Partial fail",
            run_id=run_id,
            max_stage_retries=1,
            global_max_tokens=500_000,
        )
        pipeline = FactoryPipeline(
            config=p_cfg,
            store=store,
            event_logger=el,
            llm_client=mock_llm,
            app_config=cfg,
        )
        with (
            patch("devfactory.orchestrator.pipeline.create_requirements_agent") as mr,
            patch("devfactory.orchestrator.pipeline.create_design_agent") as md,
        ):
            from devfactory.artifacts.models import AgentOutcome

            mr.return_value.run.return_value = AgentOutcome(
                success=True,
                tokens=100,
                prompt_tokens=70,
                completion_tokens=30,
                tool_calls=1,
                duration=0.1,
            )
            md.return_value.run.return_value = AgentOutcome(
                success=True,
                tokens=100,
                prompt_tokens=70,
                completion_tokens=30,
                tool_calls=1,
                duration=0.1,
            )
            final_state = pipeline.run()

        assert final_state.status == "failed"
        state_data = json.loads((store.run_dir / "state.json").read_text(encoding="utf-8"))
        metrics_data = json.loads((store.run_dir / "metrics.json").read_text(encoding="utf-8"))

        dev_state = state_data["stages"]["development"]
        assert dev_state["tokens"] == 460
        assert dev_state["prompt_tokens"] == 350
        assert dev_state["completion_tokens"] == 110
        assert dev_state["tool_calls"] == 1
        assert dev_state["duration"] > 0.0

        assert state_data["total_tokens"] == metrics_data["total_tokens"]
        assert state_data["total_prompt_tokens"] == metrics_data["total_prompt_tokens"]
        assert state_data["total_completion_tokens"] == metrics_data["total_completion_tokens"]
        assert state_data["total_tool_calls"] == metrics_data["total_tool_calls"]
        assert state_data["total_duration"] == metrics_data["total_duration"]


# ===========================================================================
# 4. Step 13b Gap Closures
# ===========================================================================


class TestStep13bGapClosures:
    """Verify Step 13b fixes: missing paths in RTM, redaction safety, and 0.2s/1500-tok accounting."""

    def test_missing_paths_marked_and_test_files_excluded_from_design_modules(self, isolated_env):
        """
        In Source Files and Design Modules, paths absent from project/ are marked '(missing)',
        and test files are never listed in Design Modules.
        """
        store: ArtifactStore = isolated_env["store"]
        store.save_json(
            "requirements.json",
            {
                "requirements": [
                    {
                        "id": "R-001",
                        "title": "Manage Items",
                        "description": "Manage items",
                        "priority": "P0",
                    }
                ]
            },
        )
        store.save_json(
            "manifest.json",
            {
                "requirement_map": {
                    "R-001": [
                        "src/existing.py",
                        "src/missing_mod.py",
                        "tests/test_existing.py",
                        "tests/test_missing.py",
                    ]
                }
            },
        )
        store.save_json("test_report.json", {"total": 1, "passed": 1, "failed": 0, "failures": []})

        (store.project_dir / "src").mkdir(parents=True, exist_ok=True)
        (store.project_dir / "src" / "existing.py").write_text("x = 1\n", encoding="utf-8")
        (store.project_dir / "tests").mkdir(parents=True, exist_ok=True)
        (store.project_dir / "tests" / "test_existing.py").write_text(
            'def test_r001_manage_items():\n    """[R-001] Manage items."""\n    assert True\n',
            encoding="utf-8",
        )

        matrix, md_table = build_traceability_matrix(store)
        entry = matrix[0]

        assert entry["source_files"] == [
            "src/existing.py",
            "src/missing_mod.py (missing)",
            "tests/test_existing.py",
            "tests/test_missing.py (missing)",
        ]
        assert entry["design_modules"] == ["existing", "missing_mod (missing)"]
        assert "test_existing" not in entry["design_modules"]
        assert "test_missing" not in entry["design_modules"]
        assert "missing_mod (missing)" in md_table
        assert "src/missing_mod.py (missing)" in md_table
        assert "tests/test_missing.py (missing)" in md_table

    def test_sanitize_data_redaction_safety_for_token_strings_and_ints(self):
        """
        sanitize_data redacts string secrets even under token/tokens/api_key keys
        and ONLY preserves numeric ints under TOKEN_METRIC_KEYS.
        """
        r1 = sanitize_data({"token": "gsk_" + "a" * 30})
        r2 = sanitize_data({"tokens": "Bearer abc.def.ghi"})
        r3 = sanitize_data({"api_key": "sk-proj-1234567890abcdef1234567890"})
        r4 = sanitize_data(
            {
                "tokens": "plain_secret_string",
                "prompt_tokens": 12.5,
                "completion_tokens": True,
                "total_tokens": 1500,
                "total_prompt_tokens": 1000,
                "total_completion_tokens": 500,
                "max_tokens": 4096,
                "global_max_tokens": 500000,
            }
        )

        assert r1 == {"token": REDACTED_PLACEHOLDER}
        assert r2 == {"tokens": REDACTED_PLACEHOLDER}
        assert r3 == {"api_key": REDACTED_PLACEHOLDER}
        assert r4["tokens"] == REDACTED_PLACEHOLDER
        assert r4["prompt_tokens"] == REDACTED_PLACEHOLDER
        assert r4["completion_tokens"] == REDACTED_PLACEHOLDER
        assert r4["total_tokens"] == 1500
        assert r4["total_prompt_tokens"] == 1000
        assert r4["total_completion_tokens"] == 500
        assert r4["max_tokens"] == 4096
        assert r4["global_max_tokens"] == 500000
        assert (
            redact_secrets("Authorization: Bearer abc.def.ghi")
            == f"Authorization: Bearer {REDACTED_PLACEHOLDER}"
        )

    def test_developer_prompt_1000_completion_500_delay_0_2s_outcome_and_state(self, isolated_env):
        """
        Mocked LLM returns prompt=1000, completion=500 with 0.2s delay for one file;
        assert tokens=1500 and duration>=0.2 in both AgentOutcome and state.json.
        """
        store: ArtifactStore = isolated_env["store"]
        el: EventLogger = isolated_env["event_logger"]
        cfg: Config = isolated_env["config"]
        run_id: str = isolated_env["run_id"]

        (store.artifacts_dir / "requirements.json").write_text(
            json.dumps(
                {
                    "project_name": "Timed Service",
                    "summary": "Service",
                    "requirements": [
                        {
                            "id": "R-001",
                            "title": "Serve Data",
                            "description": "Serve",
                            "priority": "P0",
                            "acceptance_criteria": ["Given call When invoked Then returns 1"],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        (store.artifacts_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "modules": ["service"],
                    "files": ["src/service.py"],
                    "requirement_map": {"R-001": ["src/service.py"]},
                }
            ),
            encoding="utf-8",
        )

        service_code = (
            '"""Service module."""\n\n\ndef serve() -> int:\n    """Return 1."""\n    return 1\n'
        )

        def make_mock_llm():
            llm = MagicMock()
            llm.format_tool_schema.return_value = []

            def mock_chat(messages, tools=None, temperature=0.2):
                has_tool = any(m.get("role") == "tool" for m in messages)
                if not has_tool:
                    time.sleep(0.2)
                    return LLMResponse(
                        content=None,
                        tool_calls=[
                            ToolCallRequest(
                                id="call_svc",
                                tool_name="create_file",
                                arguments={
                                    "filename": "src/service.py",
                                    "content": service_code,
                                    "overwrite": True,
                                },
                            )
                        ],
                        prompt_tokens=1000,
                        completion_tokens=500,
                        total_tokens=1500,
                    )
                return LLMResponse(
                    content="Implemented src/service.py.",
                    tool_calls=[],
                    prompt_tokens=0,
                    completion_tokens=0,
                    total_tokens=0,
                )

            llm.chat.side_effect = mock_chat
            return llm

        # 1. Direct DeveloperAgent check on AgentOutcome
        dev_agent = create_developer_agent()
        outcome = dev_agent.run(
            AgentContext(
                run_id=run_id,
                task="Implement src/service.py",
                store=store,
                stage="development",
                event_logger=el,
                config=cfg,
                llm_client=make_mock_llm(),
            )
        )
        assert outcome.success is True
        assert outcome.tokens == 1500
        assert outcome.prompt_tokens == 1000
        assert outcome.completion_tokens == 500
        assert outcome.duration >= 0.2

        # 2. Full stage execution inside FactoryPipeline persisted to state.json
        run_id_2 = f"{run_id}_pipeline"
        store2 = ArtifactStore(run_id=run_id_2, base_dir=isolated_env["base_dir"])
        store2.artifacts_dir.mkdir(parents=True, exist_ok=True)
        store2.project_dir.mkdir(parents=True, exist_ok=True)
        (store2.artifacts_dir / "requirements.json").write_text(
            (store.artifacts_dir / "requirements.json").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        (store2.artifacts_dir / "manifest.json").write_text(
            (store.artifacts_dir / "manifest.json").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        el2 = EventLogger(run_id=run_id_2, base_dir=isolated_env["base_dir"])
        pipeline = FactoryPipeline(
            config=PipelineConfig(idea="Timed Service", run_id=run_id_2, max_stage_retries=1),
            store=store2,
            event_logger=el2,
            llm_client=make_mock_llm(),
            app_config=cfg,
        )
        ok, err = pipeline._run_development_stage()
        assert ok is True, err
        pipeline.state.save(store2)

        state_data = json.loads((store2.run_dir / "state.json").read_text(encoding="utf-8"))
        dev_state = state_data["stages"]["development"]
        assert dev_state["tokens"] == 1500
        assert dev_state["prompt_tokens"] == 1000
        assert dev_state["completion_tokens"] == 500
        assert dev_state["duration"] >= 0.2
        assert state_data["total_tokens"] == 1500
        assert state_data["total_duration"] >= 0.2
