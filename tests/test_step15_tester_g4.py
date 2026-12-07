"""
tests/test_step15_tester_g4.py
=============================
Tests for Step 15: Tester Agent prompt rewrite, static vacuity check, and strict Gate G4:
1. devfactory/prompts/tester.md enforces TestClient, test_rXXX_ + [R-XXX], literal
   Given/When/Then, 1+ test per acceptance criterion, and negative tests (401, 404, 422).
2. Vacuity check rejects tests whose only assertions are isinstance(...), is not None,
   or missing assert altogether, reporting each offending test clearly.
3. Gate G4 fails when any requirement (e.g. R-005) lacks >= 1 non-vacuous test with its R-ID,
   when coverage < 80 (configurable), or when manifest test files are missing.
4. Pipeline feeds G4 failure to Tester once (and skips Debugger if Tester fixes it), or
   escalates to Debugger loop if G4 still fails.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from agent.llm_client import LLMResponse, ToolCallRequest
from config import DEFAULT_MODEL, Config
from devfactory.artifacts.models import AgentOutcome, TestReport
from devfactory.artifacts.store import ArtifactStore
from devfactory.observability.events import EventLogger
from devfactory.orchestrator.gates import check_tests_vacuity, evaluate_gate_g4
from devfactory.orchestrator.pipeline import FactoryPipeline, PipelineConfig


ROOT_DIR = Path(__file__).resolve().parent.parent


def _make_run_env(tmp_path: Path, run_id: str) -> tuple[ArtifactStore, EventLogger, Config]:
    base_dir = tmp_path / "runs"
    store = ArtifactStore(run_id=run_id, base_dir=base_dir)
    store.artifacts_dir.mkdir(parents=True, exist_ok=True)
    store.project_dir.mkdir(parents=True, exist_ok=True)
    (store.project_dir / "src").mkdir(parents=True, exist_ok=True)
    (store.project_dir / "tests").mkdir(parents=True, exist_ok=True)
    el = EventLogger(run_id=run_id, base_dir=base_dir)
    cfg = Config(
        groq_api_key="gsk_mock_valid_key",
        model_name=DEFAULT_MODEL,
        max_iterations=5,
        execution_timeout_seconds=10,
        require_user_approval=False,
        workspace_dir=store.project_dir,
        project_root=ROOT_DIR,
        max_tool_output_chars=4000,
        max_history_messages=15,
    )
    return store, el, cfg


def _seed_requirements(store: ArtifactStore, rids: list[str]) -> None:
    reqs = []
    for rid in rids:
        reqs.append(
            {
                "id": rid,
                "title": f"Requirement {rid}",
                "description": f"Behavior for {rid}",
                "priority": "P0",
                "acceptance_criteria": [f"Given setup When {rid} endpoint called Then 200 OK"],
            }
        )
    (store.artifacts_dir / "requirements.json").write_text(
        json.dumps({"project_name": "Demo API", "summary": "API", "requirements": reqs}),
        encoding="utf-8",
    )


def _seed_manifest(store: ArtifactStore, files: list[str]) -> None:
    req_map: dict[str, list[str]] = {"R-001": ["src/app.py"]}
    req_file = store.artifacts_dir / "requirements.json"
    if req_file.is_file():
        try:
            req_doc = json.loads(req_file.read_text(encoding="utf-8"))
            reqs = req_doc.get("requirements", []) or []
            mapped = {
                r["id"]: ["src/app.py"]
                for r in reqs
                if isinstance(r, dict) and r.get("id")
            }
            if mapped:
                req_map = mapped
        except Exception:
            pass
    (store.artifacts_dir / "manifest.json").write_text(
        json.dumps(
            {
                "modules": ["app"],
                "files": files,
                "endpoints": [],
                "data_models": [],
                "requirement_map": req_map,
            }
        ),
        encoding="utf-8",
    )


def test_tester_prompt_covers_step15_standards():
    """devfactory/prompts/tester.md contains all mandatory Step 15 testing directives."""
    prompt_path = ROOT_DIR / "devfactory" / "prompts" / "tester.md"
    content = prompt_path.read_text(encoding="utf-8")

    assert "TestClient" in content
    assert "test_rXXX_" in content
    assert "[R-XXX]" in content
    assert "Given" in content and "When" in content and "Then" in content
    assert "acceptance criterion" in content.lower()
    assert "negative test" in content.lower()
    for code in ("401", "404", "422"):
        assert code in content
    assert "isinstance" in content
    assert "is not None" in content
    assert "80%" in content


def test_vacuous_test_file_rejected_by_static_check_and_g4(tmp_path: Path):
    """Vacuous tests (isinstance-only, is not None-only, no assert) fail vacuity check & G4."""
    store, _, _ = _make_run_env(tmp_path, "run_vacuity")
    _seed_requirements(store, ["R-001", "R-002", "R-003", "R-004"])
    _seed_manifest(store, ["src/app.py", "tests/test_vacuous.py"])
    (store.project_dir / "src" / "app.py").write_text(
        "def fn(): return {'ok': True}\n", encoding="utf-8"
    )

    (store.project_dir / "tests" / "test_vacuous.py").write_text(
        "import pytest\n\n"
        "def test_r001_isinstance_only():\n"
        '    """[R-001] Bad isinstance-only check."""\n'
        "    res = {'ok': True}\n"
        "    assert isinstance(res, dict)\n\n"
        "def test_r002_is_not_none_only():\n"
        '    """[R-002] Bad is-not-None check."""\n'
        "    res = {'ok': True}\n"
        "    assert res is not None\n\n"
        "def test_r003_no_assert_at_all():\n"
        '    """[R-003] Does nothing."""\n'
        "    val = 1 + 1\n"
        "    _ = val\n\n"
        "def test_r004_combined_vacuous():\n"
        '    """[R-004] Compound isinstance and is not None."""\n'
        "    res = {'ok': True}\n"
        "    assert isinstance(res, dict) and res is not None\n\n"
        "def test_r004_real_behavior():\n"
        '    """[R-004] Real assertion alongside vacuous check works."""\n'
        "    res = {'ok': True}\n"
        "    assert res is not None\n"
        "    assert res['ok'] is True\n",
        encoding="utf-8",
    )

    vacuous, non_vacuous = check_tests_vacuity(store.project_dir)
    vacuous_names = [v["test"] for v in vacuous]
    assert vacuous_names == [
        "test_r001_isinstance_only",
        "test_r002_is_not_none_only",
        "test_r003_no_assert_at_all",
        "test_r004_combined_vacuous",
    ]
    assert [t["test"] for t in non_vacuous] == ["test_r004_real_behavior"]

    report = TestReport(total=5, passed=5, failed=0, coverage=92.0)
    gate = evaluate_gate_g4(
        report,
        min_coverage=80.0,
        project_dir=store.project_dir,
        artifacts_dir=store.artifacts_dir,
    )

    assert gate.passed is False
    assert len(gate.details["vacuous_tests"]) == 4
    assert "Vacuity check rejected 4 test(s)" in gate.message
    for fn_name in vacuous_names:
        assert fn_name in gate.message
    # R-001..R-003 had only vacuous tests, so they also fail non-vacuous requirement coverage!
    assert gate.details["untested_requirements"] == ["R-001", "R-002", "R-003"]


def test_missing_r005_fails_g4(tmp_path: Path):
    """A test suite missing a non-vacuous test for R-005 must fail Gate G4."""
    store, _, _ = _make_run_env(tmp_path, "run_missing_r005")
    _seed_requirements(store, ["R-001", "R-002", "R-003", "R-004", "R-005"])
    _seed_manifest(store, ["src/app.py", "tests/test_api.py"])
    (store.project_dir / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")

    (store.project_dir / "tests" / "test_api.py").write_text(
        "def test_r001_one():\n"
        '    """[R-001] Real test."""\n'
        "    assert 1 + 1 == 2\n\n"
        "def test_r002_two():\n"
        '    """[R-002] Real test."""\n'
        "    assert 2 + 2 == 4\n\n"
        "def test_r003_three():\n"
        '    """[R-003] Real test."""\n'
        "    assert 3 + 3 == 6\n\n"
        "def test_r004_four():\n"
        '    """[R-004] Real test."""\n'
        "    assert 4 + 4 == 8\n",
        encoding="utf-8",
    )

    gate = evaluate_gate_g4(
        TestReport(total=4, passed=4, failed=0, coverage=95.0),
        project_dir=store.project_dir,
        artifacts_dir=store.artifacts_dir,
    )
    assert gate.passed is False
    assert gate.details["untested_requirements"] == ["R-005"]
    assert "R-005" in gate.message


def test_g4_coverage_80_configurable_and_manifest_test_files_exist(tmp_path: Path):
    """G4 defaults to 80% coverage (configurable) and enforces manifest test file presence."""
    store, _, _ = _make_run_env(tmp_path, "run_cov_and_files")
    _seed_requirements(store, ["R-001"])
    _seed_manifest(store, ["src/app.py", "tests/test_api.py", "tests/test_missing_extra.py"])
    (store.project_dir / "src" / "app.py").write_text(
        "def add(a, b): return a + b\n", encoding="utf-8"
    )
    (store.project_dir / "tests" / "test_api.py").write_text(
        "from src.app import add\n\n"
        "def test_r001_add():\n"
        '    """[R-001] Add returns sum."""\n'
        "    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )

    # 1. Default 80% threshold rejects 79.9% and missing manifest test file
    gate_default = evaluate_gate_g4(
        TestReport(total=1, passed=1, failed=0, coverage=79.9),
        project_dir=store.project_dir,
        artifacts_dir=store.artifacts_dir,
    )
    assert gate_default.passed is False
    assert gate_default.details["min_coverage"] == 80.0
    assert gate_default.details["missing_test_files"] == ["tests/test_missing_extra.py"]
    assert "below the required threshold of 80.0%" in gate_default.message
    assert "tests/test_missing_extra.py" in gate_default.message

    # 2. Create missing manifest test file and lower configurable min_coverage=75.0 -> passes
    (store.project_dir / "tests" / "test_missing_extra.py").write_text(
        "def test_extra_validation():\n"
        '    """Extra test with real assertion."""\n'
        "    assert len('abc') == 3\n",
        encoding="utf-8",
    )
    gate_custom = evaluate_gate_g4(
        TestReport(total=2, passed=2, failed=0, coverage=79.9),
        min_coverage=75.0,
        project_dir=store.project_dir,
        artifacts_dir=store.artifacts_dir,
    )
    assert gate_custom.passed is True


def test_g4_failure_feeds_tester_once_and_recovers_before_debugger(tmp_path: Path):
    """
    When Gate G4 fails initially (e.g. vacuous test + missing R-002), Stage 4 feeds G4 failure
    to TesterAgent ONCE; once Tester fixes it, Stage 5 (Debugger) is skipped.
    """
    run_id = "run_tester_retry_fix"
    store, el, cfg = _make_run_env(tmp_path, run_id)
    _seed_requirements(store, ["R-001", "R-002"])
    _seed_manifest(store, ["src/calc.py", "tests/test_calc.py"])
    (store.project_dir / "src" / "calc.py").write_text(
        '"""Calculator."""\n\n\n'
        "def add(a: int, b: int) -> int:\n"
        '    """Add."""\n'
        "    return a + b\n\n\n"
        "def sub(a: int, b: int) -> int:\n"
        '    """Sub."""\n'
        "    return a - b\n",
        encoding="utf-8",
    )
    (store.artifacts_dir / "review.json").write_text(
        json.dumps({"summary": "ok", "verdict": "pass", "findings": []}),
        encoding="utf-8",
    )
    (store.artifacts_dir / "review.md").write_text("# Review\nOK\n", encoding="utf-8")
    (store.project_dir / "README.md").write_text(
        "# Calc\n## Setup\nx\n## Usage\nx\n## Tests\nx\n",
        encoding="utf-8",
    )
    (store.project_dir / "docs").mkdir(parents=True, exist_ok=True)
    (store.project_dir / "docs" / "ARCHITECTURE.md").write_text("# Arch\nOK\n", encoding="utf-8")

    # Mock LLM for TesterAgent: attempt 1 writes vacuous R-001 (missing R-002);
    # retry after G4 feedback fixes tests/test_calc.py with real R-001 & R-002 tests!
    mock_llm = MagicMock()
    mock_llm.format_tool_schema.return_value = []

    vacuous_code = (
        "from src.calc import add\n\n"
        "def test_r001_add():\n"
        '    """[R-001] Vacuous check."""\n'
        "    assert add(1, 2) is not None\n"
    )
    fixed_code = (
        "import pytest\n"
        "from src.calc import add, sub\n\n\n"
        "def test_r001_add_valid():\n"
        '    """[R-001] Given 2 and 3, when add(2, 3), then 5."""\n'
        "    assert add(2, 3) == 5\n\n\n"
        "def test_r001_add_negative_type_error():\n"
        '    """[R-001] Negative test for bad type."""\n'
        "    with pytest.raises(TypeError):\n"
        "        add('bad', 1)  # type: ignore[arg-type]\n\n\n"
        "def test_r002_sub_valid():\n"
        '    """[R-002] Given 5 and 2, when sub(5, 2), then 3."""\n'
        "    assert sub(5, 2) == 3\n"
    )

    seen_feedback_prompts: list[str] = []

    def tester_chat(messages, tools=None, temperature=0.2):
        user_msg = str(messages[1].get("content", "")) if len(messages) > 1 else ""
        has_tool = any(m.get("role") == "tool" for m in messages)
        if not has_tool:
            is_retry = "PREVIOUS GATE G4 FAILURE FEEDBACK" in user_msg
            if is_retry:
                seen_feedback_prompts.append(user_msg)
            return LLMResponse(
                content=None,
                tool_calls=[
                    ToolCallRequest(
                        id="tc_fix" if is_retry else "tc_init",
                        tool_name="create_file",
                        arguments={
                            "filename": "tests/test_calc.py",
                            "content": fixed_code if is_retry else vacuous_code,
                            "overwrite": True,
                        },
                    )
                ],
                prompt_tokens=150,
                completion_tokens=60,
                total_tokens=210,
            )
        return LLMResponse(
            content="Tests written.",
            tool_calls=[],
            prompt_tokens=20,
            completion_tokens=5,
            total_tokens=25,
        )

    mock_llm.chat.side_effect = tester_chat

    with (
        patch("devfactory.orchestrator.pipeline.create_requirements_agent") as mr,
        patch("devfactory.orchestrator.pipeline.create_design_agent") as md,
        patch("devfactory.orchestrator.pipeline.create_developer_agent") as mdev,
        patch("devfactory.orchestrator.pipeline.create_debugger_agent") as mdbg,
        patch("devfactory.orchestrator.pipeline.create_reviewer_agent") as mrev,
        patch("devfactory.orchestrator.pipeline.create_documenter_agent") as mdoc,
    ):
        mr.return_value.run.return_value = AgentOutcome(
            success=True, tokens=50, iterations=1, duration=0.1
        )
        md.return_value.run.return_value = AgentOutcome(
            success=True, tokens=50, iterations=1, duration=0.1
        )
        mdev.return_value.run.return_value = AgentOutcome(
            success=True, tokens=50, iterations=1, duration=0.1
        )
        mrev.return_value.run.return_value = AgentOutcome(
            success=True, tokens=0, iterations=1, duration=0.05
        )
        mdoc.return_value.run.return_value = AgentOutcome(
            success=True, tokens=0, iterations=1, duration=0.05
        )

        pipeline = FactoryPipeline(
            config=PipelineConfig(
                idea="Calc", run_id=run_id, approve_stages=False, max_debug_cycles=2
            ),
            store=store,
            event_logger=el,
            llm_client=mock_llm,
            app_config=cfg,
        )
        final_state = pipeline.run()

    assert len(seen_feedback_prompts) == 1
    assert "Vacuity check rejected" in seen_feedback_prompts[0]
    assert "R-002" in seen_feedback_prompts[0]
    assert final_state.status == "completed"
    assert final_state.stages["testing"].gate_passed is True
    assert final_state.stages["debugging"].status == "skipped"
    assert final_state.stages["debugging"].agent_invoked is False
    assert mdbg.return_value.run.call_count == 0
    events_text = (store.run_dir / "events.jsonl").read_text(encoding="utf-8")
    assert "g4_tester_retry" in events_text


def test_g4_failure_feeds_tester_once_then_debugger_loop_fixes_src(tmp_path: Path):
    """
    If Gate G4 still fails after feeding Tester once (because src/ has a bug),
    the Debugger loop runs and repairs src/ until G4 passes.
    """
    run_id = "run_tester_then_debugger"
    store, el, cfg = _make_run_env(tmp_path, run_id)
    _seed_requirements(store, ["R-001"])
    _seed_manifest(store, ["src/calc.py", "tests/test_calc.py"])
    # Deliberate bug in src/calc.py (returns a - b instead of a + b)
    (store.project_dir / "src" / "calc.py").write_text(
        '"""Calculator."""\n\n\n'
        "def add(a: int, b: int) -> int:\n"
        '    """Buggy add."""\n'
        "    return a - b\n",
        encoding="utf-8",
    )
    (store.project_dir / "tests" / "test_calc.py").write_text(
        "from src.calc import add\n\n\n"
        "def test_r001_add():\n"
        '    """[R-001] Given 2 and 3, when add(2, 3), then return 5."""\n'
        "    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )
    (store.artifacts_dir / "review.json").write_text(
        json.dumps({"summary": "ok", "verdict": "pass", "findings": []}),
        encoding="utf-8",
    )
    (store.artifacts_dir / "review.md").write_text("# Review\nOK\n", encoding="utf-8")
    (store.project_dir / "README.md").write_text(
        "# Calc\n## Setup\nx\n## Usage\nx\n## Tests\nx\n",
        encoding="utf-8",
    )
    (store.project_dir / "docs").mkdir(parents=True, exist_ok=True)
    (store.project_dir / "docs" / "ARCHITECTURE.md").write_text("# Arch\nOK\n", encoding="utf-8")

    mock_llm = MagicMock()
    mock_llm.format_tool_schema.return_value = []

    def mock_chat(messages, tools=None, temperature=0.2):
        sys_msg = str(messages[0].get("content", ""))
        has_tool = any(m.get("role") == "tool" for m in messages)
        if "Debugger" in sys_msg and not has_tool:
            return LLMResponse(
                content=None,
                tool_calls=[
                    ToolCallRequest(
                        id="tc_dbg",
                        tool_name="create_file",
                        arguments={
                            "filename": "src/calc.py",
                            "content": (
                                '"""Calculator."""\n\n\n'
                                "def add(a: int, b: int) -> int:\n"
                                '    """Fixed add."""\n'
                                "    return a + b\n"
                            ),
                            "overwrite": True,
                        },
                    )
                ],
                prompt_tokens=100,
                completion_tokens=40,
                total_tokens=140,
            )
        return LLMResponse(
            content="Done.", tool_calls=[], prompt_tokens=20, completion_tokens=5, total_tokens=25
        )

    mock_llm.chat.side_effect = mock_chat

    with (
        patch("devfactory.orchestrator.pipeline.create_requirements_agent") as mr,
        patch("devfactory.orchestrator.pipeline.create_design_agent") as md,
        patch("devfactory.orchestrator.pipeline.create_developer_agent") as mdev,
        patch("devfactory.orchestrator.pipeline.create_reviewer_agent") as mrev,
        patch("devfactory.orchestrator.pipeline.create_documenter_agent") as mdoc,
    ):
        mr.return_value.run.return_value = AgentOutcome(
            success=True, tokens=50, iterations=1, duration=0.1
        )
        md.return_value.run.return_value = AgentOutcome(
            success=True, tokens=50, iterations=1, duration=0.1
        )
        mdev.return_value.run.return_value = AgentOutcome(
            success=True, tokens=50, iterations=1, duration=0.1
        )
        mrev.return_value.run.return_value = AgentOutcome(
            success=True, tokens=0, iterations=1, duration=0.05
        )
        mdoc.return_value.run.return_value = AgentOutcome(
            success=True, tokens=0, iterations=1, duration=0.05
        )

        pipeline = FactoryPipeline(
            config=PipelineConfig(
                idea="Calc", run_id=run_id, approve_stages=False, max_debug_cycles=2
            ),
            store=store,
            event_logger=el,
            llm_client=mock_llm,
            app_config=cfg,
        )
        final_state = pipeline.run()

    assert final_state.status == "completed"
    # Stage 4 fed Tester once (still failing), then Stage 5 Debugger fixed src/calc.py and passed G4
    assert final_state.stages["testing"].gate_passed is False
    assert final_state.stages["debugging"].status == "completed"
    assert final_state.stages["debugging"].gate_passed is True
    assert final_state.stages["debugging"].agent_invoked is True


def test_compact_python_context_strips_docstrings_but_keeps_tail_functions():
    """_compact_python_context removes docstrings/comments while preserving bottom functions."""
    from devfactory.agents.testing import _compact_python_context

    sample = (
        '"""Very long module docstring.\n' + ("details\n" * 60) + '"""\n\n'
        "# divider comment\n"
        "def first_fn(x: int) -> int:\n"
        '    """First doc."""\n'
        "    return x + 1\n\n"
        "def tail_summary_fn() -> str:\n"
        '    """Tail doc."""\n'
        '    return "weekly"\n'
    )
    compact = _compact_python_context(sample, max_chars=4200)
    assert "Very long module docstring" not in compact
    assert "# divider comment" not in compact
    assert "def first_fn(x: int) -> int:" in compact
    assert "def tail_summary_fn() -> str:" in compact


def test_tester_preserves_existing_valid_tests_and_focuses_on_missing_files(tmp_path: Path):
    """TesterAgent preserves existing valid test files and generates only missing ones with write-only tools."""
    from devfactory.agents.base import AgentContext
    from devfactory.agents.testing import create_tester_agent

    store, el, cfg = _make_run_env(tmp_path, "run_focused_tester")
    store.save_json(
        "requirements",
        {
            "project_name": "HabitApp",
            "summary": "Track habits",
            "requirements": [
                {
                    "id": "R-001",
                    "title": "Add habit",
                    "description": "Add habit",
                    "priority": "P0",
                    "acceptance_criteria": ["Given name, adds habit"],
                }
            ],
        },
    )
    store.save_json(
        "manifest",
        {
            "modules": ["models", "db"],
            "files": ["src/models.py", "src/db.py", "tests/test_models.py", "tests/test_db.py"],
            "requirement_map": {"R-001": ["src/db.py", "tests/test_db.py"]},
        },
    )
    (store.project_dir / "src").mkdir(parents=True, exist_ok=True)
    (store.project_dir / "src" / "models.py").write_text(
        'class Habit:\n    def __init__(self, name: str):\n        self.name = name\n',
        encoding="utf-8",
    )
    (store.project_dir / "src" / "db.py").write_text(
        'def add_habit(name: str) -> str:\n    return name\n',
        encoding="utf-8",
    )
    (store.project_dir / "tests").mkdir(parents=True, exist_ok=True)
    existing_models_test = (
        'from src.models import Habit\n\n\n'
        'def test_r001_model_init():\n'
        '    """[R-001] Preserved test."""\n'
        '    assert Habit("Run").name == "Run"\n'
    )
    models_test_path = store.project_dir / "tests" / "test_models.py"
    models_test_path.write_text(existing_models_test, encoding="utf-8")

    observed_tools: list[list[str]] = []
    observed_prompts: list[str] = []

    def mock_chat(messages, tools=None, temperature=0.2):
        tool_names = [t["function"]["name"] for t in (tools or [])]
        observed_tools.append(tool_names)
        observed_prompts.append(str(messages[1]["content"]))
        return LLMResponse(
            content=None,
            tool_calls=[
                ToolCallRequest(
                    id="tc_db",
                    tool_name="create_file",
                    arguments={
                        "filename": "tests/test_db.py",
                        "content": (
                            'from src.db import add_habit\n\n\n'
                            'def test_r001_db_add():\n'
                            '    """[R-001] DB add."""\n'
                            '    assert add_habit("Run") == "Run"\n'
                        ),
                        "overwrite": True,
                    },
                )
            ],
            prompt_tokens=120,
            completion_tokens=40,
            total_tokens=160,
        )

    mock_llm = MagicMock()
    mock_llm.format_tool_schema.side_effect = lambda reg: reg.get_groq_schemas()
    mock_llm.chat.side_effect = mock_chat

    tester = create_tester_agent()
    assert tester.spec.max_iterations <= 8
    outcome = tester.run(
        AgentContext(
            run_id="run_focused_tester",
            task="Generate missing tests",
            store=store,
            stage="testing",
            event_logger=el,
            config=cfg,
            llm_client=mock_llm,
        )
    )

    assert outcome.success is True
    assert mock_llm.chat.call_count == 1
    assert len(observed_prompts) == 1
    assert "tests/test_db.py" in observed_prompts[0]
    assert "tests/test_models.py" not in observed_prompts[0]
    assert sorted(observed_tools[0]) == ["create_file", "edit_file"]
    assert models_test_path.read_text(encoding="utf-8") == existing_models_test
    assert (store.project_dir / "tests" / "test_db.py").exists()
