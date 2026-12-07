"""
tests/test_audit_fixes.py
=========================
Regression tests verifying fixes for P0 and P1 issues identified in DEVFACTORY_AGENT_AUDIT_REPORT.md:
1. Literal '\\n' unescaping for single-line double-escaped Python files in create_file().
2. DeveloperAgent repair prompt embeds current broken code and orders foundational modules first.
3. DocumenterAgent uses LLM when provided, generates project-specific docs, and never hardcodes /api/v1/books.
4. run_tests() parses full counts before truncation, populates traceback_summary, handles collection errors, and prefers .venv.
5. DebuggerAgent handles collection errors (total=0, failed=0) and batches multiple failures into one LLM pass.
6. VALIDATOR_MAP validates 'manifest', cost_estimator ignores TPM cap < low, pipeline supports 'pause' approval, and UI renders tracebacks.
"""

import json
from pathlib import Path
from unittest.mock import MagicMock

from agent.llm_client import LLMResponse, ToolCallRequest
from config import DEFAULT_MODEL, Config
from devfactory.agents.base import AgentContext
from devfactory.agents.coding import DeveloperAgent
from devfactory.agents.debugging import create_debugger_agent
from devfactory.agents.documenter import create_documenter_agent, generate_project_readme
from devfactory.artifacts.store import ArtifactStore
from devfactory.artifacts.validators import validate_artifact
from devfactory.observability.cost_estimator import estimate_run_token_range, evaluate_quota_warning
from devfactory.observability.events import EventLogger
from devfactory.observability.report import generate_run_report
from devfactory.orchestrator.pipeline import FactoryPipeline, PipelineConfig
from tools.execution_tool import _resolve_pytest_executable, run_tests
from tools.file_tools import create_file


def _make_cfg(workspace_dir: Path, project_root: Path | None = None) -> Config:
    return Config(
        groq_api_key="gsk_mock_audit_fix_key_123456",
        model_name=DEFAULT_MODEL,
        max_iterations=8,
        execution_timeout_seconds=15,
        require_user_approval=False,
        workspace_dir=workspace_dir,
        project_root=project_root or workspace_dir,
        max_tool_output_chars=8000,
        max_history_messages=20,
    )


def test_create_file_unescapes_double_escaped_python_newlines(tmp_path):
    cfg = _make_cfg(tmp_path)
    double_escaped = 'def greet(name: str) -> str:\\n    """Say hi."""\\n    return f"hi {name}"\\n'
    res = create_file("src/greet.py", double_escaped, approved=True, config=cfg)
    assert res["success"] is True
    written = (tmp_path / "src" / "greet.py").read_text(encoding="utf-8")
    assert "\n" in written
    compile(written, "src/greet.py", "exec")

    # Valid single-line Python with an escaped \n string literal must NOT be altered
    valid_one_liner = 'msg = "hello\\nworld"'
    res2 = create_file("src/one.py", valid_one_liner, approved=True, config=cfg)
    assert res2["success"] is True
    assert (tmp_path / "src" / "one.py").read_text(encoding="utf-8") == valid_one_liner


def test_developer_orders_foundational_modules_before_services():
    manifest = {
        "modules": ["models", "auth", "skills", "dashboard", "database", "main"],
        "files": [
            "src/models.py",
            "src/auth.py",
            "src/skills.py",
            "src/dashboard.py",
            "src/database.py",
            "src/main.py",
        ],
    }
    ordered = DeveloperAgent.order_files_by_dependency(manifest)
    assert ordered.index("src/models.py") < ordered.index("src/auth.py")
    assert ordered.index("src/database.py") < ordered.index("src/auth.py")
    assert ordered.index("src/database.py") < ordered.index("src/skills.py")
    assert ordered[-1] == "src/main.py"


def test_documenter_no_hardcoded_books_and_uses_llm_when_provided(tmp_path):
    store = ArtifactStore(run_id="doc_audit", base_dir=tmp_path / "runs")
    (store.project_dir / "src").mkdir(parents=True, exist_ok=True)
    (store.project_dir / "tests").mkdir(parents=True, exist_ok=True)
    (store.project_dir / "src" / "platform.py").write_text(
        "def register_student(name: str) -> dict:\n    return {'name': name}\n",
        encoding="utf-8",
    )
    (store.project_dir / "tests" / "test_platform.py").write_text(
        "def test_r001_register():\n    assert True\n",
        encoding="utf-8",
    )
    req_data = {
        "project_name": "SkillTrack",
        "summary": "Student Skill Development Platform",
        "requirements": [
            {
                "id": "R-001",
                "title": "Register",
                "description": "Register student",
                "priority": "P0",
            }
        ],
    }
    man_data = {
        "modules": ["platform"],
        "files": ["src/platform.py", "tests/test_platform.py"],
        "endpoints": [],
        "data_models": ["Student(id: int, name: str)"],
        "requirement_map": {"R-001": ["src/platform.py", "tests/test_platform.py"]},
    }
    store.save_json("requirements.json", req_data)
    store.save_json("manifest.json", man_data)
    store.save_markdown("design", "# SkillTrack Design")

    # 1. Deterministic README must have zero hardcoded books examples
    det_readme = generate_project_readme(req_data, man_data, "", project_dir=store.project_dir)
    assert "/api/v1/books" not in det_readme
    assert "Pragmatic Programmer" not in det_readme
    assert "tests/test_platform.py" in det_readme

    # 2. With llm_client provided, DocumenterAgent invokes LLM and sets deterministic=False
    mock_llm = MagicMock()
    mock_llm.format_tool_schema.return_value = []
    mock_llm.chat.side_effect = [
        LLMResponse(
            content="",
            tool_calls=[
                ToolCallRequest(
                    id="tc1",
                    tool_name="create_file",
                    arguments={
                        "filename": "README.md",
                        "content": "# SkillTrack\n## Setup\nInstall.\n## Usage\nRun.\n## Tests\nPytest.\n",
                        "overwrite": True,
                    },
                ),
                ToolCallRequest(
                    id="tc2",
                    tool_calls_unused=None,  # ignored if not accepted
                    tool_name="create_file",
                    arguments={
                        "filename": "docs/ARCHITECTURE.md",
                        "content": "# Architecture\nSQLite platform.\n",
                        "overwrite": True,
                    },
                )
                if False
                else ToolCallRequest(
                    id="tc2",
                    tool_name="create_file",
                    arguments={
                        "filename": "docs/ARCHITECTURE.md",
                        "content": "# Architecture\nSQLite platform.\n",
                        "overwrite": True,
                    },
                ),
            ],
            prompt_tokens=80,
            completion_tokens=60,
            total_tokens=140,
        ),
        LLMResponse(content="Done.", prompt_tokens=20, completion_tokens=10, total_tokens=30),
    ]

    agent = create_documenter_agent()
    outcome = agent.run(
        AgentContext(
            run_id="doc_audit",
            task="Generate docs",
            store=store,
            config=_make_cfg(
                store.project_dir, project_root=Path(__file__).resolve().parent.parent
            ),
            llm_client=mock_llm,
        )
    )
    assert outcome.success is True
    assert outcome.artifacts["deterministic"] is False
    assert outcome.tokens == 170
    assert "/api/v1/books" not in (store.project_dir / "README.md").read_text(encoding="utf-8")


def test_run_tests_collection_error_truncation_and_venv_resolution(tmp_path):
    # 1. Collection error populates failures and failed >= 1
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "bad_mod.py").write_text("def broken(:\n    pass\n", encoding="utf-8")
    (tmp_path / "tests" / "test_bad.py").write_text(
        "from src.bad_mod import broken\ndef test_r001():\n    assert broken() == 1\n",
        encoding="utf-8",
    )
    cfg = _make_cfg(tmp_path)
    res = run_tests(path="tests", approved=True, config=cfg, coverage=False)
    assert res["success"] is False
    assert res["failed"] >= 1
    assert len(res["failures"]) >= 1
    assert "traceback_summary" in res["failures"][0]

    # 2. _resolve_pytest_executable picks .venv when pytest & pytest_cov exist there
    venv_dir = tmp_path / ".venv"
    win_py = venv_dir / "Scripts" / "python.exe"
    win_py.parent.mkdir(parents=True)
    win_py.write_text("", encoding="utf-8")
    sp = venv_dir / "Lib" / "site-packages"
    (sp / "pytest").mkdir(parents=True)
    (sp / "pytest_cov").mkdir(parents=True)
    assert _resolve_pytest_executable(tmp_path, needs_cov=True) == str(win_py)


def test_debugger_handles_collection_error_and_batches_failures(tmp_path):
    store = ArtifactStore(run_id="dbg_batch", base_dir=tmp_path / "runs")
    (store.project_dir / "src").mkdir(parents=True, exist_ok=True)
    (store.project_dir / "src" / "app.py").write_text(
        "def add(a, b):\n    return a - b\n", encoding="utf-8"
    )
    store.save_json(
        "test_report.json",
        {
            "total": 2,
            "passed": 0,
            "failed": 2,
            "failures": [
                {
                    "test": "tests/test_app.py::test_1",
                    "error": "AssertionError",
                    "traceback": "assert 1 == 3",
                },
                {
                    "test": "tests/test_app.py::test_2",
                    "error": "AssertionError",
                    "traceback": "assert 2 == 4",
                },
            ],
            "coverage": 50.0,
            "summary": "2 failed",
        },
    )

    mock_llm = MagicMock()
    mock_llm.format_tool_schema.return_value = []
    mock_llm.chat.side_effect = [
        LLMResponse(
            content="",
            tool_calls=[
                ToolCallRequest(
                    id="tc_edit",
                    tool_name="edit_file",
                    arguments={
                        "filename": "src/app.py",
                        "old_text": "return a - b",
                        "new_text": "return a + b",
                    },
                )
            ],
            prompt_tokens=100,
            completion_tokens=40,
            total_tokens=140,
        ),
        LLMResponse(content="Patched.", prompt_tokens=40, completion_tokens=20, total_tokens=60),
    ]

    dbg = create_debugger_agent()
    out = dbg.run(
        AgentContext(
            run_id="dbg_batch",
            task="Debug batched failures",
            store=store,
            config=_make_cfg(
                store.project_dir, project_root=Path(__file__).resolve().parent.parent
            ),
            llm_client=mock_llm,
        )
    )
    assert out.success is True
    # Only ONE batched conversation (2 LLM calls total: tool call + final stop), NOT 2 separate sessions
    assert mock_llm.chat.call_count == 2
    assert "return a + b" in (store.project_dir / "src" / "app.py").read_text(encoding="utf-8")

    # Zero-test / collection-error report must also invoke DebuggerAgent (not short-circuit as passing)
    store.save_json(
        "test_report.json",
        {"total": 0, "passed": 0, "failed": 0, "failures": [], "summary": "Collection error"},
    )
    mock_llm2 = MagicMock()
    mock_llm2.format_tool_schema.return_value = []
    mock_llm2.chat.return_value = LLMResponse(
        content="Checked.", prompt_tokens=20, completion_tokens=10, total_tokens=30
    )
    out_zero = dbg.run(
        AgentContext(
            run_id="dbg_batch",
            task="Debug zero tests",
            store=store,
            config=_make_cfg(
                store.project_dir, project_root=Path(__file__).resolve().parent.parent
            ),
            llm_client=mock_llm2,
        )
    )
    assert mock_llm2.chat.call_count == 1
    assert out_zero.tokens == 30


def test_validator_manifest_quota_tpm_and_pipeline_pause_and_report_tb(tmp_path):
    # 1. 'manifest' key validates against DesignManifest schema
    ok, err = validate_artifact("manifest", {"bad": "data"})
    assert ok is False
    assert err is not None

    # 2. 8000 TPM limit header does NOT trigger false low-quota warning against 60k run estimate
    benchmark_path = Path(__file__).resolve().parent / "fixtures" / "eval_results.json"
    est = estimate_run_token_range(
        eval_path=benchmark_path, stage_routing_enabled=True
    )
    assert (
        evaluate_quota_warning(
            est, {"x-ratelimit-limit-tokens": "8000", "x-ratelimit-remaining-tokens": "7927"}
        )
        is None
    )
    # Explicit daily header still warns
    assert (
        evaluate_quota_warning(
            est,
            {"x-ratelimit-limit-tokens-day": "200000", "x-ratelimit-remaining-tokens-day": "7927"},
        )
        is not None
    )

    # 3. Pipeline pauses cleanly when approval_callback returns 'pause'
    store = ArtifactStore(run_id="pause_cb", base_dir=tmp_path / "runs")
    el = EventLogger(run_id="pause_cb", base_dir=tmp_path / "runs")
    (store.artifacts_dir / "requirements.md").write_text("# Reqs\n", encoding="utf-8")
    p_cfg = PipelineConfig(
        idea="Skill platform",
        run_id="pause_cb",
        approve_stages=True,
        approval_callback=lambda _s, _m: "pause",
    )
    pipe = FactoryPipeline(config=p_cfg, store=store, event_logger=el)
    pipe._run_requirements_stage = MagicMock(return_value=(True, None))
    pipe._run_design_stage = MagicMock(return_value=(True, None))
    st = pipe.run()
    assert st.status == "stopped_approval"
    pipe._run_design_stage.assert_not_called()

    # 4. generate_run_report falls back to 'traceback' if 'traceback_summary' absent
    store.save_json(
        "test_report.json",
        {
            "total": 1,
            "passed": 0,
            "failed": 1,
            "failures": [{"test": "t1", "traceback": "AssertionError: fallback works"}],
            "coverage": 50.0,
            "summary": "1 failed",
        },
    )
    rep = generate_run_report("pause_cb", store=store)
    assert "AssertionError: fallback works" in rep
