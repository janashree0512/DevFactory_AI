"""
tests/test_groq_live_execution_path.py
======================================
Regression tests proving:
1. Normal live CLI, Streamlit UI, and FactoryPipeline configurations select GroqClient ("groq").
2. Automated test configuration can still explicitly inject ScriptedDomainLLM.
3. Live execution (enforce_live_provider=True) refuses mocked LLM substitution.
4. Run logs (events.jsonl & CLI output) display actual selected provider and model.
5. Fallback models preserve project_idea, run_id, ArtifactStore, tool permissions, and synced model.
"""

import json
import re
from pathlib import Path
from unittest.mock import MagicMock, patch

import groq
import pytest

from agent.llm_client import DailyQuotaExceededError, GroqClient
from config import DEFAULT_MODEL, SMALL_MODEL, Config
from devfactory.agents.base import AgentContext
from devfactory.agents.coding import DeveloperAgent
from devfactory.artifacts.models import AgentOutcome
from devfactory.artifacts.store import ArtifactStore
from devfactory.observability.events import EventLogger
from devfactory.orchestrator.gates import GateResult
from devfactory.orchestrator.pipeline import FactoryPipeline, PipelineConfig
from factory import main as factory_cli_main
from tests.test_multi_project_verification import ScriptedDomainLLM, get_project_specs


def _make_cfg(workspace_dir, project_root, model_name=DEFAULT_MODEL) -> Config:
    return Config(
        groq_api_key="gsk_mock_live_path_key_12345678",
        model_name=model_name,
        max_iterations=8,
        execution_timeout_seconds=15,
        require_user_approval=False,
        workspace_dir=workspace_dir,
        project_root=project_root,
        max_tool_output_chars=8000,
        max_history_messages=20,
    )


def test_normal_live_config_selects_real_groq_provider_in_pipeline_and_cli(
    monkeypatch, tmp_path, capsys
):
    """Default FactoryPipeline and CLI runs select real GroqClient and record provider/model."""
    runs_dir = tmp_path / "runs"
    monkeypatch.setenv("GROQ_API_KEY", "gsk_mock_cli_live_provider_key_12345")
    monkeypatch.setenv("MODEL_NAME", "openai/gpt-oss-120b")

    pipe = FactoryPipeline(
        config=PipelineConfig(idea="Build invoice tracker", run_id="run_default_groq"),
        store=ArtifactStore(run_id="run_default_groq", base_dir=runs_dir),
    )
    assert type(pipe.llm_client) is GroqClient
    assert pipe.provider_name == "groq"

    captured = {}

    def _fake_pipeline(config, store=None, app_config=None, llm_client=None, **_kwargs):
        captured["config"] = config
        captured["llm_client"] = llm_client
        captured["stage_cb"] = config.stage_callback
        p = MagicMock()
        st = MagicMock(
            status="completed",
            total_tokens=42,
            total_duration=0.2,
            total_iterations=1,
            stop_reason=None,
        )
        if config.stage_callback:
            config.stage_callback(
                "requirements", "start", {"provider": "groq", "model": SMALL_MODEL}
            )
        p.run.return_value = st
        return p

    with (
        patch("factory.FactoryPipeline", side_effect=_fake_pipeline),
        patch.object(GroqClient, "fetch_rate_limit_headers", return_value={}),
    ):
        rc = factory_cli_main(["run", "Build invoice tracker", "--base-dir", str(runs_dir)])

    out = re.sub(r"\x1b\[[0-9;]*m", "", capsys.readouterr().out)
    assert rc == 0
    assert type(captured["llm_client"]) is GroqClient
    assert captured["config"].llm_provider == "groq"
    assert captured["config"].enforce_live_provider is True
    assert "Provider:     Groq (live)" in out
    assert f"[groq: {SMALL_MODEL}]" in out


def test_test_configuration_can_still_inject_scripted_domain_llm(tmp_path):
    """Deterministic tests can inject ScriptedDomainLLM without tripping enforce_live_provider."""
    spec = get_project_specs()["test_c"]
    base_dir = tmp_path / "runs"
    store = ArtifactStore(run_id=spec["run_id"], base_dir=base_dir)
    el = EventLogger(run_id=spec["run_id"], base_dir=base_dir)
    scripted = ScriptedDomainLLM(spec)

    pipe = FactoryPipeline(
        config=PipelineConfig(idea=spec["idea"], run_id=spec["run_id"], use_stage_routing=False),
        store=store,
        event_logger=el,
        llm_client=scripted,
    )
    assert pipe.llm_client is scripted
    assert pipe.provider_name == "ScriptedDomainLLM"

    # Log pipeline_start and verify provider is recorded cleanly
    pipe.event_logger.log(
        stage="pipeline",
        agent="orchestrator",
        event_type="pipeline_start",
        details={"provider": pipe.provider_name, "model": pipe.config.model_name},
    )
    ev = json.loads((store.run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert ev["details"]["provider"] == "ScriptedDomainLLM"


def test_live_execution_refuses_mocked_llm_substitution_and_no_silent_mock_on_groq_error(tmp_path):
    """enforce_live_provider=True rejects ScriptedDomainLLM/mocks and never fakes responses on API errors."""
    spec = get_project_specs()["test_a"]
    base_dir = tmp_path / "runs"

    with pytest.raises(RuntimeError, match="refusing mocked/substituted LLM client"):
        FactoryPipeline(
            config=PipelineConfig(
                idea=spec["idea"],
                run_id="run_reject_scripted",
                enforce_live_provider=True,
            ),
            store=ArtifactStore(run_id="run_reject_scripted", base_dir=base_dir),
            llm_client=ScriptedDomainLLM(spec),
        )

    with pytest.raises(RuntimeError, match="refusing mocked/substituted LLM client"):
        FactoryPipeline(
            config=PipelineConfig(
                idea=spec["idea"],
                run_id="run_reject_mock",
                enforce_live_provider=True,
            ),
            store=ArtifactStore(run_id="run_reject_mock", base_dir=base_dir),
            llm_client=MagicMock(),
        )

    with pytest.raises(RuntimeError, match="refusing mocked/substituted LLM client"):
        FactoryPipeline(
            config=PipelineConfig(
                idea=spec["idea"],
                run_id="run_reject_non_groq",
                llm_provider="mock",
                enforce_live_provider=True,
            ),
            store=ArtifactStore(run_id="run_reject_non_groq", base_dir=base_dir),
            llm_client=None,
        )

    # Real GroqClient receiving 401 AuthenticationError fails cleanly without substituting mock output
    cfg = _make_cfg(tmp_path, tmp_path)
    store = ArtifactStore(run_id="run_no_silent_mock", base_dir=base_dir)
    mock_sdk = MagicMock()
    mock_sdk.chat.completions.create.side_effect = groq.AuthenticationError(
        message="Invalid API key",
        response=MagicMock(status_code=401),
        body={"error": {"message": "Invalid API key"}},
    )
    with patch("agent.llm_client.Groq", return_value=mock_sdk):
        pipe = FactoryPipeline(
            config=PipelineConfig(
                idea="Build a Book Tracker",
                run_id="run_no_silent_mock",
                enforce_live_provider=True,
                use_stage_routing=False,
            ),
            store=store,
            llm_client=GroqClient(cfg),
            app_config=cfg,
        )
        state = pipe.run()

    assert state.status == "failed"
    assert "Invalid Groq API Key" in (state.stages["requirements"].error or "")
    assert not (store.artifacts_dir / "requirements.json").exists()


def test_live_groq_fallback_preserves_idea_run_id_store_permissions_and_logs(tmp_path):
    """Fallback keeps identical project_idea, run_id, ArtifactStore, writable_dirs, and provider/model logs."""
    base_dir = tmp_path / "runs"
    run_id = "run_groq_fallback_ctx"
    idea = "Build a Customer Support Ticketing CLI with Python and SQLite"
    store = ArtifactStore(run_id=run_id, base_dir=base_dir)
    el = EventLogger(run_id=run_id, base_dir=base_dir)
    cfg = _make_cfg(tmp_path, tmp_path)
    live_client = GroqClient(cfg)

    store.save_json(
        "requirements.json",
        {
            "project_name": "TicketCLI",
            "summary": "Manage tickets",
            "requirements": [
                {
                    "id": "R-001",
                    "title": "Create Ticket",
                    "description": "Create support ticket",
                    "priority": "P0",
                    "acceptance_criteria": ["Given subject When created Then stored"],
                }
            ],
        },
    )
    store.save_json(
        "manifest.json",
        {
            "modules": ["tickets"],
            "files": ["src/tickets.py", "tests/test_tickets.py"],
            "requirement_map": {"R-001": ["src/tickets.py", "tests/test_tickets.py"]},
        },
    )
    (store.project_dir / "src").mkdir(parents=True, exist_ok=True)
    (store.project_dir / "tests").mkdir(parents=True, exist_ok=True)
    (store.project_dir / "src" / "tickets.py").write_text(
        "def create_ticket(s: str) -> str:\n    return s\n", encoding="utf-8"
    )
    (store.project_dir / "tests" / "test_tickets.py").write_text(
        'def test_r001_create_ticket():\n    """[R-001] Ticket."""\n    assert True\n',
        encoding="utf-8",
    )
    store.save_json(
        "test_report.json",
        {"total": 1, "passed": 1, "failed": 0, "failures": [], "coverage": 100.0},
    )
    store.save_json("review.json", {"verdict": "pass", "findings": []})
    (store.project_dir / "README.md").write_text(
        "# TicketCLI\n## Setup\nx\n## Usage\nx\n## Tests\nx\n", encoding="utf-8"
    )
    (store.project_dir / "docs").mkdir(parents=True, exist_ok=True)
    (store.project_dir / "docs" / "ARCHITECTURE.md").write_text("# Arch\n", encoding="utf-8")

    observed_dev_calls: list[tuple[str, str, str, list[str], str, str]] = []

    def _dev_factory(model: str = DEFAULT_MODEL):
        real_dev = DeveloperAgent()
        real_dev.spec.model = model
        mock_agent = MagicMock()

        def _run_dev(ctx: AgentContext):
            observed_dev_calls.append(
                (
                    ctx.project_idea,
                    ctx.run_id,
                    str(ctx.store.run_dir),
                    list(real_dev.spec.writable_dirs),
                    model,
                    ctx.llm_client.model_name,
                )
            )
            if model == DEFAULT_MODEL:
                raise DailyQuotaExceededError(
                    "TPD reached", limit=200000, used=200000, requested=1000, model=model
                )
            return AgentOutcome(success=True, tokens=40, duration=0.1)

        mock_agent.run.side_effect = _run_dev
        return mock_agent

    with (
        patch("devfactory.orchestrator.pipeline.create_requirements_agent") as m_req,
        patch("devfactory.orchestrator.pipeline.create_design_agent") as m_des,
        patch("devfactory.orchestrator.pipeline.create_developer_agent", side_effect=_dev_factory),
        patch("devfactory.orchestrator.pipeline.create_tester_agent") as m_tst,
        patch("devfactory.orchestrator.pipeline.create_reviewer_agent") as m_rev,
        patch("devfactory.orchestrator.pipeline.create_documenter_agent") as m_doc,
        patch(
            "devfactory.orchestrator.pipeline.evaluate_gate_g3",
            return_value=GateResult(name="G3", passed=True, message="OK"),
        ),
        patch(
            "devfactory.orchestrator.pipeline.evaluate_gate_g4",
            return_value=GateResult(name="G4", passed=True, message="OK"),
        ),
        patch("devfactory.orchestrator.pipeline.build_traceability_matrix", return_value=([], "")),
    ):
        m_req.return_value.run.return_value = AgentOutcome(success=True, tokens=20, duration=0.1)
        m_des.return_value.run.return_value = AgentOutcome(success=True, tokens=20, duration=0.1)
        m_tst.return_value.run.return_value = AgentOutcome(
            success=True,
            tokens=20,
            duration=0.1,
            artifacts={"test_report": {"total": 1, "passed": 1, "failed": 0, "coverage": 100.0}},
        )
        m_rev.return_value.run.return_value = AgentOutcome(
            success=True, tokens=20, duration=0.1, artifacts={"deterministic": False}
        )
        m_doc.return_value.run.return_value = AgentOutcome(
            success=True, tokens=20, duration=0.1, artifacts={"deterministic": False}
        )

        pipe = FactoryPipeline(
            config=PipelineConfig(
                idea=idea,
                run_id=run_id,
                use_stage_routing=True,
                auto_fallback=True,
                enforce_live_provider=True,
            ),
            store=store,
            event_logger=el,
            llm_client=live_client,
            app_config=cfg,
        )
        st = pipe.run()

    assert st.status == "completed"
    assert len(observed_dev_calls) == 2
    assert observed_dev_calls[0] == (
        idea,
        run_id,
        str(store.run_dir),
        ["src"],
        DEFAULT_MODEL,
        DEFAULT_MODEL,
    )
    assert observed_dev_calls[1] == (
        idea,
        run_id,
        str(store.run_dir),
        ["src"],
        SMALL_MODEL,
        SMALL_MODEL,
    )

    # All downstream stages preserved the exact idea, run_id, store, and live GroqClient
    for mock_ag in (m_req, m_des, m_tst, m_rev, m_doc):
        c = mock_ag.return_value.run.call_args.args[0]
        assert c.project_idea == idea
        assert c.run_id == run_id
        assert c.store.run_dir == store.run_dir
        assert type(c.llm_client) is GroqClient

    events = [
        json.loads(line)
        for line in (store.run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    start_ev = next(e for e in events if e["event_type"] == "pipeline_start")
    fb_ev = next(e for e in events if e["event_type"] == "fallback_model_attempt")
    assert start_ev["details"]["provider"] == "groq"
    assert start_ev["details"]["model"] == DEFAULT_MODEL
    assert fb_ev["details"]["provider"] == "groq"
    assert fb_ev["details"]["from_model"] == DEFAULT_MODEL
    assert fb_ev["details"]["to_model"] == SMALL_MODEL


def test_safe_models_and_tool_schemas_quota_hardening(tmp_path: Path):
    """SAFE_MODELS includes qwen/qwen3.8-27b and tool schemas omit internal approved/config args."""
    from config import SAFE_MODELS
    from tools.tool_registry import create_default_registry

    assert "qwen/qwen3.8-27b" in SAFE_MODELS

    cfg = _make_cfg(tmp_path, tmp_path)
    registry = create_default_registry(config=cfg)
    schemas = registry.get_groq_schemas()
    assert schemas
    for schema in schemas:
        props = schema["function"]["parameters"]["properties"]
        required = schema["function"]["parameters"]["required"]
        assert "approved" not in props
        assert "config" not in props
        assert "approved" not in required
        assert "config" not in required


def test_get_fallback_model_skips_exhausted_and_rate_limit_fallback(tmp_path: Path):
    """Fallback skips _exhausted_models and triggers on LLMRateLimitError when auto_fallback=True."""
    from agent.llm_client import LLMRateLimitError
    from devfactory.orchestrator.state import PipelineState

    store = ArtifactStore(run_id="run_fb_test", base_dir=tmp_path)
    el = EventLogger(run_id="run_fb_test", base_dir=tmp_path)
    cfg = _make_cfg(store.project_dir, tmp_path)
    with patch("agent.llm_client.Groq"):
        live_client = GroqClient(config=cfg)

    pipe = FactoryPipeline(
        config=PipelineConfig(
            idea="Build a Habit Tracker",
            run_id="run_fb_test",
            auto_fallback=True,
            enforce_live_provider=True,
        ),
        store=store,
        event_logger=el,
        llm_client=live_client,
        app_config=cfg,
    )
    pipe._exhausted_models.add(SMALL_MODEL)
    assert pipe._get_fallback_model(DEFAULT_MODEL) == "qwen/qwen3.8-27b"

    # Also verify non-TPD LLMRateLimitError triggers 1-shot fallback in _run_stage_with_recovery
    st = PipelineState(run_id="run_fb_test", idea="Build a Habit Tracker")
    pipe._state = st
    calls: list[str] = []

    def _stage_fn() -> tuple[bool, str | None]:
        current_model = pipe.llm_client.model_name
        calls.append(current_model)
        if current_model == DEFAULT_MODEL:
            raise LLMRateLimitError("TPM exhausted")
        return True, None

    ok, err_msg, quota_err, used_model = pipe._run_stage_with_recovery("development", _stage_fn)
    assert ok is True
    assert err_msg is None
    assert quota_err is None
    assert used_model == "qwen/qwen3.8-27b"
    assert calls == [DEFAULT_MODEL, "qwen/qwen3.8-27b"]


def test_resume_partial_development_skips_verified_files(tmp_path: Path):
    """Resuming a paused_quota Development stage preserves verified src files without regenerating them."""
    from agent.llm_client import LLMResponse, ToolCallRequest
    from devfactory.orchestrator.state import PipelineState, StageState

    run_id = "run_resume_dev_partial"
    store = ArtifactStore(run_id=run_id, base_dir=tmp_path)
    el = EventLogger(run_id=run_id, base_dir=tmp_path)
    cfg = _make_cfg(store.project_dir, tmp_path)
    with patch("agent.llm_client.Groq"):
        live_client = GroqClient(config=cfg)

    store.save_json(
        "requirements.json",
        {
            "app_name": "HabitTracker",
            "project_idea": "Build a habit tracker",
            "requirements": [
                {"id": "R-001", "title": "Create habit", "description": "Users create habits."}
            ],
        },
    )
    store.save_json(
        "manifest.json",
        {
            "app_name": "HabitTracker",
            "language": "python",
            "framework": "sqlite3",
            "files": ["src/models.py", "src/db.py"],
        },
    )

    # Pre-seed already-verified src/models.py on disk from paused run
    (store.project_dir / "src").mkdir(parents=True, exist_ok=True)
    models_file = store.project_dir / "src" / "models.py"
    original_models_code = (
        "from dataclasses import dataclass\n\n"
        "@dataclass\n"
        "class Habit:\n"
        "    name: str\n"
        "    frequency: str = 'daily'\n"
    )
    models_file.write_text(original_models_code, encoding="utf-8")

    st = PipelineState(run_id=run_id, idea="Build a habit tracker", status="paused_quota")
    st.stages["requirements"] = StageState(name="requirements", status="completed")
    st.stages["design"] = StageState(name="design", status="completed")
    st.stages["development"] = StageState(
        name="development",
        status="paused_quota",
        draft_artifacts=["project/src/models.py"],
    )
    st.save(store)

    generated_prompts: list[str] = []

    def _fake_chat(messages, **kwargs):
        if len(messages) == 2:
            generated_prompts.append(messages[-1]["content"])
            return LLMResponse(
                content=None,
                tool_calls=[
                    ToolCallRequest(
                        id="call_db_1",
                        tool_name="create_file",
                        arguments={
                            "filename": "src/db.py",
                            "content": (
                                '"""SQLite database connection helpers."""\n\n'
                                "import sqlite3\n\n"
                                "def get_connection(db_path: str = 'habits.db') -> sqlite3.Connection:\n"
                                '    """Open a SQLite connection."""\n'
                                "    return sqlite3.connect(db_path)\n"
                            ),
                        },
                    )
                ],
                finish_reason="tool_calls",
                model=DEFAULT_MODEL,
                prompt_tokens=30,
                completion_tokens=20,
                total_tokens=50,
            )
        return LLMResponse(
            content="Created src/db.py successfully.",
            model=DEFAULT_MODEL,
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
        )

    live_client.chat = MagicMock(side_effect=_fake_chat)

    pipe = FactoryPipeline(
        config=PipelineConfig(
            idea="Build a habit tracker",
            run_id=run_id,
            resume=True,
            enforce_live_provider=True,
        ),
        store=store,
        event_logger=el,
        llm_client=live_client,
        app_config=cfg,
    )

    pipe._state = st
    # Invoke _run_development_stage to verify resume_partial_files skips verified src/models.py
    with patch(
        "devfactory.orchestrator.pipeline.evaluate_gate_g3",
        return_value=GateResult(name="G3", passed=True, message="OK"),
    ):
        ok, err_msg = pipe._run_development_stage()
    assert ok is True
    assert err_msg is None
    assert models_file.read_text(encoding="utf-8") == original_models_code
    assert (store.project_dir / "src" / "db.py").exists()
    assert len(generated_prompts) == 1
    assert "Target File: src/db.py" in generated_prompts[0]
    assert "Target File: src/models.py" not in generated_prompts[0]


def test_verify_file_rejects_truncated_and_functionless_modules(tmp_path: Path):
    """_verify_file rejects truncated modules with zero defs or dangling bare identifiers."""
    dev = DeveloperAgent()
    proj = tmp_path / "project"
    src_dir = proj / "src"
    src_dir.mkdir(parents=True, exist_ok=True)

    (src_dir / "db.py").write_text('"""DB module."""\n\nDB_PATH: str\n', encoding="utf-8")
    ok_db, err_db = dev._verify_file("src/db.py", proj)
    assert ok_db is False
    assert err_db and "no functions or classes" in err_db

    (src_dir / "cli.py").write_text(
        '"""CLI."""\ndef build_parser():\n    x = 1\n    add\n',
        encoding="utf-8",
    )
    ok_cli, err_cli = dev._verify_file("src/cli.py", proj)
    assert ok_cli is False
    assert err_cli and "Truncated implementation" in err_cli

    # Valid FastAPI entrypoint with app = FastAPI(...) and app.include_router(...) is accepted
    (src_dir / "routers_auth.py").write_text(
        '"""Auth."""\n\nfrom fastapi import APIRouter\n\nrouter = APIRouter()\n\n\n'
        '@router.get("/ping")\ndef ping() -> dict:\n    """Ok."""\n    return {}\n',
        encoding="utf-8",
    )
    (src_dir / "main.py").write_text(
        '"""Main app."""\n\n'
        "from fastapi import FastAPI\n"
        "from src.routers_auth import router as auth_router\n\n"
        'app = FastAPI(title="Test API")\n'
        "app.include_router(auth_router)\n",
        encoding="utf-8",
    )
    ok_main, err_main = dev._verify_file("src/main.py", proj)
    assert ok_main is True, err_main

    # Bare FastAPI() without routers or functions is still rejected
    (src_dir / "empty_main.py").write_text(
        '"""Empty main."""\n\nfrom fastapi import FastAPI\n\napp = FastAPI(title="Empty")\n',
        encoding="utf-8",
    )
    ok_empty, err_empty = dev._verify_file("src/empty_main.py", proj)
    assert ok_empty is False
    assert err_empty and "no functions or classes" in err_empty


def test_explicit_llm_client_none_stays_offline_even_with_env_key(monkeypatch, tmp_path: Path):
    """Explicit llm_client=None with enforce_live_provider=False stays None even if GROQ_API_KEY is set."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_mock_env_key_1234567890")
    base_dir = tmp_path / "runs"
    pipe = FactoryPipeline(
        config=PipelineConfig(idea="Build API", run_id="run_explicit_none"),
        store=ArtifactStore(run_id="run_explicit_none", base_dir=base_dir),
        event_logger=EventLogger(run_id="run_explicit_none", base_dir=base_dir),
        llm_client=None,
    )
    assert pipe.llm_client is None

