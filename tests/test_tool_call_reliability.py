"""
tests/test_tool_call_reliability.py
==================================

Deterministic tests (no live network / Groq calls) verifying:
1. Valid create_file and UTF-8 chunked append_file writes.
2. Malformed JSON tool arguments (400 tool_use_failed JSON & XML, non-dict JSON).
3. Missing required arguments and argument type mismatches in ToolRegistry.
4. Invalid workspace paths (traversal, absolute path, null byte, directory target).
5. Large multi-chunk file generation via DeveloperAgent (create_file + append_file).
6. Partial development writes and resume recovery (valid files reused, truncated files repaired).
7. Malformed tool-call retry limits and duplicate malformed-request termination.
8. Quota exhaustion caching/non-repetition and checkpoint preservation.
9. Explicit per-stage model routing without switching between exhausted models.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import groq
import pytest

from agent.agent import CodeMateAgent
from agent.llm_client import DailyQuotaExceededError, GroqClient, LLMResponse, ToolCallRequest
from config import DEFAULT_MODEL, Config
from devfactory.agents.coding import create_developer_agent
from devfactory.artifacts.models import AgentOutcome
from devfactory.artifacts.store import ArtifactStore
from devfactory.observability.events import EventLogger
from devfactory.orchestrator.pipeline import FactoryPipeline, PipelineConfig
from tests.test_step13_pipeline_honest import (
    PASSING_TEST_REPORT,
    VALID_REVIEW_REPORT,
    _make_outcome,
    _write_valid_docs,
    _write_valid_manifest,
    _write_valid_requirements,
    _write_valid_review,
    _write_valid_tests_report,
)
from tools.file_tools import append_file, create_file
from tools.tool_registry import create_default_registry


def _make_cfg(workspace: Path) -> Config:
    return Config(
        groq_api_key="gsk_mock_valid_key_12345",
        model_name=DEFAULT_MODEL,
        max_iterations=10,
        execution_timeout_seconds=5,
        require_user_approval=False,
        workspace_dir=workspace,
        project_root=workspace,
        max_tool_output_chars=4000,
        max_history_messages=20,
    )


class TestFileToolsAndSchemaValidation:
    """Validate create_file, append_file, path jail, and schema checks."""

    def test_valid_create_and_chunked_append_utf8(self, tmp_path: Path):
        cfg = _make_cfg(tmp_path)
        res1 = create_file("src/module.py", "# -*- coding: utf-8 -*-\n\ndef part_one() -> str:\n    return 'café'\n", config=cfg)
        assert res1["success"] is True
        assert res1["bytes_written"] > 0

        res2 = append_file("src/module.py", "\ndef part_two() -> int:\n    return 42\n", config=cfg)
        assert res2["success"] is True
        written = (tmp_path / "src/module.py").read_text(encoding="utf-8")
        assert "part_one" in written
        assert "part_two" in written
        assert "café" in written

    def test_missing_filename_or_content_and_type_mismatches(self, tmp_path: Path):
        cfg = _make_cfg(tmp_path)
        registry = create_default_registry(cfg)

        missing_content = registry.dispatch("create_file", filename="src/a.py")
        assert missing_content["success"] is False
        assert "content" in missing_content["error"]

        missing_filename = registry.dispatch("create_file", content="x = 1\n")
        assert missing_filename["success"] is False
        assert "filename" in missing_filename["error"]

        empty_filename = registry.dispatch("create_file", filename="   ", content="x = 1\n")
        assert empty_filename["success"] is False
        assert "cannot be empty" in empty_filename["error"]

        bad_type = registry.dispatch("create_file", filename="src/a.py", content=12345)
        assert bad_type["success"] is False
        assert "must be a string" in bad_type["error"]

        bad_bool = registry.dispatch("create_file", filename="src/a.py", content="x=1", overwrite="yes")
        assert bad_bool["success"] is False
        assert "must be a boolean" in bad_bool["error"]

    def test_invalid_workspace_paths_rejected(self, tmp_path: Path):
        cfg = _make_cfg(tmp_path)
        for bad_path in ["../escape.py", "/etc/passwd", str(tmp_path / "abs.py"), "src/bad\x00.py", "."]:
            res = create_file(bad_path, "x = 1", config=cfg)
            assert res["success"] is False
            res_app = append_file(bad_path, "x = 1", config=cfg)
            assert res_app["success"] is False


class TestMalformedToolCallParsingAndRetries:
    """Verify GroqClient + CodeMateAgent handle malformed JSON and limit retries."""

    @patch("agent.llm_client.Groq")
    def test_xml_and_nondict_tool_calls_return_recoverable_errors(self, mock_groq_cls, tmp_path: Path):
        mock_instance = MagicMock()
        mock_groq_cls.return_value = mock_instance

        mock_res = MagicMock(status_code=400)
        mock_instance.chat.completions.create.side_effect = groq.BadRequestError(
            message=(
                "Error code: 400 - {'error': {'code': 'tool_use_failed', "
                "'failed_generation': '<tool_call>\\n<function=edit_file>\\n< parameter name=\"filename\">'}}"
            ),
            response=mock_res,
            body={"error": {"code": "tool_use_failed"}},
        )

        client = GroqClient(config=_make_cfg(tmp_path))
        resp = client.chat(messages=[{"role": "user", "content": "fix"}])
        assert resp.has_tool_calls is True
        assert resp.tool_calls[0].tool_name == "edit_file"
        assert resp.tool_calls[0].arguments["__error__"] == "malformed_json"

        # Non-dict JSON arguments on an otherwise valid completion must also return __error__
        tc = MagicMock()
        tc.id = "tc_1"
        tc.function.name = "create_file"
        tc.function.arguments = "[]"
        msg = MagicMock(content=None, tool_calls=[tc])
        raw_ok = MagicMock(
            choices=[MagicMock(message=msg, finish_reason="tool_calls")],
            model=DEFAULT_MODEL,
            usage=MagicMock(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )
        mock_instance.chat.completions.create.side_effect = None
        mock_instance.chat.completions.create.return_value = raw_ok
        resp2 = client.chat(messages=[{"role": "user", "content": "fix"}])
        assert resp2.tool_calls[0].arguments["__error__"] == "malformed_json"

    def test_agent_halts_on_duplicate_or_max_malformed_json_calls(self, tmp_path: Path):
        cfg = _make_cfg(tmp_path)
        mock_llm = MagicMock()
        mock_llm.format_tool_schema.return_value = []
        # Model repeats the exact same truncated malformed JSON call
        bad_tc = ToolCallRequest(
            id="call_bad",
            tool_name="create_file",
            arguments={
                "__error__": "malformed_json",
                "raw": '{"name": "create_file", "arguments": {"content": "trunc',
            },
        )
        mock_llm.chat.return_value = LLMResponse(
            content=None, tool_calls=[bad_tc], finish_reason="tool_calls", total_tokens=50
        )

        agent = CodeMateAgent(config=cfg, llm_client=mock_llm, auto_approve=True)
        result = agent.run("Create src/auth.py", max_iterations=10, register_plan_tools=False)

        assert result.success is False
        assert result.termination_reason == "malformed_tool_call"
        assert result.iterations == 2  # Halted immediately on duplicate instead of burning all 10 iterations

    def test_non_dict_tool_arguments_never_crash_dispatch(self, tmp_path: Path):
        cfg = _make_cfg(tmp_path)
        mock_llm = MagicMock()
        mock_llm.format_tool_schema.return_value = []
        mock_llm.chat.side_effect = [
            LLMResponse(
                content=None,
                tool_calls=[
                    ToolCallRequest(id="call_1", tool_name="create_file", arguments=["bad"]),  # type: ignore[arg-type]
                ],
                finish_reason="tool_calls",
                total_tokens=20,
            ),
            LLMResponse(content="Recovered cleanly.", tool_calls=[], finish_reason="stop", total_tokens=10),
        ]

        agent = CodeMateAgent(config=cfg, llm_client=mock_llm, auto_approve=True)
        result = agent.run("Create file", max_iterations=5, register_plan_tools=False)
        assert result.action_history[0].success is False
        assert "expected JSON object" in result.action_history[0].result["error"]


class TestLargeFileGenerationAndResumeRecovery:
    """Verify chunked DeveloperAgent writes and partial resume recovery."""

    def test_developer_agent_large_chunked_file_and_partial_resume(self, tmp_path: Path):
        base_dir = tmp_path / "runs"
        run_id = "run_chunked_resume"
        store = ArtifactStore(run_id=run_id, base_dir=base_dir)
        el = EventLogger(run_id=run_id, base_dir=base_dir)
        store.save_json(
            "manifest",
            {
                "modules": ["models", "service"],
                "files": ["src/models.py", "src/service.py"],
                "endpoints": [],
                "data_models": ["Item(id: int, name: str)"],
                "requirement_map": {"R-001": ["src/models.py", "src/service.py"]},
            },
        )
        store.save_markdown("design", "# Design\nLayered API.")

        # Pre-seed a valid src/models.py and a truncated invalid src/service.py (partial checkpoint)
        (store.project_dir / "src").mkdir(parents=True, exist_ok=True)
        (store.project_dir / "src/models.py").write_text(
            "from dataclasses import dataclass\n\n@dataclass\nclass Item:\n    id: int\n    name: str\n",
            encoding="utf-8",
        )
        (store.project_dir / "src/service.py").write_text(
            "from fastapi import HTTPAuthorizationCred",
            encoding="utf-8",
        )

        mock_llm = MagicMock()
        mock_llm.format_tool_schema.return_value = []
        # Only src/service.py should be invoked; chunk 1 via create_file(overwrite=True), chunk 2 via append_file
        mock_llm.chat.side_effect = [
            LLMResponse(
                content=None,
                tool_calls=[
                    ToolCallRequest(
                        id="c1",
                        tool_name="create_file",
                        arguments={
                            "filename": "src/service.py",
                            "overwrite": True,
                            "content": "from src.models import Item\n\ndef create_item(name: str) -> Item:\n    return Item(id=1, name=name)\n",
                        },
                    )
                ],
                finish_reason="tool_calls",
                total_tokens=100,
            ),
            LLMResponse(
                content=None,
                tool_calls=[
                    ToolCallRequest(
                        id="c2",
                        tool_name="append_file",
                        arguments={
                            "filename": "src/service.py",
                            "content": "\ndef list_items() -> list[Item]:\n    return [create_item('demo')]\n",
                        },
                    )
                ],
                finish_reason="tool_calls",
                total_tokens=90,
            ),
            LLMResponse(content="Done.", tool_calls=[], finish_reason="stop", total_tokens=20),
        ]

        agent = create_developer_agent()
        assert "append_file" in agent.spec.allowed_tools
        outcome = agent.run(
            {
                "run_id": run_id,
                "task": "Implement src files",
                "store": store,
                "stage": "development",
                "event_logger": el,
                "config": _make_cfg(store.project_dir),
                "llm_client": mock_llm,
                "project_idea": "Item catalog service",
                "state": {"resume_partial_files": True, "project_idea": "Item catalog service"},
            }
        )

        assert outcome.success is True
        assert outcome.per_file_metrics["src/models.py"]["status"] == "reused"
        assert outcome.per_file_metrics["src/service.py"]["verified"] is True
        svc_code = (store.project_dir / "src/service.py").read_text(encoding="utf-8")
        assert "def create_item" in svc_code and "def list_items" in svc_code


class TestQuotaExhaustionAndExplicitRouting:
    """Verify GroqClient/FactoryPipeline do not retry exhausted models and honor stage_models."""

    @patch("agent.llm_client.Groq")
    def test_groq_client_caches_tpd_exhaustion_without_repeated_calls(self, mock_groq_cls, tmp_path: Path):
        mock_instance = MagicMock()
        mock_groq_cls.return_value = mock_instance
        mock_res = MagicMock(status_code=429)
        mock_instance.chat.completions.create.side_effect = groq.RateLimitError(
            message="Rate limit reached on tokens per day (TPD): Limit 200000, Used 200000, Requested 3000. Please try again in 10m0s.",
            response=mock_res,
            body={"error": {"message": "TPD"}},
        )

        client = GroqClient(config=_make_cfg(tmp_path))
        with pytest.raises(DailyQuotaExceededError):
            client.chat(messages=[{"role": "user", "content": "one"}])
        with pytest.raises(DailyQuotaExceededError):
            client.chat(messages=[{"role": "user", "content": "two"}])
        # Second call on the already-exhausted model must not issue a second Groq API request
        assert mock_instance.chat.completions.create.call_count == 1

    def test_pipeline_respects_explicit_stage_routing_and_pauses_cleanly(self, tmp_path: Path):
        base_dir = tmp_path / "runs"
        run_id = "run_explicit_routing_quota"
        store = ArtifactStore(run_id=run_id, base_dir=base_dir)
        _write_valid_requirements(store)
        _write_valid_manifest(store)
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
        ):
            m_req.return_value.run.return_value = _make_outcome(100, artifacts={"requirements": {}})
            m_des.return_value.run.return_value = _make_outcome(100, artifacts={"manifest": {}})
            m_dev.return_value.run.side_effect = DailyQuotaExceededError(
                "TPD exhausted", limit=200000, used=200000, requested=3000, model="openai/gpt-oss-120b"
            )
            m_tst.return_value.run.return_value = _make_outcome(10, artifacts={})
            m_rev.return_value.run.return_value = _make_outcome(10, artifacts={})
            m_doc.return_value.run.return_value = _make_outcome(10, artifacts={})

            cfg = PipelineConfig(
                idea="Build a bookstore REST API",
                run_id=run_id,
                auto_fallback=False,
                use_stage_routing=True,
                stage_models={"development": "openai/gpt-oss-120b"},
                enforce_live_provider=False,
                llm_provider="mock",
            )
            app_cfg = _make_cfg(store.project_dir)
            state = FactoryPipeline(config=cfg, store=store, app_config=app_cfg).run()

        assert state.status == "paused_quota"
        assert state.current_stage == "development"
        assert m_req.call_args.kwargs["model"] == "openai/gpt-oss-20b"
        assert m_des.call_args.kwargs["model"] == "openai/gpt-oss-20b"
        assert m_dev.call_args.kwargs["model"] == "openai/gpt-oss-120b"
        assert m_dev.return_value.run.call_count == 1  # No repeated retry on exhausted model when auto_fallback=False
        assert m_tst.return_value.run.call_count == 0  # Testing never runs after quota pause
