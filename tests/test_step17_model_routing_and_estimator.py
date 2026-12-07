"""
tests/test_step17_model_routing_and_estimator.py
================================================

Mocked unit tests (no network, no real API key) covering:
1. Per-stage model routing in config (20b for requirements/design/docs, 120b for dev/debug/test/review).
2. Pipeline + CLI overrides, --resume preservation, and RUN_REPORT.md recording.
3. Benchmark-backed token cost estimator (benchmarks/eval_results.json) & Groq rate-limit header warnings.
"""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import groq

from agent.llm_client import DailyQuotaExceededError, GroqClient
from config import (
    DEFAULT_MODEL,
    SMALL_MODEL,
    STAGE_MODEL_ROUTING,
    Config,
    get_stage_model_map,
    parse_stage_model_overrides,
)
from devfactory.artifacts.models import AgentOutcome
from devfactory.artifacts.store import ArtifactStore
from devfactory.observability.cost_estimator import (
    estimate_run_token_range,
    evaluate_quota_warning,
)
from devfactory.observability.events import EventLogger
from devfactory.orchestrator.pipeline import FactoryPipeline, PipelineConfig
from factory import main as factory_cli_main
from tests.test_step13_pipeline_honest import (
    PASSING_TEST_REPORT,
    VALID_REVIEW_REPORT,
    _make_outcome,
    _write_valid_docs,
    _write_valid_manifest,
    _write_valid_requirements,
    _write_valid_review,
    _write_valid_src,
    _write_valid_tests_report,
)


class TestStageModelRoutingConfig:
    """Verify config stage routing defaults and override helpers."""

    def test_default_stage_routing_splits_small_and_strong_models(self):
        assert STAGE_MODEL_ROUTING["requirements"] == SMALL_MODEL
        assert STAGE_MODEL_ROUTING["design"] == SMALL_MODEL
        assert STAGE_MODEL_ROUTING["documentation"] == SMALL_MODEL
        assert STAGE_MODEL_ROUTING["development"] == DEFAULT_MODEL
        assert STAGE_MODEL_ROUTING["debugging"] == DEFAULT_MODEL

    def test_parse_and_apply_stage_overrides(self):
        overrides = parse_stage_model_overrides(
            "requirements=openai/gpt-oss-120b, invalid=foo, documentation=custom-doc"
        )
        assert overrides == {
            "requirements": "openai/gpt-oss-120b",
            "documentation": "custom-doc",
        }
        resolved = get_stage_model_map(
            default_model=DEFAULT_MODEL,
            stage_overrides=overrides,
            use_stage_routing=True,
        )
        assert resolved["requirements"] == "openai/gpt-oss-120b"
        assert resolved["design"] == SMALL_MODEL
        assert resolved["development"] == DEFAULT_MODEL
        assert resolved["documentation"] == "custom-doc"

        uniform = get_stage_model_map(default_model=SMALL_MODEL, use_stage_routing=False)
        assert all(mdl == SMALL_MODEL for mdl in uniform.values())


class TestPipelineRoutingAndReport:
    """Verify FactoryPipeline applies per-stage routing and records it in RUN_REPORT.md & CLI."""

    def test_pipeline_routes_stages_and_records_in_report(self, tmp_path):
        base_dir = tmp_path / "runs"
        run_id = "run_stage_routing_test"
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
            m_req.return_value.run.return_value = _make_outcome(tokens=500)
            m_des.return_value.run.return_value = _make_outcome(tokens=600)
            m_dev.return_value.run.return_value = _make_outcome(tokens=2500)
            m_tst.return_value.run.return_value = _make_outcome(
                tokens=800, artifacts={"test_report": PASSING_TEST_REPORT}
            )
            m_rev.return_value.run.return_value = _make_outcome(tokens=400)
            m_doc.return_value.run.return_value = _make_outcome(tokens=300)

            pipeline = FactoryPipeline(
                config=PipelineConfig(
                    idea="Build API",
                    run_id=run_id,
                    use_stage_routing=True,
                ),
                store=store,
                event_logger=el,
            )
            state = pipeline.run()

        assert state.status == "completed"
        assert m_req.call_args.kwargs["model"] == SMALL_MODEL
        assert m_des.call_args.kwargs["model"] == SMALL_MODEL
        assert m_dev.call_args.kwargs["model"] == DEFAULT_MODEL
        assert m_tst.call_args.kwargs["model"] == DEFAULT_MODEL
        assert m_rev.call_args.kwargs["model"] == DEFAULT_MODEL
        assert m_doc.call_args.kwargs["model"] == SMALL_MODEL

        assert state.stages["requirements"].model == SMALL_MODEL
        assert state.stages["development"].model == DEFAULT_MODEL
        assert state.stages["documentation"].model == SMALL_MODEL

        metrics_data = json.loads((store.run_dir / "metrics.json").read_text(encoding="utf-8"))
        assert metrics_data["model_routing"]["requirements"] == SMALL_MODEL
        assert metrics_data["model_routing"]["development"] == DEFAULT_MODEL

        report_md = (store.run_dir / "RUN_REPORT.md").read_text(encoding="utf-8")
        assert "## Model Routing" in report_md
        assert f"| `requirements` | {SMALL_MODEL} | {SMALL_MODEL} |" in report_md
        assert f"| `development` | {DEFAULT_MODEL} | {DEFAULT_MODEL} |" in report_md

    def test_routed_pipeline_preserves_tpd_fallback_and_resume(self, tmp_path):
        base_dir = tmp_path / "runs"
        run_id = "run_routed_tpd_resume"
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
        ):
            m_req.return_value.run.return_value = _make_outcome(tokens=300)
            m_des.return_value.run.return_value = _make_outcome(tokens=300)
            m_dev.return_value.run.side_effect = DailyQuotaExceededError(
                "TPD reached", limit=200000, used=199900, requested=1500
            )
            p1 = FactoryPipeline(
                config=PipelineConfig(
                    idea="Build API",
                    run_id=run_id,
                    use_stage_routing=True,
                    auto_fallback=False,
                ),
                store=store,
                event_logger=el,
            )
            st1 = p1.run()

        assert st1.status == "paused_quota"
        assert st1.stages["requirements"].model == SMALL_MODEL
        assert st1.stages["design"].model == SMALL_MODEL
        assert st1.stages["development"].model == DEFAULT_MODEL

        # --resume keeps routing active and skips completed 20b stages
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
            m_dev2.return_value.run.return_value = _make_outcome(tokens=1200)
            m_tst2.return_value.run.return_value = _make_outcome(
                tokens=400, artifacts={"test_report": PASSING_TEST_REPORT}
            )
            m_rev2.return_value.run.return_value = _make_outcome(tokens=300)
            m_doc2.return_value.run.return_value = _make_outcome(tokens=200)

            p2 = FactoryPipeline(
                config=PipelineConfig(
                    idea="Build API",
                    run_id=run_id,
                    resume=True,
                    use_stage_routing=True,
                ),
                store=ArtifactStore(run_id=run_id, base_dir=base_dir),
                event_logger=EventLogger(run_id=run_id, base_dir=base_dir),
            )
            st2 = p2.run()

        assert st2.status == "completed"
        assert m_req2.return_value.run.call_count == 0
        assert m_des2.return_value.run.call_count == 0
        assert m_dev2.call_args.kwargs["model"] == DEFAULT_MODEL
        assert m_doc2.call_args.kwargs["model"] == SMALL_MODEL

    def test_cli_stage_models_override_and_estimate_printed(self, tmp_path, capsys, monkeypatch):
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        captured_cfg = {}
        benchmark_path = Path(__file__).resolve().parent / "fixtures" / "eval_results.json"
        monkeypatch.setattr(
            "devfactory.observability.cost_estimator.DEFAULT_EVAL_RESULTS_PATH",
            benchmark_path,
        )

        def _fake_pipeline(config, store, app_config, llm_client):
            captured_cfg["config"] = config
            mock_p = MagicMock()
            mock_state = MagicMock()
            mock_state.status = "completed"
            mock_state.total_duration = 1.0
            mock_state.total_tokens = 100
            mock_state.total_iterations = 1
            mock_state.stop_reason = None
            mock_p.run.return_value = mock_state
            return mock_p

        with patch("factory.FactoryPipeline", side_effect=_fake_pipeline):
            rc = factory_cli_main(
                [
                    "run",
                    "Build a CLI",
                    "--base-dir",
                    str(tmp_path),
                    "--stage-models",
                    "requirements=openai/gpt-oss-120b,documentation=openai/gpt-oss-20b",
                ]
            )

        assert rc == 0
        out = capsys.readouterr().out
        assert "Est. Tokens:" in out
        assert "stage routing active" in out
        assert captured_cfg["config"].stage_models == {
            "requirements": "openai/gpt-oss-120b",
            "documentation": "openai/gpt-oss-20b",
        }


class TestBenchmarkEstimatorAndQuotaHeaders:
    """Verify benchmark estimate from eval_results.json and Groq header quota checks."""

    def test_estimate_uses_eval_results_and_warns_when_quota_low(self):
        benchmark_path = Path(__file__).resolve().parent / "fixtures" / "eval_results.json"
        est = estimate_run_token_range(
            eval_path=benchmark_path, stage_routing_enabled=True
        )
        assert est["has_benchmark"] is True
        assert est["benchmark_tokens"] == 99735
        assert est["low"] < 99735 < est["high"]
        assert est["small_model_high"] > 0
        assert est["strong_model_high"] < est["high"]

        low_warn = evaluate_quota_warning(est, {"x-ratelimit-remaining-tokens": "12000"})
        assert low_warn is not None
        assert "12,000" in low_warn

        ok_warn = evaluate_quota_warning(est, {"x-ratelimit-remaining-tokens": "195000"})
        assert ok_warn is None

    @patch("agent.llm_client.Groq")
    def test_fetch_rate_limit_headers_reads_raw_and_429_headers(self, mock_groq_cls, tmp_path):
        mock_instance = MagicMock()
        mock_groq_cls.return_value = mock_instance

        mock_raw = MagicMock()
        mock_raw.headers = {
            "x-ratelimit-limit-tokens": "200000",
            "x-ratelimit-remaining-tokens": "14500",
            "x-ratelimit-remaining-requests": "450",
        }
        mock_instance.chat.completions.with_raw_response.create.return_value = mock_raw

        cfg = Config(
            groq_api_key="gsk_mock_valid_key_12345",
            model_name=DEFAULT_MODEL,
            max_iterations=5,
            execution_timeout_seconds=5,
            require_user_approval=False,
            max_tool_output_chars=4000,
            max_history_messages=20,
            workspace_dir=tmp_path,
            project_root=tmp_path,
        )
        client = GroqClient(config=cfg)
        info = client.fetch_rate_limit_headers()
        assert info["remaining_tokens"] == 14500
        assert info["limit_tokens"] == 200000

        # Also verifies RateLimitError 429 header capture
        mock_res = MagicMock(
            status_code=429,
            headers={"x-ratelimit-remaining-tokens": "900", "x-ratelimit-limit-tokens": "200000"},
        )
        mock_instance.chat.completions.with_raw_response.create.side_effect = groq.RateLimitError(
            message="429 rate limit",
            response=mock_res,
            body={"error": {"message": "429"}},
        )
        info_429 = client.fetch_rate_limit_headers()
        assert info_429["remaining_tokens"] == 900
        # Silence unused import lint while confirming helper availability
        assert isinstance(_make_outcome(), AgentOutcome)

    def test_cli_resume_flag_with_and_without_run_subcommand(self, tmp_path, monkeypatch):
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        target_id = "run_job_portal_example_123"
        run_dir = tmp_path / target_id
        run_dir.mkdir(parents=True)
        (run_dir / "state.json").write_text(
            json.dumps({"run_id": target_id, "idea": "Job Portal System"}),
            encoding="utf-8",
        )

        captured_cfgs = []

        def _fake_pipeline(config, store, app_config, llm_client):
            captured_cfgs.append(config)
            mock_p = MagicMock()
            mock_state = MagicMock()
            mock_state.status = "completed"
            mock_state.total_duration = 1.0
            mock_state.total_tokens = 100
            mock_state.total_iterations = 1
            mock_state.stop_reason = None
            mock_p.run.return_value = mock_state
            return mock_p

        with patch("factory.FactoryPipeline", side_effect=_fake_pipeline):
            rc1 = factory_cli_main(
                [
                    "--resume",
                    "--run-id",
                    target_id,
                    "--model",
                    "openai/gpt-oss-120b",
                    "--base-dir",
                    str(tmp_path),
                ]
            )
            rc2 = factory_cli_main(
                [
                    "--resume",
                    target_id,
                    "--model",
                    "openai/gpt-oss-20b",
                    "--base-dir",
                    str(tmp_path),
                ]
            )
            rc3 = factory_cli_main(
                [
                    "run",
                    "--resume",
                    "--run-id",
                    target_id,
                    "--base-dir",
                    str(tmp_path),
                ]
            )
            rc4 = factory_cli_main(["--resume"])

        assert rc1 == 0
        assert rc2 == 0
        assert rc3 == 0
        assert rc4 == 1
        assert captured_cfgs[0].run_id == target_id
        assert captured_cfgs[0].resume is True
        assert captured_cfgs[0].idea == "Job Portal System"
        assert captured_cfgs[0].model_name == "openai/gpt-oss-120b"
        assert captured_cfgs[0].use_stage_routing is False
        assert captured_cfgs[1].run_id == target_id
        assert captured_cfgs[1].model_name == "openai/gpt-oss-20b"
        assert captured_cfgs[2].run_id == target_id
        assert captured_cfgs[2].use_stage_routing is True
