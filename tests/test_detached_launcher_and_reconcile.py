"""Tests for detached UI pipeline launcher, heartbeat, interrupted reconciliation, and resume."""

import json
import os
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

from devfactory.artifacts.store import ArtifactStore
from devfactory.orchestrator.pipeline import (
    FactoryPipeline,
    PipelineConfig,
    _acquire_run_lock,
    _release_run_lock,
    reconcile_interrupted_run,
)
from devfactory.orchestrator.state import PipelineState
from devfactory.ui import app as ui_app


def _write_state(run_dir: Path, status: str = "in_progress", heartbeat_at: float | None = None) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    now = time.time()
    hb = now if heartbeat_at is None else heartbeat_at
    data = {
        "run_id": run_dir.name,
        "idea": "Build a test app",
        "status": status,
        "current_stage": "development",
        "stages": {
            "requirements": {"name": "requirements", "status": "completed", "gate_passed": True},
            "design": {"name": "design", "status": "completed", "gate_passed": True},
            "development": {"name": "development", "status": "in_progress"},
        },
        "created_at": now - 100,
        "updated_at": hb,
        "heartbeat_at": hb,
    }
    (run_dir / "state.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


def test_dead_pid_reconciles_to_interrupted(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_dead_pid"
    _write_state(run_dir, status="in_progress", heartbeat_at=time.time())
    (run_dir / ".run.lock").write_text(
        json.dumps({"pid": 999999, "token": "tok", "run_id": run_dir.name}),
        encoding="utf-8",
    )
    with patch("devfactory.orchestrator.pipeline._is_pid_running", return_value=False):
        res = reconcile_interrupted_run(run_dir)

    assert res is not None
    assert res["status"] == "interrupted"
    assert res["stop_reason"] == "Process ended before the stage finished (no active PID)"
    assert res["stages"]["requirements"]["status"] == "completed"
    assert not (run_dir / ".run.lock").exists()
    events = (run_dir / "events.jsonl").read_text(encoding="utf-8")
    assert "run_interrupted" in events


def test_live_pid_with_fresh_heartbeat_stays_in_progress(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_live_pid"
    _write_state(run_dir, status="in_progress", heartbeat_at=time.time())
    token = _acquire_run_lock(run_dir, run_dir.name)
    try:
        res = reconcile_interrupted_run(run_dir)
        assert res is None
        saved = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
        assert saved["status"] == "in_progress"
    finally:
        _release_run_lock(run_dir, token)


def test_stale_heartbeat_reconciles_to_interrupted(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_stale_hb"
    _write_state(run_dir, status="in_progress", heartbeat_at=time.time() - 120.0)
    token = _acquire_run_lock(run_dir, run_dir.name)
    try:
        res = reconcile_interrupted_run(run_dir, heartbeat_timeout_s=60.0)
        assert res is not None
        assert res["status"] == "interrupted"
        assert not (run_dir / ".run.lock").exists()
    finally:
        _release_run_lock(run_dir, token)


def test_resume_continues_at_first_unfinished_stage(tmp_path: Path) -> None:
    run_id = "run_resume_stage"
    store = ArtifactStore(run_id=run_id, base_dir=tmp_path)
    _write_state(store.run_dir, status="interrupted", heartbeat_at=time.time() - 120.0)

    cfg = PipelineConfig(
        idea="Build a test app",
        run_id=run_id,
        resume=True,
        llm_provider="groq",
    )
    fake_llm = MagicMock()
    pipeline = FactoryPipeline(config=cfg, store=store, llm_client=fake_llm)
    state = PipelineState.load(store)
    assert state is not None
    assert state.status == "interrupted"
    assert state.stages["requirements"].status == "completed"
    assert state.stages["design"].status == "completed"
    assert state.stages["development"].status == "in_progress"
    assert pipeline.config.resume is True


def test_ui_launcher_uses_popen_and_never_calls_pipeline_run(tmp_path: Path) -> None:
    fake_cfg = MagicMock()
    fake_cfg.model_name = "openai/gpt-oss-120b"
    fake_cfg.validate_api_key.return_value = None

    mock_proc = MagicMock()
    mock_proc.pid = 42424

    with (
        patch.object(ui_app, "load_config", return_value=fake_cfg),
        patch.object(ui_app.subprocess, "Popen", return_value=mock_proc) as mock_popen,
        patch.object(FactoryPipeline, "run", side_effect=AssertionError("must not call pipeline.run in UI")),
        patch.object(ui_app, "st") as mock_st,
    ):
        mock_st.session_state = {}
        proc = ui_app._execute_pipeline_from_ui(
            idea="Build a test app",
            run_id="run_popen_test",
            base_dir=tmp_path,
            model_name="openai/gpt-oss-120b",
            approve_stages=False,
            global_max_tokens=100000,
            resume=True,
        )

    assert proc is mock_proc
    mock_popen.assert_called_once()
    cmd = mock_popen.call_args[0][0]
    assert "factory.py" in cmd[1]
    assert "--resume" in cmd
    assert "run_popen_test" in cmd


def test_ui_launcher_blocks_duplicate_launch(tmp_path: Path) -> None:
    run_id = "run_dup_block"
    run_dir = tmp_path / run_id
    _write_state(run_dir, status="in_progress", heartbeat_at=time.time())
    token = _acquire_run_lock(run_dir, run_id)

    fake_cfg = MagicMock()
    fake_cfg.model_name = "openai/gpt-oss-120b"
    fake_cfg.validate_api_key.return_value = None

    try:
        with (
            patch.object(ui_app, "load_config", return_value=fake_cfg),
            patch.object(ui_app.subprocess, "Popen") as mock_popen,
            patch.object(ui_app, "st") as mock_st,
        ):
            mock_st.session_state = {}
            proc = ui_app._execute_pipeline_from_ui(
                idea="Build a test app",
                run_id=run_id,
                base_dir=tmp_path,
                model_name="openai/gpt-oss-120b",
                approve_stages=False,
                global_max_tokens=100000,
            )

        assert proc is None
        mock_popen.assert_not_called()
        mock_st.error.assert_called_once()
    finally:
        _release_run_lock(run_dir, token)
