"""AppTest smoke tests for DevFactory Streamlit dashboard across run states."""

import json
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "devfactory" / "ui" / "app.py")


def _write_fixture_run(base_dir: Path, run_id: str, status: str) -> None:
    run_dir = base_dir / run_id
    (run_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    (run_dir / "project").mkdir(parents=True, exist_ok=True)
    now = time.time()
    state = {
        "run_id": run_id,
        "idea": "Build a smoke test CLI",
        "status": status,
        "current_stage": "design" if status in {"paused_quota", "interrupted"} else "documentation",
        "stages": {
            "requirements": {
                "name": "requirements",
                "status": "completed",
                "gate_passed": True,
                "agent_invoked": True,
                "tokens": 1200,
                "duration": 2.5,
            },
            "design": {
                "name": "design",
                "status": "completed" if status == "completed" else status,
                "gate_passed": status == "completed",
                "agent_invoked": True,
                "tokens": 800,
                "duration": 1.5,
            },
        },
        "total_tokens": 2000,
        "total_duration": 4.0,
        "created_at": now - 10,
        "updated_at": now,
        "heartbeat_at": now,
    }
    (run_dir / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")


@pytest.mark.parametrize("mode", ["empty", "completed", "paused_quota", "interrupted"])
def test_dashboard_apptest_smoke(tmp_path: Path, mode: str) -> None:
    if mode != "empty":
        _write_fixture_run(tmp_path, f"run_{mode}", mode)

    with patch("devfactory.ui.app._RUNS_BASE_DIR", tmp_path, create=True):
        at = AppTest.from_file(APP_PATH, default_timeout=25)
        at.run()
        assert not at.exception
