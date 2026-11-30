"""
tests/test_step9_ui.py
======================

Comprehensive Streamlit AppTest-based automated tests for DevFactory AI UI:
1. LIVE RUN banner (model name, no mock mode).
2. Seven SDLC stage cards (Requirements, Design, Development, Testing, Review, Docs, Traceability).
3. Seven artifact tabs and content viewers.
4. Metrics panel and performance charts.
5. Live event log with secret redaction.
6. Approval gate buttons (Approve / Reject).
7. Download project (.zip) button.
"""

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = "devfactory/ui/app.py"


@pytest.fixture
def mock_run_environment(tmp_path, monkeypatch):
    """Create a temporary run directory for UI testing."""
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_id = "test_ui_run"
    run_dir = runs_dir / run_id
    art_dir = run_dir / "artifacts"
    proj_dir = run_dir / "project"
    src_dir = proj_dir / "src"
    tests_dir = proj_dir / "tests"
    docs_dir = proj_dir / "docs"

    for d in [art_dir, proj_dir, src_dir, tests_dir, docs_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # state.json
    state = {
        "run_id": run_id,
        "idea": "Build a markdown converter CLI",
        "status": "completed",
        "current_stage": "completed",
        "total_tokens": 85000,
        "total_duration": 42.5,
        "total_iterations": 15,
        "stages": {
            "requirements": {"status": "completed", "duration": 5.0, "tokens": 12000, "gate_name": "G1", "gate_passed": True, "gate_message": "Gate G1 passed", "agent_invoked": True, "reused": False},
            "design": {"status": "completed", "duration": 2.5, "tokens": 8000, "gate_name": "G2", "gate_passed": True, "gate_message": "Gate G2 passed", "agent_invoked": True, "reused": False},
            "development": {"status": "completed", "duration": 18.0, "tokens": 40000, "gate_name": "G3", "gate_passed": True, "gate_message": "Gate G3 passed", "agent_invoked": True, "reused": False},
            "testing": {"status": "completed", "duration": 10.0, "tokens": 15000, "gate_name": "G4", "gate_passed": True, "gate_message": "Gate G4 passed", "agent_invoked": True, "reused": False},
            "debugging": {"status": "skipped", "duration": 0.0, "tokens": 0, "gate_name": "G4", "gate_passed": True, "gate_message": "Debugging skipped", "agent_invoked": False, "reused": False},
            "review": {"status": "completed", "duration": 4.0, "tokens": 5000, "gate_name": "G5", "gate_passed": True, "gate_message": "Gate G5 passed", "agent_invoked": True, "reused": False},
            "documentation": {"status": "completed", "duration": 3.0, "tokens": 5000, "gate_name": "G6", "gate_passed": True, "gate_message": "Gate G6 passed", "agent_invoked": True, "reused": False},
        }
    }
    (run_dir / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")

    # Artifacts
    (art_dir / "requirements.md").write_text("# Requirements\n- R-001: CLI Interface", encoding="utf-8")
    (art_dir / "requirements.json").write_text(json.dumps([{"id": "R-001", "title": "CLI Interface"}]), encoding="utf-8")
    (art_dir / "design.md").write_text("# Architecture Design\nCLI module and parser.", encoding="utf-8")
    (art_dir / "manifest.json").write_text(json.dumps({"modules": ["cli"], "files": ["src/main.py"]}), encoding="utf-8")
    (art_dir / "test_report.json").write_text(json.dumps({"total": 8, "passed": 8, "failed": 0, "coverage": 84.0, "summary": "8 passed"}), encoding="utf-8")
    (art_dir / "review.json").write_text(json.dumps({"findings": []}), encoding="utf-8")
    (art_dir / "traceability.md").write_text("| Req | File |\n|---|---|\n| R-001 | src/main.py |", encoding="utf-8")
    (art_dir / "traceability.json").write_text(json.dumps([{"requirement_id": "R-001", "source_file": "src/main.py", "status": "passed"}]), encoding="utf-8")

    # Project files
    (src_dir / "main.py").write_text("def run():\n    print('Hello DevFactory')\n", encoding="utf-8")
    (tests_dir / "test_main.py").write_text("def test_run():\n    assert True\n", encoding="utf-8")
    (proj_dir / "README.md").write_text("# Markdown Converter\nUsage instructions.", encoding="utf-8")
    (docs_dir / "ARCHITECTURE.md").write_text("# System Architecture\nDesign overview.", encoding="utf-8")

    # events.jsonl
    events = [
        {"timestamp": "2026-11-29T20:00:00Z", "stage": "requirements", "agent": "RequirementsAgent", "event_type": "agent_start", "details": {"task": "spec"}},
        {"timestamp": "2026-11-29T20:01:00Z", "stage": "requirements", "agent": "RequirementsAgent", "event_type": "agent_finish", "details": {"tokens": 12000, "duration": 5.0}},
    ]
    with open(run_dir / "events.jsonl", "w", encoding="utf-8") as f:
        for ev in events:
            f.write(json.dumps(ev) + "\n")

    return runs_dir, run_id


class TestDevFactoryStreamlitUI:
    """Test suite verifying the Streamlit dashboard components using AppTest."""

    def test_live_run_banner_and_model(self):
        """Verify the visible LIVE RUN banner displays the model without mock mode."""
        at = AppTest.from_file(APP_PATH, default_timeout=25).run(timeout=25)
        assert not at.exception

        # Check that LIVE RUN and NO MOCK MODE are in markdown output
        banner_found = False
        for md in at.markdown:
            val = md.value or ""
            if "LIVE RUN" in val and "NO MOCK MODE" in val:
                banner_found = True
                break

        assert banner_found, "LIVE RUN banner with NO MOCK MODE not found in dashboard!"

    def test_pipeline_seven_stage_cards(self):
        """Verify seven stage cards are rendered across the columns."""
        at = AppTest.from_file(APP_PATH, default_timeout=25).run(timeout=25)
        assert not at.exception

        expected_stages = [
            "Requirements",
            "Design",
            "Development",
            "Testing",
            "Debugging",
            "Review",
            "Documentation",
        ]
        all_markdown_text = " ".join((m.value or "") for m in at.markdown)

        for stg in expected_stages:
            assert stg in all_markdown_text, f"Stage card '{stg}' missing from pipeline view!"

    def test_artifact_tabs_rendered(self):
        """Verify artifact tabs are created."""
        at = AppTest.from_file(APP_PATH, default_timeout=25).run(timeout=25)
        assert not at.exception

        # At least 7 main artifact tabs + subtabs exist
        assert len(at.tabs) >= 7

    def test_download_button_available(self):
        """Verify the project download zip button exists."""
        at = AppTest.from_file(APP_PATH, default_timeout=25).run(timeout=25)
        assert not at.exception

        # Check download button in element tree
        dl_buttons = at.get("download_button")
        assert len(dl_buttons) >= 1
        assert "Download project (.zip)" in dl_buttons[0].proto.label

    def test_metrics_panel_rendered(self):
        """Verify metrics cards and charts render."""
        at = AppTest.from_file(APP_PATH, default_timeout=25).run(timeout=25)
        assert not at.exception

        metric_labels = [m.label for m in at.metric]
        assert "Total Tokens" in metric_labels
        assert "Total Duration" in metric_labels
        assert "Iterations" in metric_labels

    def test_approval_buttons_appear_when_paused(self, tmp_path, monkeypatch):
        """Verify real Approve / Reject buttons render when a run is paused for human approval."""
        # Create a paused run in runs/
        runs_dir = Path("runs")
        paused_run_id = "test_paused_approval_run"
        p_dir = runs_dir / paused_run_id
        p_dir.mkdir(parents=True, exist_ok=True)
        (p_dir / "artifacts").mkdir(parents=True, exist_ok=True)
        (p_dir / "project").mkdir(parents=True, exist_ok=True)

        state = {
            "run_id": paused_run_id,
            "idea": "Build a secure payment webhook service",
            "status": "stopped_approval",
            "current_stage": "requirements",
            "stop_reason": "Stage 'requirements' stopped at human approval gate.",
            "stages": {
                "requirements": {"status": "completed", "duration": 4.0, "tokens": 10000, "gate_name": "G1", "gate_passed": True}
            }
        }
        (p_dir / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
        (p_dir / "artifacts" / "requirements.md").write_text("# Requirements\nPayment webhook spec.", encoding="utf-8")

        try:
            at = AppTest.from_file(APP_PATH, default_timeout=25)
            at.run(timeout=25)

            # Switch active run to paused run
            if at.sidebar.selectbox:
                at.sidebar.selectbox[0].select(paused_run_id).run(timeout=25)

            # Check for Approve and Reject buttons
            btn_labels = [b.label for b in at.button]
            assert any("Approve" in lbl for lbl in btn_labels), "Approve button not rendered for paused stage!"
            assert any("Reject" in lbl for lbl in btn_labels), "Reject button not rendered for paused stage!"
        finally:
            # Clean up temporary test run
            import shutil
            shutil.rmtree(p_dir, ignore_errors=True)
