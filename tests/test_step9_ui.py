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

APP_PATH = str(Path(__file__).resolve().parent.parent / "devfactory" / "ui" / "app.py")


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

    def test_offline_demo_badge_and_default_token_run(self):
        """Verify offline demo badge appears for 0-token uninvoked runs and default picks newest token run."""
        at = AppTest.from_file(APP_PATH, default_timeout=25).run(timeout=25)
        assert not at.exception
        # If any run has total_tokens > 0, it is selected by default instead of run_library_api
        selected_default = at.sidebar.selectbox[0].value
        default_state = json.loads((Path("runs") / selected_default / "state.json").read_text(encoding="utf-8"))
        assert default_state.get("total_tokens", 0) > 0

        if (Path("runs") / "run_library_api").exists():
            at.sidebar.selectbox[0].select("run_library_api").run(timeout=25)
            assert not at.exception
            assert not at.sidebar.warning
            all_md = " ".join((m.value or "") for m in at.markdown)
            assert "Offline demo run (no LLM calls)" in all_md

        # A failed 0-token run must NOT be mislabelled as an offline demo run
        failed_zero = next(
            (
                d.name for d in Path("runs").iterdir()
                if d.is_dir()
                and (d / "state.json").exists()
                and json.loads((d / "state.json").read_text(encoding="utf-8")).get("status") == "failed"
                and json.loads((d / "state.json").read_text(encoding="utf-8")).get("total_tokens", 0) == 0
            ),
            None,
        )
        if failed_zero:
            at.sidebar.selectbox[0].select(failed_zero).run(timeout=25)
            assert not at.exception
            assert not at.sidebar.warning
            all_md = " ".join((m.value or "") for m in at.markdown)
            assert "Offline demo run (no LLM calls)" not in all_md

    def test_paused_quota_banner_resume_controls_and_disabled_launch(self):
        """Verify amber banner, Resume button/model box, safe model choices, and disabled Launch when paused_quota."""
        import shutil

        runs_dir = Path("runs")
        paused_run_id = "test_paused_quota_ui_run"
        p_dir = runs_dir / paused_run_id
        p_dir.mkdir(parents=True, exist_ok=True)
        (p_dir / "artifacts").mkdir(parents=True, exist_ok=True)
        (p_dir / "project").mkdir(parents=True, exist_ok=True)

        state = {
            "run_id": paused_run_id,
            "idea": "Build a URL shortener API",
            "status": "paused_quota",
            "current_stage": "design",
            "total_tokens": 12000,
            "stop_reason": (
                "Stage 'design' paused (daily token quota): Limit 200000, Used 199500, "
                "Requested 1800, try again in 5m25.728s"
            ),
            "stages": {
                "requirements": {
                    "status": "completed",
                    "duration": 4.0,
                    "tokens": 12000,
                    "gate_name": "G1",
                    "gate_passed": True,
                    "agent_invoked": True,
                },
                "design": {
                    "status": "paused_quota",
                    "duration": 1.0,
                    "tokens": 0,
                    "agent_invoked": True,
                },
            },
        }
        (p_dir / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
        (p_dir / "artifacts" / "requirements.md").write_text("# Requirements\n- R-001: Shorten URLs", encoding="utf-8")

        try:
            at = AppTest.from_file(APP_PATH, default_timeout=25).run(timeout=25)
            assert not at.exception

            at.sidebar.selectbox[0].select(paused_run_id).run(timeout=25)
            assert not at.exception

            warning_texts = [w.value for w in at.warning]
            assert any(
                "Groq daily token quota reached. Completed stages are saved. Resume later, or resume with another model"
                in txt
                for txt in warning_texts
            )

            btn_labels = [b.label for b in at.button]
            assert any("Resume Run (--resume)" in lbl for lbl in btn_labels)

            resume_inputs = [t for t in at.text_input if t.label == "Resume Model"]
            assert len(resume_inputs) == 1
            assert resume_inputs[0].value

            safe_selects = [s for s in at.selectbox if s.label == "Safe Model Choices"]
            assert len(safe_selects) == 1
            assert "openai/gpt-oss-120b" in safe_selects[0].options
            assert "openai/gpt-oss-20b" in safe_selects[0].options

            launch_btns = [b for b in at.sidebar.button if "Launch DevFactory AI Run" in b.label]
            assert len(launch_btns) == 1
            is_disabled = getattr(launch_btns[0], "disabled", None)
            if is_disabled is None:
                is_disabled = launch_btns[0].proto.disabled
            assert is_disabled is True
        finally:
            shutil.rmtree(p_dir, ignore_errors=True)

    def test_paused_quota_duration_rendered_and_draft_artifacts_warned(self):
        """Paused stage elapsed duration renders in metrics/chart and draft artifacts show draft warnings."""
        import shutil

        runs_dir = Path("runs")
        paused_run_id = "test_paused_duration_draft_ui"
        p_dir = runs_dir / paused_run_id
        (p_dir / "artifacts").mkdir(parents=True, exist_ok=True)
        (p_dir / "project").mkdir(parents=True, exist_ok=True)

        state = {
            "run_id": paused_run_id,
            "idea": "Build a URL shortener API",
            "status": "paused_quota",
            "current_stage": "testing",
            "total_tokens": 12000,
            "total_duration": 3.45,
            "stop_reason": "Stage 'testing' paused (daily token quota): Limit 200000",
            "stages": {
                "requirements": {
                    "status": "completed",
                    "duration": 2.0,
                    "tokens": 10000,
                    "gate_name": "G1",
                    "gate_passed": True,
                    "agent_invoked": True,
                    "model": "openai/gpt-oss-120b",
                    "artifact_status": "passed",
                },
                "testing": {
                    "status": "paused_quota",
                    "duration": 1.45,
                    "tokens": 2000,
                    "agent_invoked": True,
                    "model": "openai/gpt-oss-20b",
                    "artifact_status": "draft",
                    "draft_artifacts": ["artifacts/test_report.json"],
                },
            },
        }
        (p_dir / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
        (p_dir / "artifacts" / "requirements.md").write_text("# Reqs", encoding="utf-8")
        (p_dir / "artifacts" / "test_report.json").write_text(
            json.dumps({"total": 2, "passed": 2, "failed": 0, "coverage": 40.0, "summary": "draft run"}),
            encoding="utf-8",
        )

        try:
            at = AppTest.from_file(APP_PATH, default_timeout=25).run(timeout=25)
            at.sidebar.selectbox[0].select(paused_run_id).run(timeout=25)
            assert not at.exception

            all_info_texts = [i.value for i in at.info]
            assert "No duration recorded for stages." not in all_info_texts

            dur_metrics = [m.value for m in at.metric if m.label == "Total Duration"]
            assert dur_metrics and dur_metrics[0] != "0.00s"

            all_warnings = " ".join(w.value for w in at.warning)
            assert "Draft test artifacts" in all_warnings or "Draft test report" in all_warnings

            all_successes = " ".join(s.value for s in at.success)
            assert "All pytest tests passed successfully." not in all_successes
        finally:
            shutil.rmtree(p_dir, ignore_errors=True)


@pytest.fixture
def fixture_run_folders(tmp_path, monkeypatch):
    """Build isolated fixture folders for paused, failed, and completed runs."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_mock_ui_key_00000000000000000000")
    monkeypatch.chdir(tmp_path)
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Completed run (7/7 stages)
    comp_dir = runs_dir / "fixture_completed_run"
    for d in ("artifacts", "project/src", "project/tests", "project/docs"):
        (comp_dir / d).mkdir(parents=True, exist_ok=True)
    comp_state = {
        "run_id": "fixture_completed_run",
        "idea": "Build a bookmark REST API",
        "status": "completed",
        "current_stage": "documentation",
        "total_tokens": 42000,
        "total_duration": 18.5,
        "total_iterations": 10,
        "stages": {
            "requirements": {"status": "completed", "duration": 2.5, "tokens": 6000, "gate_name": "G1", "gate_passed": True, "agent_invoked": True, "model": "openai/gpt-oss-120b", "artifact_status": "passed"},
            "design": {"status": "completed", "duration": 2.0, "tokens": 5000, "gate_name": "G2", "gate_passed": True, "agent_invoked": True, "model": "openai/gpt-oss-120b", "artifact_status": "passed"},
            "development": {"status": "completed", "duration": 7.0, "tokens": 16000, "gate_name": "G3", "gate_passed": True, "agent_invoked": True, "model": "openai/gpt-oss-20b", "artifact_status": "passed"},
            "testing": {"status": "completed", "duration": 4.0, "tokens": 8000, "gate_name": "G4", "gate_passed": True, "agent_invoked": True, "model": "openai/gpt-oss-20b", "artifact_status": "passed"},
            "debugging": {"status": "skipped", "duration": 0.0, "tokens": 0, "gate_name": "G4", "gate_passed": True, "gate_message": "Debugging skipped: zero test failures", "agent_invoked": False},
            "review": {"status": "completed", "duration": 1.5, "tokens": 4000, "gate_name": "G5", "gate_passed": True, "agent_invoked": True, "model": "openai/gpt-oss-20b", "artifact_status": "passed"},
            "documentation": {"status": "completed", "duration": 1.5, "tokens": 3000, "gate_name": "G6", "gate_passed": True, "agent_invoked": True, "model": "openai/gpt-oss-20b", "artifact_status": "passed"},
        },
    }
    (comp_dir / "state.json").write_text(json.dumps(comp_state, indent=2), encoding="utf-8")
    (comp_dir / "artifacts" / "requirements.md").write_text("# Requirements\n- R-001: Bookmarks", encoding="utf-8")
    (comp_dir / "artifacts" / "requirements.json").write_text(json.dumps({"requirements": [{"id": "R-001"}]}), encoding="utf-8")
    (comp_dir / "artifacts" / "design.md").write_text("# Design\nFastAPI + SQLite", encoding="utf-8")
    (comp_dir / "artifacts" / "manifest.json").write_text(json.dumps({"files": ["src/app.py"]}), encoding="utf-8")
    (comp_dir / "artifacts" / "test_report.json").write_text(json.dumps({"total": 5, "passed": 5, "failed": 0, "coverage": 91.0, "summary": "5 passed"}), encoding="utf-8")
    (comp_dir / "artifacts" / "review.json").write_text(json.dumps({"findings": []}), encoding="utf-8")
    (comp_dir / "artifacts" / "traceability.md").write_text("| Req | File |\n|---|---|\n| R-001 | src/app.py |", encoding="utf-8")
    (comp_dir / "project" / "src" / "app.py").write_text("def ok():\n    return True\n", encoding="utf-8")
    (comp_dir / "project" / "tests" / "test_app.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    (comp_dir / "project" / "README.md").write_text("# Bookmarks API", encoding="utf-8")
    (comp_dir / "project" / "docs" / "ARCHITECTURE.md").write_text("# Architecture", encoding="utf-8")
    (comp_dir / "events.jsonl").write_text(
        json.dumps({"timestamp": "2026-12-01T10:00:00Z", "stage": "requirements", "agent": "RequirementsAgent", "event_type": "agent_finish", "details": {"tokens": 6000}}) + "\n",
        encoding="utf-8",
    )

    # 2. Failed run in requirements with draft requirements.md (Gate G1 not passed)
    fail_dir = runs_dir / "fixture_failed_run"
    (fail_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    (fail_dir / "project").mkdir(parents=True, exist_ok=True)
    fail_state = {
        "run_id": "fixture_failed_run",
        "idea": "Build a payments router",
        "status": "failed",
        "current_stage": "requirements",
        "total_tokens": 1500,
        "total_duration": 1.8,
        "stop_reason": "Stage 'requirements' failed: Gate G1 missing acceptance criteria",
        "stages": {
            "requirements": {
                "status": "failed",
                "duration": 1.8,
                "tokens": 1500,
                "gate_name": "G1",
                "gate_passed": False,
                "agent_invoked": True,
                "model": "openai/gpt-oss-120b",
                "artifact_status": "draft",
                "draft_artifacts": ["artifacts/requirements.md"],
            }
        },
    }
    (fail_dir / "state.json").write_text(json.dumps(fail_state, indent=2), encoding="utf-8")
    (fail_dir / "artifacts" / "requirements.md").write_text("# Partial Draft Reqs", encoding="utf-8")

    # 3. Paused quota run in design stage after requirements passed (1/7 stages passed)
    pause_dir = runs_dir / "fixture_paused_run"
    (pause_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    (pause_dir / "project").mkdir(parents=True, exist_ok=True)
    pause_state = {
        "run_id": "fixture_paused_run",
        "idea": "Build a URL shortener API",
        "status": "paused_quota",
        "current_stage": "design",
        "total_tokens": 9500,
        "total_duration": 5.2,
        "stop_reason": "Stage 'design' paused (daily token quota): Limit 200000, Used 199500",
        "stages": {
            "requirements": {
                "status": "completed",
                "duration": 3.1,
                "tokens": 8000,
                "gate_name": "G1",
                "gate_passed": True,
                "agent_invoked": True,
                "model": "openai/gpt-oss-120b",
                "artifact_status": "passed",
            },
            "design": {
                "status": "paused_quota",
                "duration": 2.1,
                "tokens": 1500,
                "gate_passed": None,
                "agent_invoked": True,
                "model": "openai/gpt-oss-120b",
                "artifact_status": "none",
            },
        },
    }
    (pause_dir / "state.json").write_text(json.dumps(pause_state, indent=2), encoding="utf-8")
    (pause_dir / "artifacts" / "requirements.md").write_text("# Requirements\n- R-001: Shorten", encoding="utf-8")
    (pause_dir / "artifacts" / "requirements.json").write_text(json.dumps({"requirements": [{"id": "R-001"}]}), encoding="utf-8")
    return runs_dir


class TestFixtureRunStatesUI:
    """AppTest coverage for paused, failed, and completed fixture runs."""

    def test_fixture_paused_run_dashboard(self, fixture_run_folders):
        at = AppTest.from_file(APP_PATH, default_timeout=25).run(timeout=25)
        at.sidebar.selectbox[0].select("fixture_paused_run").run(timeout=25)
        assert not at.exception

        all_md = " ".join((m.value or "") for m in at.markdown)
        assert "fixture_paused_run" in all_md
        assert "Stages Passed: <strong>1/7</strong>" in all_md
        assert "9,500" in all_md
        assert "5.20s" in all_md

        # Quota banner appears strictly once
        quota_warnings = [w for w in at.warning if "Groq daily token quota reached" in w.value]
        assert len(quota_warnings) == 1

        # Context-aware empty state on design/other tabs
        all_infos = " ".join((i.value or "") for i in at.info)
        assert "Not generated: the run paused in the design stage" in all_infos

        # Safe Model Choices dropdown updates Resume Model value
        safe_sb = next(s for s in at.selectbox if s.label == "Safe Model Choices")
        safe_sb.select("openai/gpt-oss-20b").run(timeout=25)
        assert not at.exception
        resume_inp = next(t for t in at.text_input if t.label == "Resume Model")
        assert resume_inp.value == "openai/gpt-oss-20b"

        # Live Event Log is inside a collapsed expander
        ev_expanders = [e for e in at.expander if "Live Event Log" in e.label]
        assert len(ev_expanders) == 1
        assert ev_expanders[0].proto.expanded is False

    def test_fixture_failed_run_dashboard(self, fixture_run_folders):
        at = AppTest.from_file(APP_PATH, default_timeout=25).run(timeout=25)
        at.sidebar.selectbox[0].select("fixture_failed_run").run(timeout=25)
        assert not at.exception

        all_md = " ".join((m.value or "") for m in at.markdown)
        assert "fixture_failed_run" in all_md
        assert "Stages Passed: <strong>0/7</strong>" in all_md
        assert "Draft (Gate G1 not passed)" in all_md

        # Failure banner appears strictly once
        assert len(at.error) == 1
        assert "Run FAILED" in at.error[0].value

        all_infos = " ".join((i.value or "") for i in at.info)
        assert "Not generated: the run failed in the requirements stage." in all_infos

    def test_fixture_completed_run_dashboard(self, fixture_run_folders):
        at = AppTest.from_file(APP_PATH, default_timeout=25).run(timeout=25)
        at.sidebar.selectbox[0].select("fixture_completed_run").run(timeout=25)
        assert not at.exception

        all_md = " ".join((m.value or "") for m in at.markdown)
        assert "fixture_completed_run" in all_md
        assert "Stages Passed: <strong>7/7</strong>" in all_md
        assert "42,000" in all_md
        assert "18.50s" in all_md
        assert "Draft (Gate G1 not passed)" not in all_md

        assert not at.error
        assert not any("Groq daily token quota reached" in w.value for w in at.warning)

        # Model usage table shows models per stage
        assert len(at.dataframe) >= 1
        ev_expanders = [e for e in at.expander if "Live Event Log" in e.label]
        assert len(ev_expanders) == 1

    def test_prelaunch_token_estimate_routing_and_low_quota_warning(self, fixture_run_folders):
        """Verify sidebar displays benchmark estimate, per-stage routing controls, and low-quota warning."""
        at = AppTest.from_file(APP_PATH, default_timeout=25)
        at.session_state["groq_rate_limit_headers"] = {
            "x-ratelimit-remaining-tokens": "5000",
            "x-ratelimit-limit-tokens": "200000",
        }
        at.run(timeout=25)
        assert not at.exception

        all_captions = " ".join((c.value or "") for c in at.sidebar.caption)
        assert "Est. tokens:" in all_captions
        assert "99,735" in all_captions

        routing_cbs = [c for c in at.sidebar.checkbox if "per-stage model routing" in c.label.lower()]
        assert len(routing_cbs) == 1
        assert routing_cbs[0].value is True

        req_sb = next(s for s in at.sidebar.selectbox if s.label == "Requirements Model")
        dev_sb = next(s for s in at.sidebar.selectbox if s.label == "Development Model")
        assert req_sb.value == "openai/gpt-oss-20b"
        assert dev_sb.value == "openai/gpt-oss-120b"

        quota_warns = [w.value for w in at.sidebar.warning if "Remaining Groq token quota" in w.value]
        assert len(quota_warns) == 1
        assert "5,000" in quota_warns[0]
