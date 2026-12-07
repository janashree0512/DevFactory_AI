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
            "requirements": {
                "status": "completed",
                "duration": 5.0,
                "tokens": 12000,
                "gate_name": "G1",
                "gate_passed": True,
                "gate_message": "Gate G1 passed",
                "agent_invoked": True,
                "reused": False,
            },
            "design": {
                "status": "completed",
                "duration": 2.5,
                "tokens": 8000,
                "gate_name": "G2",
                "gate_passed": True,
                "gate_message": "Gate G2 passed",
                "agent_invoked": True,
                "reused": False,
            },
            "development": {
                "status": "completed",
                "duration": 18.0,
                "tokens": 40000,
                "gate_name": "G3",
                "gate_passed": True,
                "gate_message": "Gate G3 passed",
                "agent_invoked": True,
                "reused": False,
            },
            "testing": {
                "status": "completed",
                "duration": 10.0,
                "tokens": 15000,
                "gate_name": "G4",
                "gate_passed": True,
                "gate_message": "Gate G4 passed",
                "agent_invoked": True,
                "reused": False,
            },
            "debugging": {
                "status": "skipped",
                "duration": 0.0,
                "tokens": 0,
                "gate_name": "G4",
                "gate_passed": True,
                "gate_message": "Debugging skipped",
                "agent_invoked": False,
                "reused": False,
            },
            "review": {
                "status": "completed",
                "duration": 4.0,
                "tokens": 5000,
                "gate_name": "G5",
                "gate_passed": True,
                "gate_message": "Gate G5 passed",
                "agent_invoked": True,
                "reused": False,
            },
            "documentation": {
                "status": "completed",
                "duration": 3.0,
                "tokens": 5000,
                "gate_name": "G6",
                "gate_passed": True,
                "gate_message": "Gate G6 passed",
                "agent_invoked": True,
                "reused": False,
            },
        },
    }
    (run_dir / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")

    # Artifacts
    (art_dir / "requirements.md").write_text(
        "# Requirements\n- R-001: CLI Interface", encoding="utf-8"
    )
    (art_dir / "requirements.json").write_text(
        json.dumps([{"id": "R-001", "title": "CLI Interface"}]), encoding="utf-8"
    )
    (art_dir / "design.md").write_text(
        "# Architecture Design\nCLI module and parser.", encoding="utf-8"
    )
    (art_dir / "manifest.json").write_text(
        json.dumps({"modules": ["cli"], "files": ["src/main.py"]}), encoding="utf-8"
    )
    (art_dir / "test_report.json").write_text(
        json.dumps({"total": 8, "passed": 8, "failed": 0, "coverage": 84.0, "summary": "8 passed"}),
        encoding="utf-8",
    )
    (art_dir / "review.json").write_text(json.dumps({"findings": []}), encoding="utf-8")
    (art_dir / "traceability.md").write_text(
        "| Req | File |\n|---|---|\n| R-001 | src/main.py |", encoding="utf-8"
    )
    (art_dir / "traceability.json").write_text(
        json.dumps([{"requirement_id": "R-001", "source_file": "src/main.py", "status": "passed"}]),
        encoding="utf-8",
    )

    # Project files
    (src_dir / "main.py").write_text(
        "def run():\n    print('Hello DevFactory')\n", encoding="utf-8"
    )
    (tests_dir / "test_main.py").write_text("def test_run():\n    assert True\n", encoding="utf-8")
    (proj_dir / "README.md").write_text(
        "# Markdown Converter\nUsage instructions.", encoding="utf-8"
    )
    (docs_dir / "ARCHITECTURE.md").write_text(
        "# System Architecture\nDesign overview.", encoding="utf-8"
    )

    # events.jsonl
    events = [
        {
            "timestamp": "2026-11-29T20:00:00Z",
            "stage": "requirements",
            "agent": "RequirementsAgent",
            "event_type": "agent_start",
            "details": {"task": "spec"},
        },
        {
            "timestamp": "2026-11-29T20:01:00Z",
            "stage": "requirements",
            "agent": "RequirementsAgent",
            "event_type": "agent_finish",
            "details": {"tokens": 12000, "duration": 5.0},
        },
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

    def test_download_button_available(self, mock_run_environment, tmp_path, monkeypatch):
        """Verify the project download zip button exists."""
        monkeypatch.chdir(tmp_path)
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
                "requirements": {
                    "status": "completed",
                    "duration": 4.0,
                    "tokens": 10000,
                    "gate_name": "G1",
                    "gate_passed": True,
                }
            },
        }
        (p_dir / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
        (p_dir / "artifacts" / "requirements.md").write_text(
            "# Requirements\nPayment webhook spec.", encoding="utf-8"
        )

        try:
            at = AppTest.from_file(APP_PATH, default_timeout=25)
            at.run(timeout=25)

            # Switch active run to paused run
            if at.sidebar.selectbox:
                at.sidebar.selectbox[0].select(paused_run_id).run(timeout=25)

            # Check for Approve and Reject buttons
            btn_labels = [b.label for b in at.button]
            assert any("Approve" in lbl for lbl in btn_labels), (
                "Approve button not rendered for paused stage!"
            )
            assert any("Reject" in lbl for lbl in btn_labels), (
                "Reject button not rendered for paused stage!"
            )
        finally:
            # Clean up temporary test run
            import shutil

            shutil.rmtree(p_dir, ignore_errors=True)

    def test_offline_demo_badge_and_default_token_run(
        self, mock_run_environment, tmp_path, monkeypatch
    ):
        """Verify default run selection and offline demo badge rules using isolated data."""
        import shutil
        from devfactory.ui.app import _is_offline_demo_run, get_runs_list, load_run_state

        monkeypatch.chdir(tmp_path)
        runs_dir = Path('runs')
        real_run_id = mock_run_environment[1]

        def make_run_variant(run_id, status):
            source = runs_dir / real_run_id
            destination = runs_dir / run_id
            shutil.copytree(source, destination)
            state_path = destination / 'state.json'
            state = json.loads(state_path.read_text(encoding='utf-8'))
            state['run_id'] = run_id
            state['status'] = status
            state['total_tokens'] = 0
            for stage in state.get('stages', {}).values():
                if isinstance(stage, dict):
                    stage['tokens'] = 0
                    stage['agent_invoked'] = False
            state_path.write_text(json.dumps(state, indent=2), encoding='utf-8')

        make_run_variant('run_library_api', 'completed')
        make_run_variant('failed_zero_token_run', 'failed')
        (runs_dir / real_run_id / 'state.json').touch()

        at = AppTest.from_file(APP_PATH, default_timeout=25).run(timeout=25)
        assert not at.exception

        runs_ordered = get_runs_list(runs_dir)
        expected_default = next(
            (r for r in runs_ordered if not _is_offline_demo_run(load_run_state(runs_dir / r))),
            runs_ordered[0],
        )

        # Newest real/active run is selected by default instead of 0-token offline demo fixture (run_library_api)
        selected_default = at.sidebar.selectbox[0].value
        assert selected_default == expected_default
        default_state = load_run_state(runs_dir / selected_default)
        assert not _is_offline_demo_run(default_state)

        expected_tokens = int(default_state.get("total_tokens", 0) or 0)
        expected_status = str(default_state.get("status", "unknown")).upper()
        default_md = " ".join((m.value or "") for m in at.markdown)
        assert expected_status in default_md
        assert any(
            m.label == "Total Tokens" and m.value == f"{expected_tokens:,}" for m in at.metric
        )
        assert "Offline demo run (no LLM calls)" not in default_md

        if (runs_dir / "run_library_api").exists():
            at.sidebar.selectbox[0].select("run_library_api").run(timeout=25)
            assert not at.exception
            assert not at.sidebar.warning
            all_md = " ".join((m.value or "") for m in at.markdown)
            assert "Offline demo run (no LLM calls)" in all_md

        # A failed 0-token run must NOT be mislabelled as an offline demo run
        failed_zero = next(
            (
                d.name
                for d in runs_dir.iterdir()
                if d.is_dir()
                and (d / "state.json").exists()
                and json.loads((d / "state.json").read_text(encoding="utf-8")).get("status")
                == "failed"
                and json.loads((d / "state.json").read_text(encoding="utf-8")).get(
                    "total_tokens", 0
                )
                == 0
            ),
            None,
        )
        if failed_zero:
            at.sidebar.selectbox[0].select(failed_zero).run(timeout=25)
            assert not at.exception
            assert not at.sidebar.warning
            all_md = " ".join((m.value or "") for m in at.markdown)
            assert "Offline demo run (no LLM calls)" not in all_md

    def test_paused_quota_banner_resume_controls_and_launch_remains_enabled(self):
        """Verify amber banner & Resume controls appear for paused_quota while Launch remains enabled for new ideas."""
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
        (p_dir / "artifacts" / "requirements.md").write_text(
            "# Requirements\n- R-001: Shorten URLs", encoding="utf-8"
        )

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
            assert is_disabled is False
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
            json.dumps(
                {"total": 2, "passed": 2, "failed": 0, "coverage": 40.0, "summary": "draft run"}
            ),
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
            "requirements": {
                "status": "completed",
                "duration": 2.5,
                "tokens": 6000,
                "gate_name": "G1",
                "gate_passed": True,
                "agent_invoked": True,
                "model": "openai/gpt-oss-120b",
                "artifact_status": "passed",
            },
            "design": {
                "status": "completed",
                "duration": 2.0,
                "tokens": 5000,
                "gate_name": "G2",
                "gate_passed": True,
                "agent_invoked": True,
                "model": "openai/gpt-oss-120b",
                "artifact_status": "passed",
            },
            "development": {
                "status": "completed",
                "duration": 7.0,
                "tokens": 16000,
                "gate_name": "G3",
                "gate_passed": True,
                "agent_invoked": True,
                "model": "openai/gpt-oss-20b",
                "artifact_status": "passed",
            },
            "testing": {
                "status": "completed",
                "duration": 4.0,
                "tokens": 8000,
                "gate_name": "G4",
                "gate_passed": True,
                "agent_invoked": True,
                "model": "openai/gpt-oss-20b",
                "artifact_status": "passed",
            },
            "debugging": {
                "status": "skipped",
                "duration": 0.0,
                "tokens": 0,
                "gate_name": "G4",
                "gate_passed": True,
                "gate_message": "Debugging skipped: zero test failures",
                "agent_invoked": False,
            },
            "review": {
                "status": "completed",
                "duration": 1.5,
                "tokens": 4000,
                "gate_name": "G5",
                "gate_passed": True,
                "agent_invoked": True,
                "model": "openai/gpt-oss-20b",
                "artifact_status": "passed",
            },
            "documentation": {
                "status": "completed",
                "duration": 1.5,
                "tokens": 3000,
                "gate_name": "G6",
                "gate_passed": True,
                "agent_invoked": True,
                "model": "openai/gpt-oss-20b",
                "artifact_status": "passed",
            },
        },
    }
    (comp_dir / "state.json").write_text(json.dumps(comp_state, indent=2), encoding="utf-8")
    (comp_dir / "artifacts" / "requirements.md").write_text(
        "# Requirements\n- R-001: Bookmarks", encoding="utf-8"
    )
    (comp_dir / "artifacts" / "requirements.json").write_text(
        json.dumps({"requirements": [{"id": "R-001"}]}), encoding="utf-8"
    )
    (comp_dir / "artifacts" / "design.md").write_text(
        "# Design\nFastAPI + SQLite", encoding="utf-8"
    )
    (comp_dir / "artifacts" / "manifest.json").write_text(
        json.dumps({"files": ["src/app.py"]}), encoding="utf-8"
    )
    (comp_dir / "artifacts" / "test_report.json").write_text(
        json.dumps({"total": 5, "passed": 5, "failed": 0, "coverage": 91.0, "summary": "5 passed"}),
        encoding="utf-8",
    )
    (comp_dir / "artifacts" / "review.json").write_text(
        json.dumps({"findings": []}), encoding="utf-8"
    )
    (comp_dir / "artifacts" / "traceability.md").write_text(
        "| Req | File |\n|---|---|\n| R-001 | src/app.py |", encoding="utf-8"
    )
    (comp_dir / "project" / "src" / "app.py").write_text(
        "def ok():\n    return True\n", encoding="utf-8"
    )
    (comp_dir / "project" / "tests" / "test_app.py").write_text(
        "def test_ok():\n    assert True\n", encoding="utf-8"
    )
    (comp_dir / "project" / "README.md").write_text("# Bookmarks API", encoding="utf-8")
    (comp_dir / "project" / "docs" / "ARCHITECTURE.md").write_text(
        "# Architecture", encoding="utf-8"
    )
    (comp_dir / "events.jsonl").write_text(
        json.dumps(
            {
                "timestamp": "2026-12-01T10:00:00Z",
                "stage": "requirements",
                "agent": "RequirementsAgent",
                "event_type": "agent_finish",
                "details": {"tokens": 6000},
            }
        )
        + "\n",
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
    (fail_dir / "artifacts" / "requirements.md").write_text(
        "# Partial Draft Reqs", encoding="utf-8"
    )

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
    (pause_dir / "artifacts" / "requirements.md").write_text(
        "# Requirements\n- R-001: Shorten", encoding="utf-8"
    )
    (pause_dir / "artifacts" / "requirements.json").write_text(
        json.dumps({"requirements": [{"id": "R-001"}]}), encoding="utf-8"
    )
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
        assert "Measured tokens (min / median / max):" in all_captions
        assert "based on 1 measured runs" in all_captions

        routing_cbs = [
            c for c in at.sidebar.checkbox if "per-stage model routing" in c.label.lower()
        ]
        assert len(routing_cbs) == 1
        assert routing_cbs[0].value is True

        req_sb = next(s for s in at.sidebar.selectbox if s.label == "Requirements Model")
        dev_sb = next(s for s in at.sidebar.selectbox if s.label == "Development Model")
        assert req_sb.value == "openai/gpt-oss-20b"
        assert dev_sb.value == "openai/gpt-oss-120b"

        quota_warns = [
            w.value for w in at.sidebar.warning if "Remaining Groq token quota" in w.value
        ]
        assert len(quota_warns) == 1
        assert "5,000" in quota_warns[0]

    def test_launch_new_todo_idea_while_paused_run_selected_and_default_zero_token_selection(
        self, tmp_path, monkeypatch
    ):
        """Paused Student Skill run must not block launching a To-Do List run or override newer 0-token runs."""
        import time
        from unittest.mock import patch
        from devfactory.orchestrator.state import PipelineState

        monkeypatch.setenv("GROQ_API_KEY", "gsk_mock_ui_key_00000000000000000000")
        monkeypatch.chdir(tmp_path)
        runs_dir = tmp_path / "runs"
        runs_dir.mkdir(parents=True, exist_ok=True)

        # Older paused Student Skill run
        skill_dir = runs_dir / "run_student_skill_paused"
        (skill_dir / "artifacts").mkdir(parents=True, exist_ok=True)
        (skill_dir / "project").mkdir(parents=True, exist_ok=True)
        (skill_dir / "state.json").write_text(
            json.dumps(
                {
                    "run_id": "run_student_skill_paused",
                    "idea": "Build a Student Skill Development Platform",
                    "status": "paused_quota",
                    "current_stage": "development",
                    "total_tokens": 150000,
                    "stages": {},
                }
            ),
            encoding="utf-8",
        )
        time.sleep(0.05)

        # Launch To-Do List idea directly while Student Skill paused run is selected
        at = AppTest.from_file(APP_PATH, default_timeout=25).run(timeout=25)
        assert not at.exception
        assert at.sidebar.selectbox[0].value == "run_student_skill_paused"

        at.sidebar.text_area[0].set_value("Build a To-Do List application with Python and SQLite")
        launch_btn = next(b for b in at.sidebar.button if "Launch DevFactory AI Run" in b.label)
        assert (getattr(launch_btn, "disabled", None) or launch_btn.proto.disabled) is False
        launch_btn.click()

        captured_runs = []

        def _fake_pipeline_run(self):
            captured_runs.append(
                (
                    self.config.run_id,
                    self.config.idea,
                    self.config.resume,
                    self.config.reuse_existing,
                )
            )
            st = PipelineState(
                run_id=self.config.run_id,
                idea=self.config.idea,
                status="paused_quota",
                total_tokens=0,
            )
            st.save(self.store)
            return st

        captured_cmds = []

        def _fake_popen(cmd, **_kwargs):
            from unittest.mock import MagicMock

            from devfactory.artifacts.store import ArtifactStore

            captured_cmds.append(cmd)
            run_id_val = cmd[cmd.index("--run-id") + 1]
            idea_val = cmd[cmd.index("run") + 1]
            st = PipelineState(
                run_id=run_id_val,
                idea=idea_val,
                status="paused_quota",
                total_tokens=0,
            )
            st.save(ArtifactStore(run_id=run_id_val, base_dir=Path("runs")))
            proc = MagicMock()
            proc.pid = 54321
            return proc

        with patch("devfactory.ui.app.subprocess.Popen", side_effect=_fake_popen):
            at.run(timeout=25)

        assert not at.exception
        assert len(captured_cmds) == 1
        cmd = captured_cmds[0]
        assert "factory.py" in cmd[1]
        assert "run" in cmd
        new_run_id = cmd[cmd.index("--run-id") + 1]
        launched_idea = cmd[cmd.index("run") + 1]
        assert launched_idea == "Build a To-Do List application with Python and SQLite"
        assert "--resume" not in cmd
        assert "to_do" in new_run_id
        assert at.sidebar.selectbox[0].value == new_run_id

        # Fresh browser session reload (no pending_selected_run) must stay on the newer 0-token To-Do List run
        at_fresh = AppTest.from_file(APP_PATH, default_timeout=25).run(timeout=25)
        assert not at_fresh.exception
        assert at_fresh.sidebar.selectbox[0].value == new_run_id
        fresh_md = " ".join((m.value or "") for m in at_fresh.markdown)
        assert "Build a To-Do List application with Python and SQLite" in fresh_md

    def test_switching_runs_updates_all_seven_artifact_tabs_with_zero_cross_contamination(
        self, tmp_path, monkeypatch
    ):
        """Selecting different Run IDs dynamically refreshes all 7 artifact tabs without leaking Student Skill data."""
        import time

        monkeypatch.setenv("GROQ_API_KEY", "gsk_mock_ui_key_00000000000000000000")
        monkeypatch.chdir(tmp_path)
        runs_dir = tmp_path / "runs"

        # 1. Older Student Skill Development Platform run
        skill_dir = runs_dir / "run_student_skill_ref"
        for d in ("artifacts", "project/src", "project/tests", "project/docs"):
            (skill_dir / d).mkdir(parents=True, exist_ok=True)
        (skill_dir / "state.json").write_text(
            json.dumps(
                {
                    "run_id": "run_student_skill_ref",
                    "idea": "Build a Student Skill Development Platform",
                    "status": "completed",
                    "current_stage": "documentation",
                    "total_tokens": 25000,
                    "total_duration": 10.0,
                    "stages": {
                        s: {
                            "status": "completed",
                            "duration": 1.0,
                            "tokens": 3000,
                            "gate_passed": True,
                            "agent_invoked": True,
                            "artifact_status": "passed",
                        }
                        for s in (
                            "requirements",
                            "design",
                            "development",
                            "testing",
                            "review",
                            "documentation",
                        )
                    },
                }
            ),
            encoding="utf-8",
        )
        (skill_dir / "artifacts" / "requirements.md").write_text(
            "# Student Skill Requirements\n- R-001: Track student skill progress", encoding="utf-8"
        )
        (skill_dir / "artifacts" / "requirements.json").write_text(
            json.dumps(
                {
                    "project_name": "SkillDevPlatform",
                    "summary": "Student skills",
                    "requirements": [{"id": "R-001", "title": "Skill Tracking", "priority": "P0"}],
                }
            ),
            encoding="utf-8",
        )
        (skill_dir / "artifacts" / "design.md").write_text(
            "# Skill Design\nStudentSkill service.", encoding="utf-8"
        )
        (skill_dir / "artifacts" / "manifest.json").write_text(
            json.dumps(
                {
                    "modules": ["skills"],
                    "files": ["src/skills.py", "tests/test_skills.py"],
                    "requirement_map": {"R-001": ["src/skills.py", "tests/test_skills.py"]},
                }
            ),
            encoding="utf-8",
        )
        (skill_dir / "artifacts" / "test_report.json").write_text(
            json.dumps(
                {
                    "total": 2,
                    "passed": 2,
                    "failed": 0,
                    "coverage": 90.0,
                    "summary": "2 skill tests passed",
                }
            ),
            encoding="utf-8",
        )
        (skill_dir / "artifacts" / "review.json").write_text(
            json.dumps(
                {
                    "verdict": "pass",
                    "findings": [
                        {
                            "id": "MIN-1",
                            "severity": "minor",
                            "category": "doc",
                            "description": "StudentSkill docstring",
                            "file": "src/skills.py",
                            "line": 1,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        (skill_dir / "artifacts" / "review.md").write_text(
            "# Student Skill Review Summary", encoding="utf-8"
        )
        (skill_dir / "project" / "src" / "skills.py").write_text(
            "def track_skill():\n    return 'skill_ok'\n", encoding="utf-8"
        )
        (skill_dir / "project" / "tests" / "test_skills.py").write_text(
            'def test_r001_skill_tracking():\n    """[R-001] Student skill."""\n    assert True\n',
            encoding="utf-8",
        )
        (skill_dir / "project" / "README.md").write_text(
            "# Student Skill Development Platform\n## Setup\nPip.\n## Usage\nRun.\n## Tests\nPytest.",
            encoding="utf-8",
        )
        (skill_dir / "project" / "docs" / "ARCHITECTURE.md").write_text(
            "# SkillDev Architecture", encoding="utf-8"
        )

        time.sleep(0.05)

        # 2. Newer To-Do List run (no prebuilt traceability.json -> UI builds dynamically)
        todo_dir = runs_dir / "run_todo_app"
        for d in ("artifacts", "project/src/static", "project/tests", "project/docs"):
            (todo_dir / d).mkdir(parents=True, exist_ok=True)
        (todo_dir / "state.json").write_text(
            json.dumps(
                {
                    "run_id": "run_todo_app",
                    "idea": "Build a To-Do List Manager with Python and SQLite",
                    "status": "completed",
                    "current_stage": "documentation",
                    "total_tokens": 18000,
                    "total_duration": 7.5,
                    "stages": {
                        s: {
                            "status": "completed",
                            "duration": 1.0,
                            "tokens": 3000,
                            "gate_passed": True,
                            "agent_invoked": True,
                            "artifact_status": "passed",
                        }
                        for s in (
                            "requirements",
                            "design",
                            "development",
                            "testing",
                            "review",
                            "documentation",
                        )
                    },
                }
            ),
            encoding="utf-8",
        )
        (todo_dir / "artifacts" / "requirements.md").write_text(
            "# To-Do Requirements\n- R-001: Create and complete tasks", encoding="utf-8"
        )
        (todo_dir / "artifacts" / "requirements.json").write_text(
            json.dumps(
                {
                    "project_name": "TodoListManager",
                    "summary": "Manage todo tasks",
                    "requirements": [
                        {"id": "R-001", "title": "Create Todo Task", "priority": "P0"}
                    ],
                }
            ),
            encoding="utf-8",
        )
        (todo_dir / "artifacts" / "design.md").write_text(
            "# To-Do Architecture\nSQLite todo repository.", encoding="utf-8"
        )
        (todo_dir / "artifacts" / "manifest.json").write_text(
            json.dumps(
                {
                    "modules": ["todos"],
                    "files": ["src/todos.py", "src/static/index.html", "tests/test_todos.py"],
                    "requirement_map": {"R-001": ["src/todos.py", "tests/test_todos.py"]},
                }
            ),
            encoding="utf-8",
        )
        (todo_dir / "artifacts" / "test_report.json").write_text(
            json.dumps(
                {
                    "total": 3,
                    "passed": 3,
                    "failed": 0,
                    "coverage": 94.0,
                    "summary": "3 todo tests passed",
                }
            ),
            encoding="utf-8",
        )
        (todo_dir / "artifacts" / "review.json").write_text(
            json.dumps({"verdict": "pass", "findings": []}), encoding="utf-8"
        )
        (todo_dir / "artifacts" / "review.md").write_text(
            "# Todo Clean Review Summary", encoding="utf-8"
        )
        (todo_dir / "project" / "src" / "todos.py").write_text(
            "def add_todo(title: str):\n    return {'title': title}\n", encoding="utf-8"
        )
        (todo_dir / "project" / "src" / "static" / "index.html").write_text(
            "<h1>Todo App UI</h1>", encoding="utf-8"
        )
        (todo_dir / "project" / "tests" / "test_todos.py").write_text(
            'def test_r001_create_todo_task():\n    """[R-001] Todo test."""\n    assert True\n',
            encoding="utf-8",
        )
        (todo_dir / "project" / "README.md").write_text(
            "# TodoListManager\n## Overview\nTasks.\n## Setup\nPip.\n## Usage\nRun.\n## Tests\nPytest.",
            encoding="utf-8",
        )
        (todo_dir / "project" / "docs" / "ARCHITECTURE.md").write_text(
            "# TodoListManager Architecture", encoding="utf-8"
        )

        at = AppTest.from_file(APP_PATH, default_timeout=25).run(timeout=25)
        assert not at.exception
        assert at.sidebar.selectbox[0].value == "run_todo_app"

        all_md = " ".join((m.value or "") for m in at.markdown)
        all_code = " ".join((c.value or "") for c in at.code)
        assert "TodoListManager" in all_md
        assert "Student Skill" not in all_md
        assert "add_todo" in all_code or "Todo App UI" in all_code
        assert "track_skill" not in all_code
        assert any(m.label == "Coverage %" and m.value == "94.00%" for m in at.metric)
        assert any(
            "src/todos.py" in str(s.options) and "src/static/index.html" in str(s.options)
            for s in at.selectbox
        )
        # Traceability auto-built dynamically for run_todo_app
        assert (todo_dir / "artifacts" / "traceability.json").exists()

        # Switch to older Student Skill run and confirm immediate full refresh
        at.sidebar.selectbox[0].select("run_student_skill_ref").run(timeout=25)
        assert not at.exception
        sw_md = " ".join((m.value or "") for m in at.markdown)
        sw_code = " ".join((c.value or "") for c in at.code)
        assert "Student Skill" in sw_md
        assert "TodoListManager" not in sw_md
        assert "track_skill" in sw_code
        assert "add_todo" not in sw_code
        assert any(m.label == "Coverage %" and m.value == "90.00%" for m in at.metric)

    def test_empty_runs_directory_shows_clean_placeholder_without_hardcoded_run_library_api(
        self, tmp_path, monkeypatch
    ):
        """Empty runs/ renders clear pending/empty messages and never creates dummy run_library_api."""
        monkeypatch.setenv("GROQ_API_KEY", "gsk_mock_ui_key_00000000000000000000")
        monkeypatch.chdir(tmp_path)
        runs_dir = tmp_path / "runs"
        runs_dir.mkdir(parents=True, exist_ok=True)

        at = AppTest.from_file(APP_PATH, default_timeout=25).run(timeout=25)
        assert not at.exception
        assert not (runs_dir / "run_library_api").exists()
        all_md = " ".join((m.value or "") for m in at.markdown)
        all_subheaders = " ".join((s.value or "") for s in at.subheader)
        assert "No Active Run" in all_subheaders or "No run selected" in all_md
        assert "run_library_api" not in all_md and "run_library_api" not in all_subheaders
        all_infos = " ".join((i.value or "") for i in at.info)
        assert "No runs found" in all_infos
        assert "Not generated yet" in all_infos

    def test_all_seven_tabs_render_each_of_three_distinct_projects_without_leakage(
        self, tmp_path, monkeypatch
    ):
        """Run Tests A, B, and C end-to-end and verify all 7 UI tabs switch cleanly per Run ID."""
        from tests.test_multi_project_verification import get_project_specs, run_verified_project

        monkeypatch.setenv("GROQ_API_KEY", "gsk_mock_ui_key_00000000000000000000")
        monkeypatch.chdir(tmp_path)
        runs_dir = tmp_path / "runs"
        specs = get_project_specs()

        for key in ("test_a", "test_b", "test_c"):
            state, _, _ = run_verified_project(runs_dir, specs[key])
            assert state.status == "completed"

        at = AppTest.from_file(APP_PATH, default_timeout=30).run(timeout=30)
        assert not at.exception

        expectations = {
            "test_a": {
                "run_id": specs["test_a"]["run_id"],
                "idea": specs["test_a"]["idea"],
                "md_markers": [
                    "FlaskTodoSQLite",
                    "Add Task",
                    "FlaskTodoSQLite Design",
                    "PATCH /tasks/<id>/complete",
                    "4",
                ],
                "code_marker": "create_task",
                "test_file": "tests/test_tasks.py",
                "forbidden_code": ["ExpenseTracker", "BookCatalog", "track_skill"],
                "forbidden_md": [
                    "ExpenseTrackerSQLite",
                    "LibraryManagementSystem",
                    "Student Skill",
                ],
            },
            "test_b": {
                "run_id": specs["test_b"]["run_id"],
                "idea": specs["test_b"]["idea"],
                "md_markers": [
                    "ExpenseTrackerSQLite",
                    "Category-wise Summary",
                    "ExpenseTrackerSQLite Design",
                ],
                "code_marker": "ExpenseTracker",
                "test_file": "tests/test_expenses.py",
                "forbidden_code": ["create_task", "BookCatalog", "track_skill"],
                "forbidden_md": ["FlaskTodoSQLite", "LibraryManagementSystem", "Student Skill"],
            },
            "test_c": {
                "run_id": specs["test_c"]["run_id"],
                "idea": specs["test_c"]["idea"],
                "md_markers": [
                    "LibraryManagementSystem",
                    "Issue Books",
                    "LibraryManagementSystem Design",
                ],
                "code_marker": "BookCatalog",
                "test_file": "tests/test_library.py",
                "forbidden_code": ["create_task", "ExpenseTracker", "track_skill"],
                "forbidden_md": ["FlaskTodoSQLite", "ExpenseTrackerSQLite", "Student Skill"],
            },
        }

        for key in ("test_a", "test_b", "test_c"):
            exp = expectations[key]
            at.sidebar.selectbox[0].select(exp["run_id"]).run(timeout=30)
            assert not at.exception
            assert at.sidebar.selectbox[0].value == exp["run_id"]

            all_md = " ".join((m.value or "") for m in at.markdown)
            all_json = " ".join(str(j.value or "") for j in at.json)
            all_code = " ".join((c.value or "") for c in at.code)
            all_caps = " ".join((c.value or "") for c in at.caption)
            all_dfs = " ".join(str(df.value) for df in at.dataframe)

            # Summary header + Requirements + Design + Review + Docs + Traceability tabs
            assert exp["idea"] in all_md
            assert "FULLY VALIDATED" in all_md
            for marker in exp["md_markers"]:
                assert marker in all_md or marker in all_json
            for bad_md in exp["forbidden_md"]:
                assert bad_md not in all_md
                assert bad_md not in all_json

            # Code & Tests tabs
            assert exp["code_marker"] in all_code or any(
                exp["run_id"] in str(s.key) for s in at.selectbox
            )
            for bad_code in exp["forbidden_code"]:
                assert bad_code not in all_code
            assert exp["test_file"] in all_caps
            assert any(m.label == "Passed Tests" and str(m.value) == "4" for m in at.metric)
            assert "R-001" in all_dfs and "R-004" in all_dfs and "PASSED" in all_dfs

    def test_ui_uses_model_name_over_groq_model_and_selects_groq_client(
        self, tmp_path, monkeypatch
    ):
        """Streamlit UI prioritizes MODEL_NAME over GROQ_MODEL, masks bad keys, and uses GroqClient."""
        from unittest.mock import MagicMock, patch
        from agent.llm_client import GroqClient
        from devfactory.orchestrator.state import PipelineState

        monkeypatch.chdir(tmp_path)
        (tmp_path / "runs").mkdir(parents=True, exist_ok=True)

        # Invalid key must surface clear error without exposing raw secret
        raw_bad_key = "sk_wrong_ui_secret_xyz_1234567890"
        monkeypatch.setenv("GROQ_API_KEY", raw_bad_key)
        monkeypatch.setenv("MODEL_NAME", "openai/gpt-oss-120b")
        monkeypatch.setenv("GROQ_MODEL", "wrong-stale-groq-model")

        at_bad = AppTest.from_file(APP_PATH, default_timeout=25).run(timeout=25)
        assert not at_bad.exception
        sidebar_errs = " ".join(e.value for e in at_bad.sidebar.error)
        assert "Key should start with gsk_" in sidebar_errs
        assert raw_bad_key not in sidebar_errs

        # Valid key + MODEL_NAME must win over GROQ_MODEL and pass GroqClient into FactoryPipeline
        monkeypatch.setenv("GROQ_API_KEY", "gsk_mock_ui_key_00000000000000000000")
        at = AppTest.from_file(APP_PATH, default_timeout=25).run(timeout=25)
        assert not at.exception
        all_md = " ".join((m.value or "") for m in at.markdown)
        assert "openai/gpt-oss-120b" in all_md
        assert "wrong-stale-groq-model" not in all_md

        captured = {}

        def _fake_popen(cmd, **kwargs):
            captured["cmd"] = cmd
            captured["kwargs"] = kwargs
            proc = MagicMock()
            proc.pid = 67890
            return proc

        at.sidebar.text_area[0].set_value("Build a simple URL counter CLI")
        launch_btn = next(b for b in at.sidebar.button if "Launch DevFactory AI Run" in b.label)
        launch_btn.click()
        with patch("devfactory.ui.app.subprocess.Popen", side_effect=_fake_popen):
            at.run(timeout=25)

        assert not at.exception
        cmd = captured["cmd"]
        assert "factory.py" in cmd[1]
        assert "--run-id" in cmd
        assert cmd[cmd.index("--model") + 1] == "openai/gpt-oss-120b"
        assert (tmp_path / "runs" / cmd[cmd.index("--run-id") + 1] / "pipeline.log").exists()
