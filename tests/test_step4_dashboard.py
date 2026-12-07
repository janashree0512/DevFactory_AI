"""
tests/test_step4_dashboard.py
=============================

Deterministic tests for Step 4: Dashboard Run Selection and Artifact Rendering.
Runs completely offline using temporary directories, synthetic artifacts, and an
in-process Streamlit harness executing real `devfactory.ui.app` helpers and `main()`.
Never calls Groq or launches/resumes live pipelines.
"""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import devfactory.ui.app as ui_app
from devfactory.orchestrator.state import STAGES


class _FakeColumn:
    """Minimal context-manager column supporting both st.columns metrics and calls."""

    def __init__(self, st_host: "_FakeStreamlit") -> None:
        self._host = st_host

    def __enter__(self) -> "_FakeColumn":
        return self

    def __exit__(self, *args: Any) -> bool:
        return False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._host, name)


class _FakeStreamlit:
    """Deterministic in-process Streamlit stand-in capturing rendered output & widget keys."""

    def __init__(self) -> None:
        self.session_state: dict[str, Any] = {}
        self.markdowns: list[str] = []
        self.subheaders: list[str] = []
        self.captions: list[str] = []
        self.infos: list[str] = []
        self.warnings: list[str] = []
        self.errors: list[str] = []
        self.successes: list[str] = []
        self.codes: list[tuple[str, str]] = []
        self.jsons: list[Any] = []
        self.texts: list[str] = []
        self.metrics: list[tuple[str, Any]] = []
        self.dataframes: list[Any] = []
        self.writes: list[Any] = []
        self.widget_keys: list[str] = []
        self.selectboxes: dict[str, dict[str, Any]] = {}
        self.tabs_created: list[list[str]] = []
        self.sidebar = self

    def __enter__(self) -> "_FakeStreamlit":
        return self

    def __exit__(self, *args: Any) -> bool:
        return False

    def reset_capture(self) -> None:
        self.markdowns.clear()
        self.subheaders.clear()
        self.captions.clear()
        self.infos.clear()
        self.warnings.clear()
        self.errors.clear()
        self.successes.clear()
        self.codes.clear()
        self.jsons.clear()
        self.texts.clear()
        self.metrics.clear()
        self.dataframes.clear()
        self.writes.clear()
        self.widget_keys.clear()
        self.selectboxes.clear()
        self.tabs_created.clear()

    def set_page_config(self, **kwargs: Any) -> None:
        return None

    def header(self, text: str, **kwargs: Any) -> None:
        self.subheaders.append(text)

    def subheader(self, text: str, **kwargs: Any) -> None:
        self.subheaders.append(text)

    def markdown(self, text: str, **kwargs: Any) -> None:
        self.markdowns.append(str(text))

    def caption(self, text: str, **kwargs: Any) -> None:
        self.captions.append(str(text))

    def info(self, text: str, **kwargs: Any) -> None:
        self.infos.append(str(text))

    def warning(self, text: str, **kwargs: Any) -> None:
        self.warnings.append(str(text))

    def error(self, text: str, **kwargs: Any) -> None:
        self.errors.append(str(text))

    def success(self, text: str, **kwargs: Any) -> None:
        self.successes.append(str(text))

    def code(self, body: str, language: str = "text", **kwargs: Any) -> None:
        self.codes.append((language, str(body)))

    def json(self, body: Any, **kwargs: Any) -> None:
        self.jsons.append(body)

    def text(self, body: str, **kwargs: Any) -> None:
        self.texts.append(str(body))

    def write(self, *args: Any, **kwargs: Any) -> None:
        self.writes.extend(args)

    def metric(self, label: str, value: Any, **kwargs: Any) -> None:
        self.metrics.append((label, value))

    def dataframe(self, df: Any, **kwargs: Any) -> None:
        self.dataframes.append(df)

    def bar_chart(self, data: Any, horizontal: bool = False) -> None:
        return None

    def selectbox(
        self,
        label: str,
        options: list[Any],
        index: int = 0,
        key: str | None = None,
        **kwargs: Any,
    ) -> Any:
        if key:
            self.widget_keys.append(key)
        opts = list(options)
        selected = self.session_state.get(key) if key else None
        if selected not in opts:
            selected = opts[index] if opts else None
            if key and selected is not None:
                self.session_state[key] = selected
        self.selectboxes[label] = {"key": key, "options": opts, "value": selected}
        return selected

    def checkbox(self, label: str, value: bool = False, key: str | None = None, **kwargs: Any) -> bool:
        if key:
            self.widget_keys.append(key)
        return bool(self.session_state.get(key, value))

    def text_area(self, label: str, value: str = "", key: str | None = None, **kwargs: Any) -> str:
        if key:
            self.widget_keys.append(key)
        return str(self.session_state.get(key, value))

    def text_input(self, label: str, value: str = "", key: str | None = None, **kwargs: Any) -> str:
        if key:
            self.widget_keys.append(key)
        return str(self.session_state.get(key, value))

    def number_input(self, label: str, value: int = 0, key: str | None = None, **kwargs: Any) -> int:
        if key:
            self.widget_keys.append(key)
        return int(self.session_state.get(key, value))

    def button(self, label: str, key: str | None = None, **kwargs: Any) -> bool:
        if key:
            self.widget_keys.append(key)
        return False

    def download_button(self, label: str, data: bytes, key: str | None = None, **kwargs: Any) -> bool:
        if key:
            self.widget_keys.append(key)
        return False

    def form_submit_button(self, label: str, **kwargs: Any) -> bool:
        return False

    def columns(self, spec: Any) -> list[_FakeColumn]:
        n = spec if isinstance(spec, int) else len(spec)
        return [_FakeColumn(self) for _ in range(n)]

    def tabs(self, labels: list[str]) -> list[_FakeColumn]:
        self.tabs_created.append(list(labels))
        return [_FakeColumn(self) for _ in labels]

    @contextmanager
    def expander(self, label: str, expanded: bool = False):
        yield self

    @contextmanager
    def form(self, key: str):
        yield self

    def rerun(self) -> None:
        return None


def _seed_completed_run(
    runs_dir: Path,
    run_id: str,
    idea: str,
    marker: str,
    mod_name: str,
    coverage: float = 93.5,
) -> Path:
    rdir = runs_dir / run_id
    for sub in ("artifacts", "project/src", "project/tests", "project/docs"):
        (rdir / sub).mkdir(parents=True, exist_ok=True)

    state = {
        "run_id": run_id,
        "idea": idea,
        "status": "completed",
        "current_stage": "documentation",
        "total_tokens": 24000,
        "total_duration": 12.5,
        "total_iterations": 8,
        "stages": {
            "requirements": {
                "status": "completed",
                "duration": 2.0,
                "tokens": 4000,
                "gate_name": "G1",
                "gate_passed": True,
                "gate_message": "Gate G1 passed",
                "agent_invoked": True,
                "artifact_status": "passed",
            },
            "design": {
                "status": "completed",
                "duration": 2.0,
                "tokens": 4000,
                "gate_name": "G2",
                "gate_passed": True,
                "gate_message": "Gate G2 passed",
                "agent_invoked": True,
                "artifact_status": "passed",
            },
            "development": {
                "status": "completed",
                "duration": 4.0,
                "tokens": 8000,
                "gate_name": "G3",
                "gate_passed": True,
                "gate_message": "Gate G3 passed",
                "agent_invoked": True,
                "artifact_status": "passed",
            },
            "testing": {
                "status": "completed",
                "duration": 2.5,
                "tokens": 4000,
                "gate_name": "G4",
                "gate_passed": True,
                "gate_message": "Gate G4 passed",
                "agent_invoked": True,
                "artifact_status": "passed",
            },
            "debugging": {
                "status": "skipped",
                "duration": 0.0,
                "tokens": 0,
                "gate_name": "G4",
                "gate_passed": True,
                "gate_message": "Debugging skipped: zero failures",
                "agent_invoked": False,
            },
            "review": {
                "status": "completed",
                "duration": 1.0,
                "tokens": 2000,
                "gate_name": "G5",
                "gate_passed": True,
                "gate_message": "Gate G5 passed",
                "agent_invoked": True,
                "artifact_status": "passed",
            },
            "documentation": {
                "status": "completed",
                "duration": 1.0,
                "tokens": 2000,
                "gate_name": "G6",
                "gate_passed": True,
                "gate_message": "Gate G6 passed",
                "agent_invoked": True,
                "artifact_status": "passed",
            },
        },
    }
    (rdir / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    (rdir / "artifacts" / "requirements.md").write_text(
        f"# {marker} Requirements\n- R-001: Core {marker} behavior\n", encoding="utf-8"
    )
    (rdir / "artifacts" / "requirements.json").write_text(
        json.dumps(
            {
                "project_name": marker,
                "summary": f"{marker} summary",
                "requirements": [
                    {
                        "id": "R-001",
                        "title": f"{marker} Feature",
                        "description": f"Implements {marker}",
                        "priority": "P0",
                        "acceptance_criteria": [f"Given {marker} When invoked Then succeeds"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (rdir / "artifacts" / "design.md").write_text(
        f"# {marker} Design\nArchitecture for {marker}.\n", encoding="utf-8"
    )
    (rdir / "artifacts" / "manifest.json").write_text(
        json.dumps(
            {
                "modules": [mod_name],
                "files": [f"src/{mod_name}.py", f"tests/test_{mod_name}.py"],
                "requirement_map": {"R-001": [f"src/{mod_name}.py", f"tests/test_{mod_name}.py"]},
            }
        ),
        encoding="utf-8",
    )
    (rdir / "artifacts" / "test_report.json").write_text(
        json.dumps(
            {
                "total": 4,
                "passed": 4,
                "failed": 0,
                "coverage": coverage,
                "summary": f"4 {marker} tests passed",
            }
        ),
        encoding="utf-8",
    )
    (rdir / "artifacts" / "review.json").write_text(
        json.dumps(
            {
                "verdict": "pass",
                "summary": f"Clean review for {marker}",
                "findings": [
                    {
                        "id": "MIN-1",
                        "severity": "minor",
                        "category": "style",
                        "description": f"Minor note in {mod_name}",
                        "file": f"src/{mod_name}.py",
                        "line": 1,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (rdir / "artifacts" / "review.md").write_text(
        f"# {marker} Review Report\nVerdict: PASS\n", encoding="utf-8"
    )
    (rdir / "artifacts" / "traceability.json").write_text(
        json.dumps(
            [
                {
                    "requirement_id": "R-001",
                    "title": f"{marker} Feature",
                    "priority": "P0",
                    "design_modules": [mod_name],
                    "source_files": [f"src/{mod_name}.py"],
                    "test_files": [f"tests/test_{mod_name}.py"],
                    "tests": [f"test_r001_{mod_name}"],
                    "status": "PASSED",
                }
            ]
        ),
        encoding="utf-8",
    )
    (rdir / "artifacts" / "traceability.md").write_text(
        f"# {marker} Traceability\n| R-001 | src/{mod_name}.py | test_r001_{mod_name} | PASSED |\n",
        encoding="utf-8",
    )
    (rdir / "project" / "src" / f"{mod_name}.py").write_text(
        f'def run_{mod_name}():\n    return "{marker}"\n', encoding="utf-8"
    )
    (rdir / "project" / "requirements.txt").write_text("pytest\n", encoding="utf-8")
    (rdir / "project" / "tests" / f"test_{mod_name}.py").write_text(
        f'from src.{mod_name} import run_{mod_name}\n\n\ndef test_r001_{mod_name}():\n    assert run_{mod_name}() == "{marker}"\n',
        encoding="utf-8",
    )
    (rdir / "project" / "README.md").write_text(
        f"# {marker}\nDocumentation for {marker}.\n", encoding="utf-8"
    )
    (rdir / "project" / "docs" / "ARCHITECTURE.md").write_text(
        f"# {marker} Architecture\nModule `{mod_name}` details.\n", encoding="utf-8"
    )
    (rdir / "project" / "docs" / "API.md").write_text(
        f"# {marker} Extra API Docs\nEndpoint reference for {marker}.\n", encoding="utf-8"
    )
    return rdir


def _run_main_with_fake_st(
    tmp_path: Path,
    monkeypatch: Any,
    fake_st: _FakeStreamlit,
    env_key: str = "gsk_mock_dashboard_test_key_0000000000",
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", env_key)
    fake_st.reset_capture()
    with (
        patch.object(ui_app, "st", fake_st),
        patch.object(ui_app, "_execute_pipeline_from_ui") as exec_mock,
    ):
        ui_app.main()
        # Opening tabs or selecting runs must NEVER auto-launch or auto-resume a run
        exec_mock.assert_not_called()


def test_selecting_two_runs_and_switching_without_leakage(tmp_path, monkeypatch):
    """Selecting run A vs run B isolates artifacts, widget keys, and preserves newer run selection."""
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    _seed_completed_run(
        runs_dir,
        run_id="run_older_bookstore",
        idea="Online Bookstore Management System",
        marker="BookstoreCatalog",
        mod_name="bookstore",
        coverage=89.0,
    )
    time.sleep(0.05)
    _seed_completed_run(
        runs_dir,
        run_id="run_newer_habit_tracker",
        idea="Personal Habit Tracker using Python and SQLite",
        marker="HabitTrackerApp",
        mod_name="habits",
        coverage=96.5,
    )

    fake_st = _FakeStreamlit()
    _run_main_with_fake_st(tmp_path, monkeypatch, fake_st)

    # Initial load selects newer run and never reverts to older run
    assert fake_st.session_state["selected_run_picker"] == "run_newer_habit_tracker"
    all_md = "\n".join(fake_st.markdowns)
    all_code = "\n".join(c for _, c in fake_st.codes)
    assert "HabitTrackerApp" in all_md
    assert "BookstoreCatalog" not in all_md
    assert "run_habits" in all_code
    assert "run_bookstore" not in all_code
    assert "code_viewer_select_run_newer_habit_tracker" in fake_st.widget_keys
    assert "download_zip_btn_run_newer_habit_tracker" in fake_st.widget_keys
    assert "test_suite_viewer_run_newer_habit_tracker" in fake_st.widget_keys

    # Re-running with newer run selected must keep the newer run selected (not revert to older)
    _run_main_with_fake_st(tmp_path, monkeypatch, fake_st)
    assert fake_st.session_state["selected_run_picker"] == "run_newer_habit_tracker"

    # Explicitly switch to older run -> all 7 tabs refresh to Bookstore with zero HabitTracker leakage
    fake_st.session_state["selected_run_picker"] = "run_older_bookstore"
    _run_main_with_fake_st(tmp_path, monkeypatch, fake_st)

    sw_md = "\n".join(fake_st.markdowns)
    sw_code = "\n".join(c for _, c in fake_st.codes)
    sw_json = json.dumps(fake_st.jsons)
    assert fake_st.session_state["selected_run_picker"] == "run_older_bookstore"
    assert "BookstoreCatalog" in sw_md and "BookstoreCatalog" in sw_json
    assert "HabitTrackerApp" not in sw_md and "HabitTrackerApp" not in sw_json
    assert "run_bookstore" in sw_code
    assert "run_habits" not in sw_code
    assert any(lbl == "Coverage %" and val == "89.00%" for lbl, val in fake_st.metrics)
    assert "code_viewer_select_run_older_bookstore" in fake_st.widget_keys


def test_completed_run_renders_all_seven_tabs_and_live_status(tmp_path, monkeypatch):
    """Completed run displays all 7 tabs including source tree, review.json+md, extra docs, and traceability."""
    runs_dir = tmp_path / "runs"
    _seed_completed_run(
        runs_dir,
        run_id="run_complete_matrix",
        idea="To-Do List application using Flask and SQLite",
        marker="FlaskTodo",
        mod_name="todos",
        coverage=94.0,
    )

    fake_st = _FakeStreamlit()
    _run_main_with_fake_st(tmp_path, monkeypatch, fake_st)

    assert len(fake_st.tabs_created) >= 2
    assert fake_st.tabs_created[0] == [
        "📋 Requirements",
        "📐 Design",
        "💻 Code",
        "🧪 Tests & Coverage",
        "🔍 Review",
        "📚 Docs",
        "🔗 Traceability",
    ]

    all_md = "\n".join(fake_st.markdowns)
    all_code = "\n".join(c for _, c in fake_st.codes)
    all_captions = "\n".join(fake_st.captions)
    all_json = json.dumps(fake_st.jsons)

    # Live status header & resumability check
    assert "run_complete_matrix" in all_md
    assert "To-Do List application using Flask and SQLite" in all_md
    assert "Passed Gates:</strong> G1, G2, G3, G4, G5, G6" in all_md
    assert "Failed Gates:</strong> None" in all_md
    assert "all stages completed" in all_md.lower()

    # Tab 1..7 deliverables
    assert "FlaskTodo Requirements" in all_md
    assert "FlaskTodo Design" in all_md
    assert "project/\n" in all_code and "todos.py" in all_code
    assert "Gate G4: PASSED" in all_captions
    assert any(lbl == "Coverage %" and val == "94.00%" for lbl, val in fake_st.metrics)
    assert "FlaskTodo Review Report" in all_md and "Clean review for FlaskTodo" in all_json
    assert "FlaskTodo Extra API Docs" in all_md
    assert "FlaskTodo Traceability" in all_md
    assert "test_r001_todos" in all_json


def test_paused_at_requirements_shows_existing_drafts_and_accurate_pending_reasons(
    tmp_path, monkeypatch
):
    """Run paused at Requirements displays existing draft reqs and identifies exact missing downstream files."""
    runs_dir = tmp_path / "runs"
    rdir = runs_dir / "run_paused_req"
    (rdir / "artifacts").mkdir(parents=True, exist_ok=True)
    (rdir / "project").mkdir(parents=True, exist_ok=True)
    (rdir / "state.json").write_text(
        json.dumps(
            {
                "run_id": "run_paused_req",
                "idea": "Online Bookstore Management System",
                "status": "paused_quota",
                "current_stage": "requirements",
                "total_tokens": 7719,
                "total_duration": 10.1,
                "stop_reason": "Stage 'requirements' paused (daily token quota): Limit 200000",
                "stages": {
                    "requirements": {
                        "status": "paused_quota",
                        "duration": 10.1,
                        "tokens": 7719,
                        "gate_name": "G1",
                        "gate_passed": False,
                        "agent_invoked": True,
                        "artifact_status": "draft",
                        "draft_artifacts": ["artifacts/requirements.md", "artifacts/requirements.json"],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (rdir / "artifacts" / "requirements.md").write_text(
        "# Draft Bookstore Requirements\nR-001 Browse catalog.\n", encoding="utf-8"
    )
    (rdir / "artifacts" / "requirements.json").write_text(
        json.dumps(
            {
                "project_name": "BookstoreOnline",
                "summary": "Online bookstore",
                "requirements": [
                    {
                        "id": "R-001",
                        "title": "Browse Books",
                        "description": "Search catalog",
                        "priority": "P0",
                        "acceptance_criteria": ["Given catalog When queried Then books listed"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    fake_st = _FakeStreamlit()
    _run_main_with_fake_st(tmp_path, monkeypatch, fake_st)

    snap = ui_app.build_dashboard_snapshot(runs_dir, "run_paused_req")
    assert snap["requirements"]["md"]["status"] == "draft"
    assert snap["requirements"]["json"]["status"] == "draft"
    assert snap["design"]["md"]["status"] == "missing"
    assert snap["live_status"]["can_resume"] is True
    assert snap["live_status"]["passed_gates"] == []

    all_md = "\n".join(fake_st.markdowns)
    all_info = "\n".join(fake_st.infos)
    all_captions = "\n".join(fake_st.captions)
    all_warnings = "\n".join(fake_st.warnings)

    # Existing draft requirements ARE displayed (never hidden behind "Not generated")
    assert "Draft Bookstore Requirements" in all_md
    assert "BookstoreOnline" in json.dumps(fake_st.jsons)
    assert "Draft (Gate G1 not passed)" in all_warnings
    assert "Gate G1: PASSED" not in all_captions
    # Downstream tabs name the actual missing file cleanly
    assert "artifacts/design.md" in all_info
    assert "project/src/" in all_info
    assert "artifacts/review.json" in all_info
    assert "safe to resume from `requirements`" in all_md.lower()


def test_paused_at_testing_renders_earlier_artifacts_and_test_files(tmp_path, monkeypatch):
    """Run paused at Testing renders Requirements/Design/Code/Tests while flagging G4 incomplete."""
    runs_dir = tmp_path / "runs"
    rdir = _seed_completed_run(
        runs_dir,
        run_id="run_paused_testing",
        idea="Personal Habit Tracker using Python and SQLite",
        marker="HabitTrackerPartial",
        mod_name="habits",
        coverage=62.0,
    )
    # Remove review, docs, and test_report to simulate pause mid-Testing after test files written
    for p in (
        rdir / "artifacts" / "review.json",
        rdir / "artifacts" / "review.md",
        rdir / "artifacts" / "test_report.json",
        rdir / "artifacts" / "traceability.json",
        rdir / "artifacts" / "traceability.md",
        rdir / "project" / "README.md",
        rdir / "project" / "docs" / "ARCHITECTURE.md",
        rdir / "project" / "docs" / "API.md",
    ):
        p.unlink()

    st_data = json.loads((rdir / "state.json").read_text(encoding="utf-8"))
    st_data["status"] = "paused_quota"
    st_data["current_stage"] = "testing"
    st_data["stop_reason"] = "Stage 'testing' paused (daily token quota): Limit 200000"
    st_data["stages"]["testing"] = {
        "status": "paused_quota",
        "duration": 5.0,
        "tokens": 3000,
        "gate_name": "G4",
        "gate_passed": False,
        "agent_invoked": True,
        "artifact_status": "draft",
        "draft_artifacts": ["project/tests/test_habits.py"],
    }
    for s in ("debugging", "review", "documentation"):
        st_data["stages"][s] = {"status": "pending", "gate_passed": None}
    (rdir / "state.json").write_text(json.dumps(st_data, indent=2), encoding="utf-8")

    fake_st = _FakeStreamlit()
    _run_main_with_fake_st(tmp_path, monkeypatch, fake_st)

    all_md = "\n".join(fake_st.markdowns)
    all_code = "\n".join(c for _, c in fake_st.codes)
    all_info = "\n".join(fake_st.infos)
    all_captions = "\n".join(fake_st.captions)

    # Earlier completed artifacts ARE visible
    assert "HabitTrackerPartial Requirements" in all_md
    assert "HabitTrackerPartial Design" in all_md
    assert "run_habits" in all_code
    assert "test_r001_habits" in all_code
    # G1..G3 passed, G4 paused, no false G4/G5/G6 success
    assert "Passed Gates:</strong> G1, G2, G3" in all_md
    assert "Gate G4: PAUSED" in all_captions
    assert "All pytest tests passed successfully." not in "\n".join(fake_st.successes)
    assert "artifacts/test_report.json" in all_info
    assert "safe to resume from `testing`" in all_md.lower()


def test_missing_and_invalid_artifacts_and_no_false_gate_passes(tmp_path, monkeypatch):
    """Invalid/corrupt artifacts are classified invalid and existing files never fake Gate pass."""
    runs_dir = tmp_path / "runs"
    rdir = runs_dir / "run_invalid_and_unverified"
    for sub in ("artifacts", "project/src", "project/tests", "project/docs"):
        (rdir / sub).mkdir(parents=True, exist_ok=True)

    # Note: files exist on disk, but gate_passed is False/None across stages and several are invalid!
    (rdir / "state.json").write_text(
        json.dumps(
            {
                "run_id": "run_invalid_and_unverified",
                "idea": "Broken Metric Service",
                "status": "failed",
                "current_stage": "review",
                "stop_reason": "Stage 'review' failed: corrupt review output",
                "stages": {
                    s: {"status": "failed", "gate_passed": False, "agent_invoked": True}
                    for s in ("requirements", "design", "development", "testing", "review", "documentation")
                },
            }
        ),
        encoding="utf-8",
    )
    (rdir / "artifacts" / "requirements.md").write_text("   \n", encoding="utf-8")  # empty -> invalid
    (rdir / "artifacts" / "requirements.json").write_text("{bad json", encoding="utf-8")  # corrupt -> invalid
    (rdir / "artifacts" / "design.md").write_text("# Draft Design\nExists on disk.", encoding="utf-8")
    (rdir / "artifacts" / "manifest.json").write_text(
        json.dumps({"modules": [], "files": []}), encoding="utf-8"
    )  # empty files -> invalid
    (rdir / "project" / "src" / "broken.py").write_text("def oops(:\n    pass\n", encoding="utf-8")
    (rdir / "artifacts" / "test_report.json").write_text(
        json.dumps({"total": 1, "passed": 5, "failed": 0, "coverage": 100.0}), encoding="utf-8"
    )  # invalid schema
    (rdir / "artifacts" / "review.json").write_text(
        json.dumps({"verdict": "pass", "findings": []}), encoding="utf-8"
    )  # valid JSON on disk, but G5 NOT passed!
    (rdir / "project" / "README.md").write_text("", encoding="utf-8")  # empty -> invalid
    (rdir / "artifacts" / "traceability.json").write_text("{}", encoding="utf-8")  # not list -> invalid

    snap = ui_app.build_dashboard_snapshot(runs_dir, "run_invalid_and_unverified")
    assert snap["requirements"]["md"]["status"] == "invalid"
    assert snap["requirements"]["json"]["status"] == "invalid"
    assert snap["design"]["md"]["status"] == "draft"
    assert snap["design"]["json"]["status"] == "invalid"
    assert snap["code"]["status"] == "invalid"
    assert snap["tests"]["report"]["status"] == "invalid"
    assert snap["review"]["json"]["status"] == "draft"  # NEVER completed because G5 gate_passed is False
    assert snap["review"]["md"]["status"] == "missing"
    assert snap["docs"]["readme"]["status"] == "invalid"
    assert snap["docs"]["architecture"]["status"] == "missing"
    assert snap["traceability"]["json"]["status"] == "invalid"
    assert snap["validation_status"]["fully_validated"] is False

    fake_st = _FakeStreamlit()
    _run_main_with_fake_st(tmp_path, monkeypatch, fake_st)

    all_warnings = "\n".join(fake_st.warnings)
    all_captions = "\n".join(fake_st.captions)
    all_successes = "\n".join(fake_st.successes)

    assert "Invalid artifact" in all_warnings
    assert "Invalid source file(s)" in all_warnings
    for g in ("G1", "G2", "G3", "G4", "G5", "G6"):
        assert f"Gate {g}: PASSED" not in all_captions
    assert "All pytest tests passed successfully." not in all_successes
    assert "Zero security or maintainability issues detected" not in all_successes
    assert set(STAGES).issubset(set(snap["state"]["stages"].keys()) | {"debugging"})
