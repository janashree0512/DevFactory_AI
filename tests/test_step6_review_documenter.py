"""
tests/test_step6_review_documenter.py
=====================================
Tests for Step 6: Code Reviewer and Documenter agents, and Gates G5 & G6:
1. Least-privilege write boundaries: Reviewer is read-only on repository.
2. Least-privilege write boundaries: Documenter writes only README.md and docs/.
3. Gate G5 evaluation (passes on 0 critical findings, fails on critical finding).
4. Gate G6 evaluation (passes on README + docs with setup, usage, tests; fails on missing).
5. Static code review detector (identifies unsafe eval, SQL string interpolation, bare except).
"""

import pytest

from config import DEFAULT_MODEL, Config
from devfactory.agents.documenter import DocumenterAgent, create_documenter_agent
from devfactory.agents.review import (
    ReviewerAgent,
    create_reviewer_agent,
    perform_static_code_review,
)
from devfactory.artifacts.models import ReviewFinding, ReviewReport
from devfactory.artifacts.store import ArtifactStore
from devfactory.observability.events import EventLogger
from devfactory.orchestrator.gates import evaluate_gate_g5, evaluate_gate_g6


@pytest.fixture
def run_env(tmp_path):
    """Sets up an isolated run environment for testing."""
    run_id = "step6_test_run"
    store = ArtifactStore(run_id=run_id, base_dir=tmp_path / "runs")
    event_logger = EventLogger(run_id=run_id, base_dir=tmp_path / "runs")
    cfg = Config(
        groq_api_key="gsk_mock_valid_key",
        model_name=DEFAULT_MODEL,
        max_iterations=5,
        execution_timeout_seconds=5,
        require_user_approval=False,
        workspace_dir=store.project_dir,
        project_root=tmp_path,
        max_tool_output_chars=4000,
        max_history_messages=15,
    )
    return {
        "run_id": run_id,
        "store": store,
        "event_logger": event_logger,
        "config": cfg,
        "tmp_path": tmp_path,
    }


class TestStep6ReviewDocumenter:
    """Unit tests for Reviewer, Documenter, Gate G5, and Gate G6."""

    def test_reviewer_read_only_blocks_writes(self, run_env):
        """Verify that Reviewer Agent is read-only and blocked from writing any files."""
        cfg: Config = run_env["config"]
        reviewer: ReviewerAgent = create_reviewer_agent()

        # 1. Scoped registry completely omits write tools from Reviewer
        registry = reviewer.build_scoped_registry(cfg)
        res = registry.dispatch(
            "create_file",
            filename="src/review_patch.py",
            content="# Unauthorized modification\n",
            approved=True,
        )
        assert res["success"] is False
        assert "not found" in res["error"]
        assert "create_file" in res["error"]

        # 2. check_path_writable denies all write attempts when writable_dirs is empty
        from devfactory.agents.base import check_path_writable

        err = check_path_writable("src/foo.py", cfg.workspace_dir, writable_dirs=[])
        assert err is not None
        assert "Permission denied: Agent is read-only" in err

    def test_documenter_writable_boundaries(self, run_env):
        """Verify Documenter Agent can write to README.md and docs/, but is blocked from src/ and tests/."""
        cfg: Config = run_env["config"]
        documenter: DocumenterAgent = create_documenter_agent()

        registry = documenter.build_scoped_registry(cfg)

        # 1. Allowed: README.md
        res_readme = registry.dispatch(
            "create_file",
            filename="README.md",
            content="# Project Overview\n## Setup\n## Usage\n## Tests\n",
            approved=True,
        )
        assert res_readme["success"] is True

        # 2. Allowed: docs/ARCHITECTURE.md
        res_docs = registry.dispatch(
            "create_file",
            filename="docs/ARCHITECTURE.md",
            content="# Architecture\n",
            approved=True,
        )
        assert res_docs["success"] is True

        # 3. Blocked: src/
        res_src = registry.dispatch(
            "create_file", filename="src/new_code.py", content="print('blocked')\n", approved=True
        )
        assert res_src["success"] is False
        assert "Permission denied" in res_src["error"]

        # 4. Blocked: tests/
        res_tests = registry.dispatch(
            "create_file",
            filename="tests/test_new.py",
            content="def test_x(): pass\n",
            approved=True,
        )
        assert res_tests["success"] is False
        assert "Permission denied" in res_tests["error"]

    def test_gate_g5_pass_and_fail(self):
        """Verify Gate G5 logic: passes on 0 critical findings, fails on critical finding."""
        # 1. Passes on zero critical findings (even with major/minor findings)
        good_report = ReviewReport(
            verdict="pass",
            summary="All clean",
            findings=[
                ReviewFinding(
                    id="DOC-001",
                    severity="minor",
                    category="documentation",
                    description="Missing docstring",
                ),
                ReviewFinding(
                    id="MAINT-001",
                    severity="major",
                    category="maintainability",
                    description="High complexity",
                ),
            ],
        )
        res_good = evaluate_gate_g5(good_report)
        assert res_good.passed is True
        assert res_good.details["critical_count"] == 0

        # 2. Fails when a critical finding exists
        bad_report = ReviewReport(
            verdict="fail",
            summary="Security risk",
            findings=[
                ReviewFinding(
                    id="SEC-001",
                    severity="critical",
                    category="security",
                    description="SQL injection risk",
                )
            ],
        )
        res_bad = evaluate_gate_g5(bad_report)
        assert res_bad.passed is False
        assert res_bad.details["critical_count"] == 1
        assert "critical finding(s) detected" in res_bad.message

    def test_gate_g6_pass_and_fail(self, tmp_path):
        """Verify Gate G6 logic: checks README.md and docs/ exist with setup, usage, tests."""
        proj_dir = tmp_path / "project"
        proj_dir.mkdir()
        docs_dir = proj_dir / "docs"
        docs_dir.mkdir()
        (docs_dir / "ARCHITECTURE.md").write_text("# Architecture\n", encoding="utf-8")

        # 1. Fails when README.md does not exist
        res_no_readme = evaluate_gate_g6(proj_dir)
        assert res_no_readme.passed is False
        assert "README.md not found" in res_no_readme.message

        # 2. Fails when README.md is missing required sections
        readme = proj_dir / "README.md"
        readme.write_text("# Project\n## Setup\nOnly setup provided.\n", encoding="utf-8")
        res_missing = evaluate_gate_g6(proj_dir)
        assert res_missing.passed is False
        assert "usage" in res_missing.details["missing_sections"]
        assert "test" in res_missing.details["missing_sections"]

        # 3. Passes when all required sections are present
        full_readme = (
            "# Project\n\n"
            "## Setup\nRun pip install.\n\n"
            "## Usage Examples\nRun python -m src.main.\n\n"
            "## Running Tests\nRun pytest.\n"
        )
        readme.write_text(full_readme, encoding="utf-8")
        res_pass = evaluate_gate_g6(proj_dir)
        assert res_pass.passed is True
        assert "Gate G6 passed" in res_pass.message

    def test_static_code_review_detection(self, tmp_path):
        """Verify static review detects unsafe eval, SQL string interpolation, and bare except."""
        proj_dir = tmp_path / "bad_project"
        src_dir = proj_dir / "src"
        src_dir.mkdir(parents=True)

        bad_file = src_dir / "vulnerable.py"
        bad_code = (
            "import sqlite3\n\n"
            "def query_user(conn, user_id):\n"
            "    cursor = conn.cursor()\n"
            "    cursor.execute(f'SELECT * FROM users WHERE id = {user_id}')\n\n"
            "def run_dynamic(code_str):\n"
            "    eval(code_str)\n\n"
            "def safe_load():\n"
            "    try:\n"
            "        x = 1 / 0\n"
            "    except:\n"
            "        pass\n"
        )
        bad_file.write_text(bad_code, encoding="utf-8")

        findings = perform_static_code_review(proj_dir)

        # Confirm critical findings detected
        criticals = [f for f in findings if f.severity == "critical"]
        assert len(criticals) >= 2  # eval call + SQL f-string
        assert any("eval" in f.description for f in criticals)
        assert any("SQL injection" in f.description for f in criticals)

        # Confirm minor finding for bare except
        minors = [f for f in findings if f.severity == "minor"]
        assert any("bare 'except:'" in f.description.lower() for f in minors)
