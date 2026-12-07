"""
tests/test_step16_reviewer.py
=============================
Tests for Step 16: Strengthened ReviewerAgent (static + LLM read-only pass) and Gate G5:
1. Run ReviewerAgent on a copy of runs/run_library_api/project/src/auth.py and assert
   it detects hardcoded os.getenv secret fallback (CRITICAL), weak unsalted sha256
   password hashing (MAJOR), Depends(lambda ...) (MAJOR), and datetime.utcnow (MINOR).
2. Static rules for md5/sha1/unsalted sha256, routes missing auth when requirements
   mention auth, Depends(lambda ...), datetime.utcnow (MINOR), bare except (MINOR),
   and SQL built with f-strings (CRITICAL).
3. LLM read-only review pass citing file:line, merging with static findings, deduplicating,
   and dropping uncited LLM findings.
4. Gate G5: critical finding -> Developer once -> Tester re-run -> pass; major findings
   allowed through G5 and listed as Known Issues in RUN_REPORT.md.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from unittest.mock import MagicMock, patch

from agent.llm_client import LLMResponse, ToolCallRequest
from config import DEFAULT_MODEL, Config
from devfactory.agents.base import AgentContext
from devfactory.agents.review import (
    ReviewerAgent,
    create_reviewer_agent,
    merge_and_deduplicate_findings,
    perform_static_code_review,
)
from devfactory.artifacts.models import AgentOutcome, ReviewFinding, ReviewReport
from devfactory.artifacts.store import ArtifactStore
from devfactory.observability.events import EventLogger
from devfactory.observability.report import generate_run_report
from devfactory.orchestrator.gates import evaluate_gate_g5
from devfactory.orchestrator.pipeline import FactoryPipeline, PipelineConfig


ROOT_DIR = Path(__file__).resolve().parent.parent


def _make_run_env(tmp_path: Path, run_id: str) -> tuple[ArtifactStore, EventLogger, Config]:
    base_dir = tmp_path / "runs"
    store = ArtifactStore(run_id=run_id, base_dir=base_dir)
    store.artifacts_dir.mkdir(parents=True, exist_ok=True)
    store.project_dir.mkdir(parents=True, exist_ok=True)
    (store.project_dir / "src").mkdir(parents=True, exist_ok=True)
    el = EventLogger(run_id=run_id, base_dir=base_dir)
    cfg = Config(
        groq_api_key="gsk_mock_valid_key",
        model_name=DEFAULT_MODEL,
        max_iterations=5,
        execution_timeout_seconds=10,
        require_user_approval=False,
        workspace_dir=store.project_dir,
        project_root=ROOT_DIR,
        max_tool_output_chars=4000,
        max_history_messages=15,
    )
    return store, el, cfg


def test_reviewer_on_copy_of_library_api_auth_py(tmp_path: Path):
    """
    Copy existing runs/run_library_api/project/src/auth.py into an isolated project
    and verify ReviewerAgent catches hardcoded secret fallback (CRITICAL) and weak hash (MAJOR).
    """
    source_auth = ROOT_DIR / "runs" / "run_library_api" / "project" / "src" / "auth.py"
    assert source_auth.exists()

    store, el, cfg = _make_run_env(tmp_path, "run_review_library_auth")
    shutil.copy2(source_auth, store.project_dir / "src" / "auth.py")

    reviewer: ReviewerAgent = create_reviewer_agent()
    ctx = AgentContext(
        run_id=store.run_id,
        task="Review auth.py",
        store=store,
        stage="review",
        event_logger=el,
        config=cfg,
        llm_client=None,
    )
    outcome = reviewer.run(ctx)

    report = ReviewReport.from_dict(outcome.artifacts["review_report"])
    findings = report.findings

    criticals = [f for f in findings if f.severity.lower() == "critical"]
    majors = [f for f in findings if f.severity.lower() == "major"]
    minors = [f for f in findings if f.severity.lower() == "minor"]

    # Hardcoded secret fallback inside os.getenv("LIBRARY_JWT_SECRET", "...") -> CRITICAL
    assert any(
        "secret fallback" in f.description.lower() or "os.getenv" in f.description.lower()
        for f in criticals
    )
    # Weak unsalted sha256 password hash -> MAJOR
    assert any("sha256" in f.description.lower() for f in majors)
    # Depends(lambda: None) -> MAJOR
    assert any("depends(lambda" in f.description.lower() for f in majors)
    # datetime.utcnow() -> MINOR
    assert any("utcnow" in f.description.lower() for f in minors)

    assert outcome.success is False
    assert outcome.artifacts["gate_g5"]["passed"] is False


def test_all_new_static_security_and_quality_rules(tmp_path: Path):
    """Verify severities for os.getenv fallback, hashes, route auth, Depends(lambda), utcnow, bare except, SQL f-string."""
    store, _, _ = _make_run_env(tmp_path, "run_all_static_rules")

    (store.artifacts_dir / "requirements.json").write_text(
        json.dumps(
            {
                "project_name": "Secure API",
                "summary": "Requires JWT Bearer authentication on API endpoints.",
                "requirements": [
                    {
                        "id": "R-001",
                        "title": "JWT Login and Protected Books",
                        "description": "Authenticate via JWT token and require auth for books endpoints.",
                        "priority": "P0",
                        "acceptance_criteria": ["Given no JWT When GET /books Then 401"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    (store.project_dir / "src" / "routes.py").write_text(
        "import hashlib\n"
        "import os\n"
        "from datetime import datetime\n"
        "from fastapi import APIRouter, Depends\n\n"
        'API_TOKEN = os.getenv("SERVICE_API_TOKEN", "dev_fallback_token")\n'
        "router = APIRouter()\n\n\n"
        "def bad_md5_hash(pwd: str) -> str:\n"
        '    """Weak md5."""\n'
        "    return hashlib.md5(pwd.encode()).hexdigest()\n\n\n"
        "def bad_sha1_hash(pwd: str) -> str:\n"
        '    """Weak sha1."""\n'
        "    return hashlib.sha1(pwd.encode()).hexdigest()\n\n\n"
        "def salted_sha256_ok(password: str, salt: str) -> str:\n"
        '    """Salted check."""\n'
        "    return hashlib.sha256((salt + password).encode()).hexdigest()\n\n\n"
        "def get_db() -> object:\n"
        '    """Non-auth dependency."""\n'
        "    return object()\n\n\n"
        "def get_current_user() -> str:\n"
        '    """Auth dep."""\n'
        '    return "alice"\n\n\n'
        "def bad_lambda_dep(user: str = Depends(lambda: None)) -> str:\n"
        '    """Lambda dependency."""\n'
        '    return user or ""\n\n\n'
        '@router.get("/health")\n'
        "def health() -> dict:\n"
        '    """Public health check."""\n'
        '    return {"ok": True}\n\n\n'
        '@router.get("/unprotected")\n'
        "def list_items(db: object = Depends(get_db)) -> list:\n"
        '    """Missing auth dependency despite DB Depends."""\n'
        "    return [db]\n\n\n"
        '@router.get("/protected")\n'
        "def list_protected(user: str = Depends(get_current_user)) -> dict:\n"
        '    """Protected route."""\n'
        '    return {"user": user}\n\n\n'
        "def build_sql_and_time(conn: object, name: str) -> str:\n"
        '    """SQL f-string, utcnow, bare except."""\n'
        "    q = f\"SELECT * FROM items WHERE name = '{name}'\"\n"
        "    try:\n"
        "        _ = conn\n"
        "    except:\n"
        "        pass\n"
        "    return f'{q} @ {datetime.utcnow().isoformat()}'\n",
        encoding="utf-8",
    )

    findings = perform_static_code_review(store.project_dir, artifacts_dir=store.artifacts_dir)

    by_sev = lambda sev: [f for f in findings if f.severity.lower() == sev]  # noqa: E731
    criticals = by_sev("critical")
    majors = by_sev("major")
    minors = by_sev("minor")

    assert any("SERVICE_API_TOKEN" in f.description for f in criticals)
    assert any("f-string" in f.description.lower() for f in criticals)

    assert any("md5" in f.description.lower() for f in majors)
    assert any("sha1" in f.description.lower() for f in majors)
    assert any("depends(lambda" in f.description.lower() for f in majors)
    assert any(
        "list_items" in f.description and "authentication dependency" in f.description
        for f in majors
    )
    # Protected route and /health must NOT be flagged for missing auth; salted hash must NOT be flagged
    assert not any("list_protected" in f.description for f in majors)
    assert not any("def health" in f.description or "GET /health" in f.description for f in majors)
    assert not any(
        "salted_sha256_ok" in f.description or "unsalted sha256" in f.description.lower()
        for f in majors
    )

    assert any("utcnow" in f.description.lower() for f in minors)
    assert any("bare 'except:'" in f.description.lower() for f in minors)


def test_llm_review_pass_uses_readonly_tools_cites_file_line_and_deduplicates(tmp_path: Path):
    """
    LLM review pass runs with read-only tools, requires file:line citations,
    merges with static findings, deduplicates overlapping items, and drops uncited findings.
    """
    store, el, cfg = _make_run_env(tmp_path, "run_llm_review_merge")
    shutil.copy2(
        ROOT_DIR / "runs" / "run_library_api" / "project" / "src" / "auth.py",
        store.project_dir / "src" / "auth.py",
    )

    llm_payload = {
        "verdict": "fail",
        "summary": "LLM identified duplicate static secret and one new logic flaw.",
        "findings": [
            {
                # Duplicate of static SECRET_KEY os.getenv fallback at src/auth.py:37
                "id": "LLM-DUP",
                "severity": "critical",
                "category": "security",
                "description": "Hardcoded secret fallback literal in os.getenv('LIBRARY_JWT_SECRET') exposes credential.",
                "file": "src/auth.py",
                "line": 37,
                "recommendation": "Fail if missing.",
            },
            {
                # Distinct LLM-discovered finding citing exact file:line
                "id": "LLM-NEW",
                "severity": "major",
                "category": "correctness",
                "description": "sqlite3 row conversion omits closing cursor explicitly before connection close.",
                "file": "src/auth.py:113",
                "recommendation": "Use context manager for sqlite3 connection.",
            },
            {
                # Missing file:line citation -> must be rejected/dropped!
                "id": "LLM-UNCITED",
                "severity": "major",
                "category": "maintainability",
                "description": "General code style warning without file or line number.",
            },
        ],
    }

    mock_llm = MagicMock()
    mock_llm.format_tool_schema.return_value = []
    mock_llm.chat.side_effect = [
        LLMResponse(
            content=None,
            tool_calls=[
                ToolCallRequest(id="tc_ls", tool_name="list_files", arguments={"directory": "src"})
            ],
            prompt_tokens=100,
            completion_tokens=20,
            total_tokens=120,
        ),
        LLMResponse(
            content=None,
            tool_calls=[
                ToolCallRequest(
                    id="tc_rd", tool_name="read_file", arguments={"filename": "src/auth.py"}
                )
            ],
            prompt_tokens=120,
            completion_tokens=25,
            total_tokens=145,
        ),
        LLMResponse(
            content=json.dumps(llm_payload),
            tool_calls=[],
            prompt_tokens=200,
            completion_tokens=80,
            total_tokens=280,
        ),
    ]

    reviewer = create_reviewer_agent()
    assert reviewer.spec.writable_dirs == []
    assert set(reviewer.spec.allowed_tools) == {"read_file", "list_files", "search_files"}

    outcome = reviewer.run(
        AgentContext(
            run_id=store.run_id,
            task="Review src/",
            store=store,
            stage="review",
            event_logger=el,
            config=cfg,
            llm_client=mock_llm,
        )
    )

    report = ReviewReport.from_dict(outcome.artifacts["review_report"])
    assert outcome.artifacts["deterministic"] is False
    assert outcome.tokens == 545
    assert outcome.tool_calls == 2
    assert outcome.tool_calls_by_tool == {"list_files": 1, "read_file": 1}
    assert outcome.duration > 0.0

    # Duplicate at line 37 is collapsed (only one critical security finding at src/auth.py:37)
    line_37_findings = [f for f in report.findings if f.file == "src/auth.py" and f.line == 37]
    assert len(line_37_findings) == 1

    # Distinct cited LLM finding at src/auth.py:113 is preserved
    assert any(
        f.id == "LLM-NEW" and f.file == "src/auth.py" and f.line == 113 for f in report.findings
    )

    # Uncited finding was dropped cleanly
    assert not any("General code style warning" in f.description for f in report.findings)
    assert len(outcome.artifacts["dropped_uncited_llm_findings"]) == 1

    # Unit check on merge_and_deduplicate_findings directly
    dedup = merge_and_deduplicate_findings(
        [
            ReviewFinding(
                id="S-1",
                severity="critical",
                category="security",
                description="SQL f-string risk",
                file="src/a.py",
                line=10,
            )
        ],
        [
            ReviewFinding(
                id="L-1",
                severity="critical",
                category="security",
                description="SQL f-string risk",
                file="src/a.py",
                line=10,
            )
        ],
    )
    assert len(dedup) == 1


def test_g5_critical_triggers_developer_then_tester_and_majors_appear_in_known_issues(
    tmp_path: Path,
):
    """
    Critical finding triggers Developer once -> Tester re-run -> Reviewer re-check.
    Remaining MAJOR findings pass G5 and appear explicitly under Known Issues in RUN_REPORT.md.
    """
    run_id = "run_g5_majors_report"
    store, el, cfg = _make_run_env(tmp_path, run_id)

    (store.artifacts_dir / "requirements.json").write_text(
        json.dumps(
            {
                "project_name": "Auth Demo",
                "summary": "Auth service",
                "requirements": [
                    {
                        "id": "R-001",
                        "title": "Hash Password",
                        "description": "Hash passwords",
                        "priority": "P0",
                        "acceptance_criteria": ["Given pw When hashed Then stored"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (store.artifacts_dir / "manifest.json").write_text(
        json.dumps(
            {
                "modules": ["app"],
                "files": ["src/app.py", "tests/test_app.py"],
                "endpoints": [],
                "requirement_map": {"R-001": ["src/app.py"]},
            }
        ),
        encoding="utf-8",
    )
    (store.project_dir / "src" / "app.py").write_text(
        '"""Auth helpers."""\n\n\ndef ok() -> int:\n    """Return 1."""\n    return 1\n',
        encoding="utf-8",
    )
    (store.project_dir / "tests").mkdir(parents=True, exist_ok=True)
    (store.project_dir / "tests" / "test_app.py").write_text(
        "from src.app import ok\n\n\n"
        "def test_r001_ok():\n"
        '    """[R-001] Returns 1."""\n'
        "    assert ok() == 1\n",
        encoding="utf-8",
    )
    (store.project_dir / "README.md").write_text(
        "# Auth Demo\n## Setup\nx\n## Usage\nx\n## Tests\nx\n",
        encoding="utf-8",
    )
    (store.project_dir / "docs").mkdir(parents=True, exist_ok=True)
    (store.project_dir / "docs" / "ARCHITECTURE.md").write_text("# Arch\nOK\n", encoding="utf-8")

    passing_test = {
        "total": 1,
        "passed": 1,
        "failed": 0,
        "failures": [],
        "coverage": 95.0,
        "summary": "1 passed",
    }
    crit_report = {
        "verdict": "fail",
        "summary": "Critical secret fallback found",
        "findings": [
            {
                "id": "SEC-001",
                "severity": "critical",
                "category": "security",
                "description": "Hardcoded secret fallback in os.getenv('SECRET_KEY', 'abc')",
                "file": "src/app.py",
                "line": 4,
                "recommendation": "Remove literal default.",
            }
        ],
    }
    major_only_report = {
        "verdict": "needs_revision",
        "summary": "Zero criticals, 1 major weak hash finding",
        "findings": [
            {
                "id": "CRYPTO-001",
                "severity": "major",
                "category": "security",
                "description": "Weak password hashing: unsalted sha256",
                "file": "src/app.py",
                "line": 12,
                "recommendation": "Use bcrypt or scrypt.",
            }
        ],
    }

    # Verify G5 rejects critical and passes major-only (preserving major_findings in details)
    assert evaluate_gate_g5(crit_report).passed is False
    g5_major = evaluate_gate_g5(major_only_report)
    assert g5_major.passed is True
    assert g5_major.details["major_count"] == 1
    assert g5_major.details["major_findings"][0]["id"] == "CRYPTO-001"

    def write_major_review_on_recheck(*args, **kwargs):
        store.save_json("review.json", major_only_report)
        return AgentOutcome(
            success=True,
            tokens=60,
            prompt_tokens=40,
            completion_tokens=20,
            iterations=1,
            duration=0.2,
            artifacts={"review_report": major_only_report},
        )

    def write_crit_review_first(*args, **kwargs):
        store.save_json("review.json", crit_report)
        return AgentOutcome(
            success=False,
            tokens=50,
            prompt_tokens=30,
            completion_tokens=20,
            iterations=1,
            duration=0.2,
            artifacts={"review_report": crit_report},
        )

    rev_calls = 0

    def rev_side_effect(*args, **kwargs):
        nonlocal rev_calls
        rev_calls += 1
        if rev_calls == 1:
            return write_crit_review_first()
        return write_major_review_on_recheck()

    with (
        patch("devfactory.orchestrator.pipeline.create_requirements_agent") as mr,
        patch("devfactory.orchestrator.pipeline.create_design_agent") as md,
        patch("devfactory.orchestrator.pipeline.create_developer_agent") as mdev,
        patch("devfactory.orchestrator.pipeline.create_tester_agent") as mtst,
        patch("devfactory.orchestrator.pipeline.create_reviewer_agent") as mrev,
        patch("devfactory.orchestrator.pipeline.create_documenter_agent") as mdoc,
    ):
        mr.return_value.run.return_value = AgentOutcome(
            success=True, tokens=40, iterations=1, duration=0.1
        )
        md.return_value.run.return_value = AgentOutcome(
            success=True, tokens=40, iterations=1, duration=0.1
        )
        mdev.return_value.run.return_value = AgentOutcome(
            success=True, tokens=50, iterations=1, duration=0.1
        )
        mtst.return_value.run.return_value = AgentOutcome(
            success=True,
            tokens=30,
            iterations=1,
            duration=0.1,
            artifacts={"test_report": passing_test},
        )
        mrev.return_value.run.side_effect = rev_side_effect
        mdoc.return_value.run.return_value = AgentOutcome(
            success=True, tokens=0, iterations=1, duration=0.05
        )

        pipeline = FactoryPipeline(
            config=PipelineConfig(idea="Auth Demo", run_id=run_id, approve_stages=False),
            store=store,
            event_logger=el,
            app_config=cfg,
        )
        final_state = pipeline.run()

    assert final_state.status == "completed"
    # Critical triggered Developer once -> Tester re-run -> Reviewer re-check -> passed G5 with Major
    assert mdev.return_value.run.call_count == 2
    assert mtst.return_value.run.call_count == 2
    assert mrev.return_value.run.call_count == 2
    assert "4" in str(mdev.return_value.run.call_args_list[1][0][0].task)

    report_md = generate_run_report(run_id, store=store)
    assert "Weak password hashing: unsalted sha256" in report_md
    assert "Review Finding (MAJOR)" in report_md
    assert "`src/app.py:12`" in report_md
    assert "Use bcrypt or scrypt." in report_md
