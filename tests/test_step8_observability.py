"""
tests/test_step8_observability.py
=================================

Comprehensive tests for DevFactory AI Step 8 Observability:
1. Secret and credential redaction (Groq keys, tokens, passwords).
2. EventLogger automatic secret redaction in events.jsonl.
3. Metrics aggregation across agents, stages, and run totals.
4. RUN_REPORT.md structure, sections, Mermaid diagrams, and gate evaluations.
5. factory.py CLI report command.
"""

import json

import pytest

from devfactory.observability.events import EventLogger
from devfactory.observability.metrics import (
    collect_run_metrics,
    save_run_metrics,
)
from devfactory.observability.redaction import REDACTED_PLACEHOLDER, redact_secrets, sanitize_data
from devfactory.observability.report import generate_run_report
from factory import main as cli_main


class TestSecretRedaction:
    """Tests verifying secrets and credentials never appear in plain text."""

    def test_redact_groq_api_key(self):
        fake_groq_key = "gsk_mock_valid_key_1234567890abcdef1234567890"
        text = f"Using client with API key: {fake_groq_key} for completions."
        redacted = redact_secrets(text)

        assert fake_groq_key not in redacted
        assert REDACTED_PLACEHOLDER in redacted
        assert "Using client with API key: [REDACTED_SECRET] for completions." == redacted

    def test_redact_openai_and_anthropic_keys(self):
        fake_openai_key = "sk-proj-1234567890abcdef1234567890abcdef"
        fake_anthropic_key = "sk-ant-api03-abcdef1234567890abcdef1234567890"
        raw = f"Keys: openai={fake_openai_key}, anthropic={fake_anthropic_key}"
        redacted = redact_secrets(raw)

        assert fake_openai_key not in redacted
        assert fake_anthropic_key not in redacted
        assert REDACTED_PLACEHOLDER in redacted

    def test_redact_bearer_token(self):
        token = "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.e30.t-IDcSemACt8x4iTmc6Y5uvRtErqYQAhUkMmYFNwmgQ"
        text = f"Header: Authorization: {token}"
        redacted = redact_secrets(text)

        assert token not in redacted
        assert "Bearer [REDACTED_SECRET]" in redacted

    def test_redact_key_value_assignments(self):
        text = 'config = {"password": "SuperSecretPassword123!", "api_key": "some_secret_api_token_value_xyz"}'
        redacted = redact_secrets(text)

        assert "SuperSecretPassword123!" not in redacted
        assert "some_secret_api_token_value_xyz" not in redacted
        assert REDACTED_PLACEHOLDER in redacted

    def test_sanitize_data_recursive(self):
        data = {
            "model": "gpt-oss-120b",
            "api_key": "gsk_fake_secret_key_12345678901234567890",
            "nested": {
                "password": "my_hidden_password",
                "normal": "safe_value",
                "tokens": ["safe", "Bearer 12345678901234567890"],
            },
        }
        sanitized = sanitize_data(data)

        assert sanitized["api_key"] == REDACTED_PLACEHOLDER
        assert sanitized["nested"]["password"] == REDACTED_PLACEHOLDER
        assert sanitized["nested"]["normal"] == "safe_value"
        assert "12345678901234567890" not in str(sanitized)

    def test_event_logger_auto_redacts_secrets(self, tmp_path):
        events_path = tmp_path / "test_run" / "events.jsonl"
        logger = EventLogger(run_id="test_run", events_path=events_path)

        secret_key = "gsk_test_fake_secret_key_0987654321012345"
        logger.log(
            stage="coding",
            agent="DeveloperAgent",
            event_type="test_event",
            details={"api_key": secret_key, "action": "compile"},
        )

        content = events_path.read_text(encoding="utf-8")
        assert secret_key not in content
        assert REDACTED_PLACEHOLDER in content


class TestMetricsAggregation:
    """Tests aggregating per-stage, per-agent, and run-wide metrics."""

    @pytest.fixture
    def populated_run_dir(self, tmp_path):
        run_id = "test_metrics_run"
        run_dir = tmp_path / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        art_dir = run_dir / "artifacts"
        art_dir.mkdir(parents=True, exist_ok=True)

        # 1. state.json
        state = {
            "run_id": run_id,
            "idea": "Build a task planner API",
            "status": "completed",
            "total_tokens": 12000,
            "total_iterations": 5,
            "total_duration": 4.5,
            "stages": {
                "requirements": {
                    "name": "requirements",
                    "status": "completed",
                    "attempts": 1,
                    "tokens": 3000,
                    "iterations": 1,
                    "duration": 1.0,
                    "gate_name": "G1",
                    "gate_passed": True,
                    "gate_message": "Gate G1 passed",
                    "error": None,
                },
                "design": {
                    "name": "design",
                    "status": "completed",
                    "attempts": 1,
                    "tokens": 4000,
                    "iterations": 2,
                    "duration": 1.5,
                    "gate_name": "G2",
                    "gate_passed": True,
                    "gate_message": "Gate G2 passed",
                    "error": None,
                },
                "development": {
                    "name": "development",
                    "status": "completed",
                    "attempts": 2,
                    "tokens": 5000,
                    "iterations": 2,
                    "duration": 2.0,
                    "gate_name": "G3",
                    "gate_passed": True,
                    "gate_message": "Gate G3 passed",
                    "error": None,
                },
            },
        }
        (run_dir / "state.json").write_text(json.dumps(state), encoding="utf-8")

        # 2. events.jsonl
        events = [
            {
                "stage": "requirements",
                "agent": "RequirementsAgent",
                "event_type": "tool_call",
                "details": {"tool": "create_file"},
            },
            {
                "stage": "requirements",
                "agent": "RequirementsAgent",
                "event_type": "agent_finish",
                "details": {
                    "prompt_tokens": 2000,
                    "completion_tokens": 1000,
                    "tokens": 3000,
                    "iterations": 1,
                    "duration": 1.0,
                },
            },
            {
                "stage": "design",
                "agent": "DesignAgent",
                "event_type": "tool_call",
                "details": {"tool": "read_file"},
            },
            {
                "stage": "design",
                "agent": "DesignAgent",
                "event_type": "tool_call",
                "details": {"tool": "create_file"},
            },
            {
                "stage": "design",
                "agent": "DesignAgent",
                "event_type": "repair_retry",
                "details": {"reason": "Schema fix"},
            },
            {
                "stage": "design",
                "agent": "DesignAgent",
                "event_type": "agent_finish",
                "details": {
                    "prompt_tokens": 2500,
                    "completion_tokens": 1500,
                    "tokens": 4000,
                    "iterations": 2,
                    "duration": 1.5,
                },
            },
            {
                "stage": "development",
                "agent": "DeveloperAgent",
                "event_type": "tool_call",
                "details": {"tool": "create_file"},
            },
            {
                "stage": "development",
                "agent": "DeveloperAgent",
                "event_type": "compile_failure",
                "details": {"file": "src/main.py"},
            },
        ]
        with open(run_dir / "events.jsonl", "w", encoding="utf-8") as f:
            for ev in events:
                f.write(json.dumps(ev) + "\n")

        return tmp_path, run_id

    def test_collect_run_metrics(self, populated_run_dir):
        base_dir, run_id = populated_run_dir
        metrics = collect_run_metrics(run_id=run_id, base_dir=base_dir)

        assert metrics.run_id == run_id
        assert metrics.idea == "Build a task planner API"
        assert metrics.status == "completed"

        # Check stages
        assert "requirements" in metrics.stages
        assert "design" in metrics.stages
        assert "development" in metrics.stages

        req_sm = metrics.stages["requirements"]
        assert req_sm.agent == "RequirementsAgent"
        assert req_sm.gate_passed is True
        assert req_sm.tool_calls == 1

        des_sm = metrics.stages["design"]
        assert des_sm.tool_calls == 2
        assert des_sm.correction_attempts == 1

        dev_sm = metrics.stages["development"]
        assert dev_sm.correction_attempts == 1

        # Check agents
        assert "RequirementsAgent" in metrics.agents
        assert "DesignAgent" in metrics.agents
        assert "DeveloperAgent" in metrics.agents
        assert metrics.agents["DesignAgent"].tool_calls == 2

        # Check run totals
        assert metrics.total_tokens >= 12000
        assert metrics.total_tool_calls == 4
        assert metrics.total_correction_attempts == 2

    def test_save_run_metrics(self, populated_run_dir):
        base_dir, run_id = populated_run_dir
        metrics = collect_run_metrics(run_id=run_id, base_dir=base_dir)
        saved_path = save_run_metrics(metrics, base_dir=base_dir)

        assert saved_path.exists()
        with open(saved_path, encoding="utf-8") as f:
            saved_data = json.load(f)
        assert saved_data["run_id"] == run_id
        assert saved_data["total_tool_calls"] == 4


@pytest.fixture
def full_run_environment(tmp_path):
    run_id = "test_full_run"
    run_dir = tmp_path / run_id
    art_dir = run_dir / "artifacts"
    proj_dir = run_dir / "project"
    art_dir.mkdir(parents=True, exist_ok=True)
    proj_dir.mkdir(parents=True, exist_ok=True)

    # 1. state.json
    state = {
        "run_id": run_id,
        "idea": "Online Book Lending API",
        "status": "completed",
        "total_tokens": 15000,
        "total_iterations": 4,
        "total_duration": 6.2,
        "stages": {
            "requirements": {
                "status": "completed",
                "attempts": 1,
                "tokens": 2000,
                "iterations": 1,
                "duration": 1.0,
                "gate_name": "G1",
                "gate_passed": True,
                "gate_message": "Gate G1 passed",
                "agent_invoked": True,
                "reused": False,
            },
            "design": {
                "status": "completed",
                "attempts": 1,
                "tokens": 3000,
                "iterations": 1,
                "duration": 1.2,
                "gate_name": "G2",
                "gate_passed": True,
                "gate_message": "Gate G2 passed",
                "agent_invoked": True,
                "reused": False,
            },
            "development": {
                "status": "completed",
                "attempts": 1,
                "tokens": 5000,
                "iterations": 1,
                "duration": 2.0,
                "gate_name": "G3",
                "gate_passed": True,
                "gate_message": "Gate G3 passed",
                "agent_invoked": True,
                "reused": False,
            },
            "testing": {
                "status": "completed",
                "attempts": 1,
                "tokens": 3000,
                "iterations": 1,
                "duration": 1.0,
                "gate_name": "G4",
                "gate_passed": True,
                "gate_message": "Gate G4 passed",
                "agent_invoked": True,
                "reused": False,
            },
            "debugging": {
                "status": "skipped",
                "attempts": 1,
                "tokens": 0,
                "iterations": 0,
                "duration": 0.0,
                "gate_name": "G4",
                "gate_passed": True,
                "gate_message": "Debugging skipped: zero test failures",
                "agent_invoked": False,
                "reused": False,
            },
            "review": {
                "status": "completed",
                "attempts": 1,
                "tokens": 1000,
                "iterations": 1,
                "duration": 0.5,
                "gate_name": "G5",
                "gate_passed": True,
                "gate_message": "Gate G5 passed",
                "agent_invoked": True,
                "reused": False,
            },
            "documentation": {
                "status": "completed",
                "attempts": 1,
                "tokens": 1000,
                "iterations": 1,
                "duration": 0.5,
                "gate_name": "G6",
                "gate_passed": True,
                "gate_message": "Gate G6 passed",
                "agent_invoked": True,
                "reused": False,
            },
        },
    }
    (run_dir / "state.json").write_text(json.dumps(state), encoding="utf-8")

    # 2. test_report.json
    test_rep = {
        "total": 10,
        "passed": 10,
        "failed": 0,
        "failures": [],
        "coverage": 85.5,
        "summary": "10 passed in 0.45s",
        "disputed_tests": [],
    }
    (art_dir / "test_report.json").write_text(json.dumps(test_rep), encoding="utf-8")

    # 3. review.json
    review = {
        "findings": [
            {
                "file": "src/auth.py",
                "line": 25,
                "severity": "minor",
                "message": "Missing docstring on helper function",
            }
        ]
    }
    (art_dir / "review.json").write_text(json.dumps(review), encoding="utf-8")

    # 4. traceability.md
    trace_table = (
        "| Requirement ID | Title | Design Module | Source File | Tests | Status |\n"
        "| :--- | :--- | :--- | :--- | :--- | :--- |\n"
        "| R-001 | Create Book | books | src/routers_books.py | test_r001_create_book | passed |\n"
    )
    (art_dir / "traceability.md").write_text(trace_table, encoding="utf-8")

    return tmp_path, run_id


class TestReportGeneration:
    """Tests for generating comprehensive, secret-free RUN_REPORT.md."""

    def test_generate_run_report_structure(self, full_run_environment):
        base_dir, run_id = full_run_environment
        report_md = generate_run_report(run_id=run_id, base_dir=base_dir)

        # Check required sections
        assert f"# DevFactory AI - Run Report: `{run_id}`" in report_md
        assert "Online Book Lending API" in report_md
        assert "```mermaid\nflowchart LR" in report_md
        assert "## Stage Execution Summary" in report_md
        assert "## Resource & Performance Metrics" in report_md
        assert "## Quality Gates Evaluation" in report_md
        assert "## Test Execution & Coverage Summary" in report_md
        assert "## Traceability Matrix" in report_md
        assert "## Code Review Findings" in report_md
        assert "## Known Issues & Remediation" in report_md

        # Check contents
        assert "85.5%" in report_md
        assert "Missing docstring on helper function" in report_md
        assert "R-001" in report_md
        assert "src/routers_books.py" in report_md

        # Report file was saved
        report_file = base_dir / run_id / "RUN_REPORT.md"
        assert report_file.exists()

    def test_report_redacts_inserted_secrets(self, full_run_environment):
        base_dir, run_id = full_run_environment
        fake_secret = "gsk_accidental_secret_key_8765432109876543"

        # Inject fake secret into review.json
        review_file = base_dir / run_id / "artifacts" / "review.json"
        review_file.write_text(
            json.dumps(
                {
                    "findings": [
                        {
                            "file": "src/config.py",
                            "line": 10,
                            "severity": "critical",
                            "message": f"Found key {fake_secret}",
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )

        report_md = generate_run_report(run_id=run_id, base_dir=base_dir)

        assert fake_secret not in report_md
        assert REDACTED_PLACEHOLDER in report_md


class TestFactoryCli:
    """Tests for the factory.py CLI interface."""

    def test_cli_report_subcommand(self, full_run_environment, capsys):
        base_dir, run_id = full_run_environment
        ret = cli_main(["report", run_id, "--base-dir", str(base_dir)])
        captured = capsys.readouterr()

        assert ret == 0
        assert "Report successfully generated" in captured.out
        assert f"# DevFactory AI - Run Report: `{run_id}`" in captured.out

    def test_cli_report_nonexistent_run(self, tmp_path, capsys):
        ret = cli_main(["report", "nonexistent_run_123", "--base-dir", str(tmp_path)])
        captured = capsys.readouterr()

        assert ret == 1
        assert "Run directory not found" in captured.err
