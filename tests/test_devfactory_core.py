"""
Unit tests for DevFactory AI Core Abstractions (tests/test_devfactory_core.py).
Tests:
1. Least-privilege isolation: allowed_tools filtering & writable_dirs boundary enforcement.
2. ArtifactStore JSON and Markdown round-trip persistence.
3. Artifact schema validators rejecting malformed JSON and missing fields.
4. BaseAgent single repair retry on schema validation failures.
"""

import json
from unittest.mock import MagicMock

import pytest

from agent.llm_client import LLMResponse
from config import DEFAULT_MODEL, Config
from devfactory.agents.base import AgentContext, AgentSpec, BaseAgent
from devfactory.artifacts.models import (
    AgentOutcome,
    Requirement,
    RequirementsDoc,
)
from devfactory.artifacts.store import ArtifactStore
from devfactory.artifacts.validators import (
    validate_design_manifest,
    validate_json_string,
    validate_requirements_doc,
    validate_review_report,
    validate_test_report,
)
from devfactory.observability.events import EventLogger


@pytest.fixture
def test_run_dir(tmp_path):
    """Provides an isolated run directory for DevFactory tests."""
    return tmp_path / "runs" / "test_run_001"


@pytest.fixture
def agent_test_config(tmp_path):
    """Provides isolated test config for BaseAgent."""
    ws = tmp_path / "runs" / "test_run_001" / "project"
    ws.mkdir(parents=True, exist_ok=True)
    return Config(
        groq_api_key="gsk_mock_valid_key",
        model_name=DEFAULT_MODEL,
        max_iterations=5,
        execution_timeout_seconds=5,
        require_user_approval=False,
        workspace_dir=ws,
        project_root=tmp_path,
        max_tool_output_chars=4000,
        max_history_messages=30,
    )


class TestLeastPrivilegeEnforcement:
    """Tests ensuring agents cannot call unallowed tools or write outside writable_dirs."""

    def test_agent_cannot_call_unallowed_tool(self, agent_test_config, test_run_dir):
        ArtifactStore(run_id="test_run_001", base_dir=test_run_dir.parent)
        spec = AgentSpec(
            name="ReadOnlyResearcher", allowed_tools=["read_file", "list_files"], writable_dirs=[]
        )
        agent = BaseAgent(spec)
        scoped_registry = agent.build_scoped_registry(agent_test_config)

        # Confirm registry only registered the allowed tools
        registered_names = [t["name"] for t in scoped_registry.list_tools()]
        assert "read_file" in registered_names
        assert "list_files" in registered_names
        assert "create_file" not in registered_names
        assert "execute_python" not in registered_names
        assert "run_shell" not in registered_names

        # Attempt to dispatch forbidden tool
        res = scoped_registry.dispatch("create_file", filename="hack.py", content="evil()")
        assert res["success"] is False
        assert "Tool 'create_file' not found" in res["error"]

    def test_agent_cannot_write_outside_writable_dirs(self, agent_test_config, test_run_dir):
        ArtifactStore(run_id="test_run_001", base_dir=test_run_dir.parent)
        spec = AgentSpec(
            name="DocWriter",
            allowed_tools=["create_file", "read_file"],
            writable_dirs=["docs"],  # Allowed to write ONLY in docs/
        )
        agent = BaseAgent(spec)
        scoped_registry = agent.build_scoped_registry(agent_test_config)

        # 1. Attempt write outside docs/ -> BLOCKED
        res_blocked = scoped_registry.dispatch(
            "create_file", filename="src/malicious.py", content="print('blocked')"
        )
        assert res_blocked["success"] is False
        assert "Permission denied" in res_blocked["error"]
        assert "Allowed write directories: ['docs']" in res_blocked["error"]
        assert not (agent_test_config.workspace_dir / "src" / "malicious.py").exists()

        # 2. Attempt write in root workspace -> BLOCKED
        res_root_blocked = scoped_registry.dispatch(
            "create_file", filename="root_script.py", content="print('blocked')"
        )
        assert res_root_blocked["success"] is False
        assert "Permission denied" in res_root_blocked["error"]

        # 3. Write inside docs/ -> ALLOWED
        res_allowed = scoped_registry.dispatch(
            "create_file", filename="docs/architecture.md", content="# Architecture Documentation"
        )
        assert res_allowed["success"] is True
        doc_file = agent_test_config.workspace_dir / "docs" / "architecture.md"
        assert doc_file.exists()
        assert "# Architecture Documentation" in doc_file.read_text(encoding="utf-8")

    def test_read_only_agent_cannot_write_any_files(self, agent_test_config, test_run_dir):
        spec = AgentSpec(
            name="Auditor",
            allowed_tools=["create_file", "read_file"],
            writable_dirs=[],  # Empty = read only
        )
        agent = BaseAgent(spec)
        scoped_registry = agent.build_scoped_registry(agent_test_config)

        res = scoped_registry.dispatch("create_file", filename="audit.txt", content="audit")
        assert res["success"] is False
        assert "Permission denied: Agent is read-only" in res["error"]


class TestArtifactStoreRoundTrip:
    """Tests JSON and Markdown artifact persistence in ArtifactStore."""

    def test_artifact_store_json_roundtrip(self, test_run_dir):
        store = ArtifactStore(run_id="test_run_001", base_dir=test_run_dir.parent)

        doc = RequirementsDoc(
            project_name="TaskManager",
            summary="A multi-agent task manager",
            target_audience="Developers",
            constraints=["Python 3.10+"],
            requirements=[
                Requirement(
                    id="REQ-1",
                    title="Task Creation",
                    description="User can create tasks",
                    priority="P0",
                    acceptance_criteria=["Task has title", "Task has due date"],
                )
            ],
        )

        # Save JSON
        saved_path = store.save_json("requirements", doc)
        assert saved_path.exists()

        # Load JSON and verify round-trip
        loaded_data = store.load_json("requirements")
        loaded_doc = RequirementsDoc.from_dict(loaded_data)

        assert loaded_doc.project_name == "TaskManager"
        assert loaded_doc.summary == "A multi-agent task manager"
        assert len(loaded_doc.requirements) == 1
        assert loaded_doc.requirements[0].id == "REQ-1"
        assert loaded_doc.requirements[0].priority == "P0"
        assert loaded_doc.requirements[0].acceptance_criteria == [
            "Task has title",
            "Task has due date",
        ]

    def test_artifact_store_markdown_and_project_files(self, test_run_dir):
        store = ArtifactStore(run_id="test_run_001", base_dir=test_run_dir.parent)

        # Markdown artifact
        store.save_markdown("design_notes", "# Design Notes\nDetailed architecture...")
        content = store.load_markdown("design_notes")
        assert "Detailed architecture..." in content

        # Project workspace file
        store.save_project_file("src/app.py", "def run(): print('Ready')")
        code = store.load_project_file("src/app.py")
        assert "def run():" in code
        assert "src/app.py" in store.list_project_files()


class TestArtifactValidators:
    """Tests schema and structural validation of SDLC artifacts."""

    def test_validate_json_string_rejects_bad_json(self):
        # Malformed JSON
        valid, err, data = validate_json_string("{invalid_json: 123")
        assert valid is False
        assert "Malformed JSON" in err
        assert data is None

        # Non-dict JSON
        valid_list, err_list, _ = validate_json_string('["item1", "item2"]')
        assert valid_list is False
        assert "Expected JSON object (dict)" in err_list

        # Markdown wrapped valid JSON
        valid_md, err_md, data_md = validate_json_string('```json\n{"key": "val"}\n```')
        assert valid_md is True
        assert err_md is None
        assert data_md == {"key": "val"}

    def test_validate_requirements_doc_rejects_incomplete_data(self):
        # Missing project_name
        valid, err = validate_requirements_doc({"summary": "A summary", "requirements": []})
        assert valid is False
        assert "project_name" in err

        # Empty requirements
        valid, err = validate_requirements_doc(
            {"project_name": "App", "summary": "Sum", "requirements": []}
        )
        assert valid is False
        assert "non-empty list of 'requirements'" in err

        # Valid requirements doc
        valid_ok, err_ok = validate_requirements_doc(
            {
                "project_name": "App",
                "summary": "Summary",
                "requirements": [
                    {
                        "id": "REQ-1",
                        "title": "Init",
                        "description": "Initialize app",
                        "priority": "P0",
                        "acceptance_criteria": ["Given config When loaded Then app starts"],
                    }
                ],
            }
        )
        assert valid_ok is True
        assert err_ok is None

    def test_validate_design_manifest(self):
        # Missing modules/files
        valid, err = validate_design_manifest({"requirement_map": {}})
        assert valid is False
        assert "modules" in err

        valid_ok, _ = validate_design_manifest(
            {
                "modules": ["core"],
                "files": ["src/main.py"],
                "requirement_map": {"REQ-1": ["src/main.py"]},
            }
        )
        assert valid_ok is True

    def test_validate_test_and_review_reports(self):
        # Test report count mismatch
        valid, err = validate_test_report({"total": 2, "passed": 2, "failed": 1})
        assert valid is False
        assert "total count" in err

        # Review report invalid verdict
        valid_rev, err_rev = validate_review_report({"verdict": "unknown_verdict", "findings": []})
        assert valid_rev is False
        assert "verdict" in err_rev


class TestRepairRetryLoop:
    """Tests single repair retry mechanism on schema validation errors."""

    def test_repair_retry_recovers_valid_output(self, agent_test_config, test_run_dir):
        store = ArtifactStore(run_id="test_run_001", base_dir=test_run_dir.parent)
        event_logger = EventLogger(run_id="test_run_001", base_dir=test_run_dir.parent)

        spec = AgentSpec(
            name="RequirementsAgent",
            allowed_tools=[],
            writable_dirs=[],
            expected_artifact_type="requirements",
        )
        agent = BaseAgent(spec)

        mock_llm = MagicMock()
        mock_llm.format_tool_schema.return_value = []

        # Turn 1: Model emits invalid JSON (missing project_name & requirements)
        bad_response = LLMResponse(content='{"summary": "Incomplete doc"}', tool_calls=[])

        # Turn 2: After repair prompt, model emits valid RequirementsDoc JSON
        valid_json = json.dumps(
            {
                "project_name": "RepairProject",
                "summary": "Recovered project specification",
                "requirements": [
                    {
                        "id": "REQ-1",
                        "title": "Feature A",
                        "description": "Do feature A",
                        "priority": "P0",
                        "acceptance_criteria": ["Given user action When processed Then succeed"],
                    }
                ],
            }
        )
        recovered_response = LLMResponse(content=valid_json, tool_calls=[])

        mock_llm.chat.side_effect = [bad_response, recovered_response]

        ctx = AgentContext(
            run_id="test_run_001",
            task="Specify software requirements",
            store=store,
            event_logger=event_logger,
            config=agent_test_config,
            llm_client=mock_llm,
        )

        outcome: AgentOutcome = agent.run(ctx)

        assert outcome.success is True
        assert outcome.correction_attempts == 1
        assert "requirements" in outcome.artifacts
        assert outcome.artifacts["requirements"]["project_name"] == "RepairProject"

        # Check recorded events
        events = event_logger.read_events()
        event_types = [e["event_type"] for e in events]
        assert "agent_start" in event_types
        assert "validation_failure" in event_types
        assert "repair_retry" in event_types
        assert "repair_success" in event_types
        assert "agent_finish" in event_types

    def test_repair_retry_fails_after_exactly_one_attempt(self, agent_test_config, test_run_dir):
        store = ArtifactStore(run_id="test_run_001", base_dir=test_run_dir.parent)
        event_logger = EventLogger(run_id="test_run_001", base_dir=test_run_dir.parent)

        spec = AgentSpec(
            name="RequirementsAgent",
            allowed_tools=[],
            writable_dirs=[],
            expected_artifact_type="requirements",
        )
        agent = BaseAgent(spec)

        mock_llm = MagicMock()
        mock_llm.format_tool_schema.return_value = []

        # Both attempts produce invalid JSON
        bad_1 = LLMResponse(content='{"broken": true}', tool_calls=[])
        bad_2 = LLMResponse(content='{"still_broken": true}', tool_calls=[])
        mock_llm.chat.side_effect = [bad_1, bad_2]

        ctx = AgentContext(
            run_id="test_run_001",
            task="Specify software requirements",
            store=store,
            event_logger=event_logger,
            config=agent_test_config,
            llm_client=mock_llm,
        )

        outcome: AgentOutcome = agent.run(ctx)

        assert outcome.success is False
        assert outcome.correction_attempts == 1
        assert "Validation failed after repair retry" in outcome.error
        # Confirm chat was called exactly 2 times (initial + exactly 1 repair retry)
        assert mock_llm.chat.call_count == 2

        events = event_logger.read_events()
        event_types = [e["event_type"] for e in events]
        assert "validation_failure" in event_types
        assert "repair_retry" in event_types
        assert "repair_failed" in event_types
