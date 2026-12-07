"""
Unit tests for Step 3: Requirements Analyst & System Architect Agents.
Validates:
- Requirements Analyst agent with mocked LLM (requirements.md, requirements.json, Given/When/Then, R-xxx IDs).
- Architect agent with mocked LLM (design.md, manifest.json, relative paths in src/ and tests/, requirement_map).
- Validator enforcement: unique IDs, required acceptance criteria, relative paths in src/tests, no duplicates, full mapping.
- Least-privilege boundary enforcement: both agents blocked from writing into src/.
"""

import json
from unittest.mock import MagicMock

import pytest

from agent.llm_client import LLMResponse, ToolCallRequest
from config import DEFAULT_MODEL, Config
from devfactory.agents.base import AgentContext
from devfactory.agents.design import create_design_agent
from devfactory.agents.requirements import create_requirements_agent
from devfactory.artifacts.store import ArtifactStore
from devfactory.artifacts.validators import validate_design_manifest, validate_requirements_doc
from devfactory.observability.events import EventLogger


@pytest.fixture
def run_env(tmp_path):
    """Sets up an isolated run environment for testing."""
    run_id = "step3_test_run"
    store = ArtifactStore(run_id=run_id, base_dir=tmp_path / "runs")
    event_logger = EventLogger(run_id=run_id, base_dir=tmp_path / "runs")
    cfg = Config(
        groq_api_key="gsk_mock_valid_key",
        model_name=DEFAULT_MODEL,
        max_iterations=5,
        execution_timeout_seconds=5,
        require_user_approval=False,
        workspace_dir=store.run_dir,
        project_root=tmp_path,
        max_tool_output_chars=4000,
        max_history_messages=30,
    )
    return {
        "run_id": run_id,
        "store": store,
        "event_logger": event_logger,
        "config": cfg,
        "tmp_path": tmp_path,
    }


class TestRequirementsAnalyst:
    """Tests for the Requirements Analyst Agent and its validator."""

    def test_requirements_analyst_mocked_success(self, run_env):
        agent = create_requirements_agent()
        mock_llm = MagicMock()
        mock_llm.format_tool_schema.return_value = []

        md_content = (
            "# Library Management REST API Specification\n\n"
            "## Assumptions\n- SQLite local persistence.\n\n"
            "## Requirements\n### R-001: Add Book\n"
            "- Given book data When submitted Then save book."
        )

        req_json_obj = {
            "project_name": "LibraryManagementAPI",
            "summary": "RESTful API for managing library books, patrons, and checkouts.",
            "assumptions": [
                "SQLite is used for local storage in single-instance mode.",
                "Authentication is omitted for MVP phase.",
            ],
            "requirements": [
                {
                    "id": "R-001",
                    "title": "Create Book",
                    "description": "API allows registering a new book with title, author, and ISBN.",
                    "priority": "P0",
                    "acceptance_criteria": [
                        "Given valid book payload When POST /api/books is called Then return HTTP 201 with created book record."
                    ],
                },
                {
                    "id": "R-002",
                    "title": "Search Books",
                    "description": "API allows searching books by title or author query.",
                    "priority": "P1",
                    "acceptance_criteria": [
                        "Given query parameter 'q=Python' When GET /api/books?q=Python is called Then return HTTP 200 with matching items."
                    ],
                },
            ],
            "non_functional_requirements": [
                {
                    "id": "R-003",
                    "title": "Response Latency",
                    "description": "API responses must complete within 200ms.",
                    "priority": "P1",
                    "acceptance_criteria": [
                        "Given a loaded database of 1000 items When single book is requested Then latency is under 200ms."
                    ],
                }
            ],
        }

        # Turn 1: Agent creates requirements.md
        turn_1 = LLMResponse(
            content="Creating requirements.md",
            tool_calls=[
                ToolCallRequest(
                    id="call_1",
                    tool_name="create_file",
                    arguments={"filename": "artifacts/requirements.md", "content": md_content},
                )
            ],
        )
        # Turn 2: Agent creates requirements.json and outputs JSON
        turn_2 = LLMResponse(
            content=json.dumps(req_json_obj),
            tool_calls=[
                ToolCallRequest(
                    id="call_2",
                    tool_name="create_file",
                    arguments={
                        "filename": "artifacts/requirements.json",
                        "content": json.dumps(req_json_obj, indent=2),
                    },
                )
            ],
        )
        # Turn 3: Conclude
        turn_3 = LLMResponse(content=json.dumps(req_json_obj), tool_calls=[])

        mock_llm.chat.side_effect = [turn_1, turn_2, turn_3]

        ctx = AgentContext(
            run_id=run_env["run_id"],
            task="Build a library management REST API",
            store=run_env["store"],
            event_logger=run_env["event_logger"],
            config=run_env["config"],
            llm_client=mock_llm,
        )

        outcome = agent.run(ctx)
        assert outcome.success is True
        assert "requirements" in outcome.artifacts
        data = outcome.artifacts["requirements"]
        assert data["project_name"] == "LibraryManagementAPI"
        assert len(data["requirements"]) == 2

        # Verify files on disk
        req_md = run_env["store"].load_markdown("requirements")
        assert "Library Management REST API" in req_md
        req_json = run_env["store"].load_json("requirements")
        assert req_json["requirements"][0]["id"] == "R-001"

    def test_validator_rejects_duplicate_requirement_ids(self):
        bad_doc = {
            "project_name": "LibApp",
            "summary": "Summary",
            "requirements": [
                {
                    "id": "R-001",
                    "title": "Feature 1",
                    "description": "Desc 1",
                    "acceptance_criteria": ["Given X When Y Then Z"],
                },
                {
                    "id": "R-001",  # Duplicate ID
                    "title": "Feature 2",
                    "description": "Desc 2",
                    "acceptance_criteria": ["Given A When B Then C"],
                },
            ],
        }
        valid, err = validate_requirements_doc(bad_doc)
        assert valid is False
        assert "Duplicate requirement ID 'R-001'" in err

    def test_validator_rejects_missing_acceptance_criteria(self):
        bad_doc = {
            "project_name": "LibApp",
            "summary": "Summary",
            "requirements": [
                {
                    "id": "R-001",
                    "title": "Feature 1",
                    "description": "Desc 1",
                    "acceptance_criteria": [],  # Empty!
                }
            ],
        }
        valid, err = validate_requirements_doc(bad_doc)
        assert valid is False
        assert "at least one testable acceptance criterion" in err

    def test_requirements_agent_cannot_write_to_src(self, run_env):
        agent = create_requirements_agent()
        scoped_registry = agent.build_scoped_registry(run_env["config"])

        res = scoped_registry.dispatch("create_file", filename="src/app.py", content="evil()")
        assert res["success"] is False
        assert "Permission denied" in res["error"]
        assert "Allowed write directories: ['artifacts']" in res["error"]


class TestSystemArchitect:
    """Tests for the System Architect Agent and its validator."""

    def test_architect_mocked_success(self, run_env):
        # Pre-populate requirements.json in artifacts
        req_obj = {
            "project_name": "LibraryManagementAPI",
            "summary": "Library REST API",
            "requirements": [
                {
                    "id": "R-001",
                    "title": "Add Book",
                    "description": "...",
                    "acceptance_criteria": ["Given ..."],
                },
                {
                    "id": "R-002",
                    "title": "Search",
                    "description": "...",
                    "acceptance_criteria": ["Given ..."],
                },
            ],
        }
        run_env["store"].save_json("requirements", req_obj)

        agent = create_design_agent()
        mock_llm = MagicMock()
        mock_llm.format_tool_schema.return_value = []

        manifest_obj = {
            "modules": ["models", "storage", "api"],
            "files": [
                "src/models.py",
                "src/storage.py",
                "src/api.py",
                "tests/test_models.py",
                "tests/test_storage.py",
                "tests/test_api.py",
            ],
            "endpoints": ["POST /api/books - Create new book", "GET /api/books - Search books"],
            "data_models": ["Book(id: str, title: str, author: str, isbn: str, available: bool)"],
            "requirement_map": {
                "R-001": ["src/models.py", "src/storage.py", "src/api.py", "tests/test_api.py"],
                "R-002": ["src/storage.py", "src/api.py", "tests/test_api.py"],
            },
            "architecture_notes": "Flask/Standard HTTP service backed by SQLite and typed data models.",
        }

        # Turn 1: Architect creates artifacts/design.md
        turn_1 = LLMResponse(
            content="Creating design.md",
            tool_calls=[
                ToolCallRequest(
                    id="call_d1",
                    tool_name="create_file",
                    arguments={
                        "filename": "artifacts/design.md",
                        "content": "# Architecture Design\nDetailed architecture...",
                    },
                )
            ],
        )
        # Turn 2: Architect creates artifacts/manifest.json
        turn_2 = LLMResponse(
            content=json.dumps(manifest_obj),
            tool_calls=[
                ToolCallRequest(
                    id="call_d2",
                    tool_name="create_file",
                    arguments={
                        "filename": "artifacts/manifest.json",
                        "content": json.dumps(manifest_obj, indent=2),
                    },
                )
            ],
        )
        turn_3 = LLMResponse(content=json.dumps(manifest_obj), tool_calls=[])

        mock_llm.chat.side_effect = [turn_1, turn_2, turn_3]

        ctx = AgentContext(
            run_id=run_env["run_id"],
            task="Design the Library Management REST API",
            store=run_env["store"],
            event_logger=run_env["event_logger"],
            config=run_env["config"],
            llm_client=mock_llm,
        )

        outcome = agent.run(ctx)
        assert outcome.success is True
        assert "manifest" in outcome.artifacts
        manifest = outcome.artifacts["manifest"]
        assert "models" in manifest["modules"]
        assert "src/api.py" in manifest["files"]
        assert "R-001" in manifest["requirement_map"]

        # Confirm on-disk artifacts
        design_md = run_env["store"].load_markdown("design")
        assert "Architecture Design" in design_md
        loaded_manifest = run_env["store"].load_json("manifest")
        assert len(loaded_manifest["files"]) == 6

    def test_validator_rejects_files_outside_src_or_tests(self):
        bad_manifest = {
            "modules": ["main"],
            "files": ["main.py", "src/helper.py"],  # main.py is not inside src/ or tests/
            "requirement_map": {"R-001": ["src/helper.py"]},
        }
        valid, err = validate_design_manifest(bad_manifest)
        assert valid is False
        assert "Every file path must be inside src/ or tests/" in err

    def test_validator_rejects_duplicate_files(self):
        bad_manifest = {
            "modules": ["app"],
            "files": ["src/app.py", "src/app.py"],  # Duplicate
            "requirement_map": {"R-001": ["src/app.py"]},
        }
        valid, err = validate_design_manifest(bad_manifest)
        assert valid is False
        assert "duplicate file paths" in err

    def test_validator_rejects_unmapped_requirements(self):
        manifest = {
            "modules": ["app"],
            "files": ["src/app.py", "tests/test_app.py"],
            "requirement_map": {
                "R-001": ["src/app.py"]
                # Missing R-002!
            },
        }
        valid, err = validate_design_manifest(manifest, expected_requirements=["R-001", "R-002"])
        assert valid is False
        assert "R-002" in err

    def test_architect_agent_cannot_write_to_src(self, run_env):
        agent = create_design_agent()
        scoped_registry = agent.build_scoped_registry(run_env["config"])

        res = scoped_registry.dispatch("create_file", filename="src/models.py", content="# Code")
        assert res["success"] is False
        assert "Permission denied" in res["error"]
        assert "Allowed write directories: ['artifacts']" in res["error"]
