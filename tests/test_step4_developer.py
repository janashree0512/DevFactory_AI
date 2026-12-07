"""
tests/test_step4_developer.py
=============================
Tests for Step 4 Developer Agent:
1. Mocked LLM implements 3 files in dependency order from manifest.json.
2. Compilation failure triggers an automated fix loop and re-verification.
3. Least-privilege write boundaries block writes outside src/.
4. Gate G3 quality evaluation (py_compile + ruff).
"""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from agent.llm_client import LLMResponse, ToolCallRequest
from config import DEFAULT_MODEL, Config
from devfactory.agents.base import AgentContext
from devfactory.agents.coding import create_developer_agent
from devfactory.artifacts.store import ArtifactStore
from devfactory.observability.events import EventLogger
from devfactory.orchestrator.gates import evaluate_gate_g3


@pytest.fixture
def run_env(tmp_path):
    """Sets up an isolated run environment for testing."""
    run_id = "step4_test_run"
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


class TestDeveloperAgent:
    """Unit tests verifying DeveloperAgent file generation, repair loops, and security."""

    def test_mocked_llm_writes_three_files_in_order(self, run_env):
        store: ArtifactStore = run_env["store"]
        manifest = {
            "modules": ["models", "db", "main"],
            "files": ["src/models.py", "src/db.py", "src/main.py"],
            "endpoints": [],
            "data_models": ["Item(id: int, name: str)"],
            "requirement_map": {"R-001": ["src/models.py", "src/db.py", "src/main.py"]},
            "architecture_notes": "Layered microservice architecture",
        }
        store.save_json("manifest", manifest)
        store.save_markdown("design", "# Technical Design\nUse SQLite.")

        agent = create_developer_agent()
        mock_llm = MagicMock()
        mock_llm.format_tool_schema.return_value = []

        # Model generates code for each file in order
        file_codes = {
            "src/models.py": "from dataclasses import dataclass\n\n@dataclass\nclass Item:\n    id: int\n    name: str\n",
            "src/db.py": "from src.models import Item\n\ndef get_items():\n    return [Item(id=1, name='test')]\n",
            "src/main.py": "from src.db import get_items\n\ndef run():\n    return get_items()\n",
        }

        # Track which files have been written to avoid duplicate tool calls.
        written_files: set[str] = set()

        def mock_chat(messages, tools=None, temperature=0.2):
            # Determine target from the original task description (first user message).
            user_messages = [m for m in messages if m.get("role") == "user"]
            first_user = str(user_messages[0].get("content", "")) if user_messages else ""
            target = None
            for fname in file_codes:
                if fname in first_user and fname not in written_files:
                    target = fname
                    break

            if target:
                code = file_codes[target]
                written_files.add(target)
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id=f"call_{Path(target).stem}",
                            tool_name="create_file",
                            arguments={"filename": target, "content": code},
                        )
                    ],
                    prompt_tokens=200,
                    completion_tokens=50,
                    total_tokens=250,
                )
            # No more work to do for this file — signal completion.
            return LLMResponse(
                content="File creation complete.",
                tool_calls=[],
                prompt_tokens=100,
                completion_tokens=20,
                total_tokens=120,
            )

        mock_llm.chat.side_effect = mock_chat

        ctx = AgentContext(
            run_id=run_env["run_id"],
            task="Implement project files",
            store=store,
            stage="coding",
            event_logger=run_env["event_logger"],
            config=run_env["config"],
            llm_client=mock_llm,
        )

        outcome = agent.run(ctx)

        assert outcome.success is True
        assert len(outcome.artifacts["files"]) == 3
        assert (store.project_dir / "src" / "models.py").exists()
        assert (store.project_dir / "src" / "db.py").exists()
        assert (store.project_dir / "src" / "main.py").exists()
        assert outcome.tokens > 0
        assert "src/models.py" in outcome.per_file_metrics
        assert outcome.per_file_metrics["src/models.py"]["verified"] is True

    def test_compile_failure_triggers_fix_and_reverification(self, run_env):
        store: ArtifactStore = run_env["store"]
        manifest = {
            "modules": ["broken"],
            "files": ["src/broken.py"],
            "endpoints": [],
            "data_models": [],
            "requirement_map": {"R-001": ["src/broken.py"]},
            "architecture_notes": "Self healing test",
        }
        store.save_json("manifest", manifest)

        agent = create_developer_agent()
        mock_llm = MagicMock()
        mock_llm.format_tool_schema.return_value = []

        call_count = 0

        def mock_chat(messages, tools=None, temperature=0.2):
            nonlocal call_count
            call_count += 1
            last_content = str(messages[-1].get("content", ""))

            # First turn: intentionally output invalid Python syntax
            if "Verification failed" not in last_content and call_count == 1:
                bad_code = "def calc(x) return x + 1\n"  # missing colon
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="call_bad",
                            tool_name="create_file",
                            arguments={"filename": "src/broken.py", "content": bad_code},
                        )
                    ],
                    prompt_tokens=100,
                    completion_tokens=30,
                    total_tokens=130,
                )
            elif "Verification failed" in last_content:
                # Repair turn: provide fixed syntax
                fixed_code = "def calc(x):\n    return x + 1\n"
                return LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCallRequest(
                            id="call_fixed",
                            tool_name="create_file",
                            arguments={
                                "filename": "src/broken.py",
                                "content": fixed_code,
                                "overwrite": True,
                            },
                        )
                    ],
                    prompt_tokens=150,
                    completion_tokens=40,
                    total_tokens=190,
                )
            return LLMResponse(
                content="Finished.",
                tool_calls=[],
                prompt_tokens=50,
                completion_tokens=10,
                total_tokens=60,
            )

        mock_llm.chat.side_effect = mock_chat

        ctx = AgentContext(
            run_id=run_env["run_id"],
            task="Implement broken file and fix",
            store=store,
            stage="coding",
            event_logger=run_env["event_logger"],
            config=run_env["config"],
            llm_client=mock_llm,
        )

        outcome = agent.run(ctx)

        assert outcome.success is True
        assert outcome.correction_attempts >= 1
        assert outcome.per_file_metrics["src/broken.py"]["verified"] is True
        fixed_content = (store.project_dir / "src" / "broken.py").read_text()
        assert "def calc(x):" in fixed_content

    def test_writes_outside_src_are_blocked(self, run_env):
        store: ArtifactStore = run_env["store"]
        agent = create_developer_agent()
        scoped_registry = agent.build_scoped_registry(run_env["config"])

        # 1. Attempt writing to tests/ should be blocked
        res_test = scoped_registry.dispatch(
            "create_file", filename="tests/test_unauthorized.py", content="# fail"
        )
        assert res_test["success"] is False
        assert "Allowed write directories: ['src']" in res_test["error"]

        # 2. Attempt writing to root should be blocked
        res_root = scoped_registry.dispatch(
            "create_file", filename="unauthorized.py", content="# fail"
        )
        assert res_root["success"] is False
        assert "Allowed write directories: ['src']" in res_root["error"]

        # 3. Writing to src/ should succeed
        res_src = scoped_registry.dispatch(
            "create_file", filename="src/valid_module.py", content="x = 1"
        )
        assert res_src["success"] is True
        assert (store.project_dir / "src" / "valid_module.py").exists()


class TestGateG3:
    """Unit tests for Gate G3 quality evaluations."""

    def test_gate_g3_passes_on_valid_code(self, tmp_path):
        src_dir = tmp_path / "src"
        src_dir.mkdir(parents=True)
        (src_dir / "good.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n")

        # Create ruff.toml
        (tmp_path / "ruff.toml").write_text("[lint]\nselect = ['E', 'F']\n")

        gate = evaluate_gate_g3(tmp_path)
        assert gate.passed is True
        assert "Gate G3 passed" in gate.message

    def test_gate_g3_fails_on_syntax_error(self, tmp_path):
        src_dir = tmp_path / "src"
        src_dir.mkdir(parents=True)
        (src_dir / "bad.py").write_text("def invalid_syntax(\n")

        gate = evaluate_gate_g3(tmp_path)
        assert gate.passed is False
        assert "failed compilation" in gate.message

    def test_gate_g3_fails_when_no_files(self, tmp_path):
        gate = evaluate_gate_g3(tmp_path)
        assert gate.passed is False
        assert "No Python files found" in gate.message
