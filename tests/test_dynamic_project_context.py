"""
tests/test_dynamic_project_context.py
=====================================
Regression tests proving dynamic project-idea propagation throughout DevFactory AI:
1. Different product ideas (e.g. To-Do List vs Expense Tracker) flow cleanly from
   PipelineConfig through ALL 7 agents (including Developer, Tester, Debugger,
   Reviewer, Documenter) with project-specific requirements, design, code, tests,
   and README—never leaking prior runs or hardcoded project templates.
2. Quota fallback models and --resume / paused recovery preserve the run's exact
   project_idea.
3. Individual agents resolve project_idea from context or store state.json when
   invoked standalone.
"""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from agent.llm_client import DailyQuotaExceededError, LLMResponse, ToolCallRequest
from config import Config, DEFAULT_MODEL
from devfactory.agents.base import AgentContext, resolve_project_idea
from devfactory.agents.coding import DeveloperAgent
from devfactory.agents.debugging import create_debugger_agent
from devfactory.agents.documenter import create_documenter_agent, generate_project_readme
from devfactory.agents.review import create_reviewer_agent
from devfactory.agents.testing import create_tester_agent
from devfactory.artifacts.models import AgentOutcome
from devfactory.artifacts.store import ArtifactStore
from devfactory.observability.events import EventLogger
from devfactory.orchestrator.gates import GateResult, evaluate_gate_g2, evaluate_gate_g3
from devfactory.orchestrator.pipeline import FactoryPipeline, PipelineConfig


def _make_cfg(workspace_dir: Path, project_root: Path | None = None) -> Config:
    return Config(
        groq_api_key="gsk_mock_dynamic_ctx_key_123456",
        model_name=DEFAULT_MODEL,
        max_iterations=8,
        execution_timeout_seconds=15,
        require_user_approval=False,
        workspace_dir=workspace_dir,
        project_root=project_root or workspace_dir,
        max_tool_output_chars=8000,
        max_history_messages=20,
    )


def _domain_spec_for_idea(idea: str) -> dict[str, str]:
    """Return realistic mocked domain payloads tailored dynamically to `idea`."""
    low = idea.lower()
    if "to-do" in low or "todo" in low:
        return {
            "name": "TodoTaskApp",
            "module": "todos",
            "rid": "R-001",
            "title": "Manage Tasks",
            "entity": "TodoItem",
            "src_code": (
                '"""Todo module."""\n\n'
                "def create_todo(title: str) -> dict[str, str]:\n"
                '    """Create a task."""\n'
                '    return {"title": title, "status": "open"}\n'
            ),
            "bug_line": 'return {"title": title, "status": "wrong"}',
            "fix_line": 'return {"title": title, "status": "open"}',
            "test_code": (
                "from src.todos import create_todo\n\n"
                "def test_r001_create_todo():\n"
                '    """[R-001] Verify todo creation."""\n'
                '    res = create_todo("Buy milk")\n'
                '    assert res["status"] == "open"\n'
            ),
            "readme": "# TodoTaskApp\n## Setup\nInstall deps.\n## Usage\nRun todo app.\n## Tests\nRun pytest.\n",
        }
    return {
        "name": "ExpenseTrackerCLI",
        "module": "expenses",
        "rid": "R-001",
        "title": "Record Expense",
        "entity": "ExpenseEntry",
        "src_code": (
            '"""Expense module."""\n\n'
            "def record_expense(category: str, amount: float) -> dict:\n"
            '    """Record an expense."""\n'
            '    return {"category": category, "amount": amount}\n'
        ),
        "bug_line": 'return {"category": category, "amount": -1}',
        "fix_line": 'return {"category": category, "amount": amount}',
        "test_code": (
            "from src.expenses import record_expense\n\n"
            "def test_r001_record_expense():\n"
            '    """[R-001] Verify expense recording."""\n'
            '    res = record_expense("Food", 12.5)\n'
            '    assert res["amount"] == 12.5\n'
        ),
        "readme": "# ExpenseTrackerCLI\n## Setup\nInstall deps.\n## Usage\nRun expense tracker.\n## Tests\nRun pytest.\n",
    }


def test_different_ideas_produce_distinct_project_artifacts_and_context(tmp_path):
    """All 7 stages receive the run's exact project_idea and produce idea-specific artifacts."""
    base_dir = tmp_path / "runs"
    project_root = Path(__file__).resolve().parent.parent

    ideas = [
        ("run_todo", "Build a To-Do List application with Python and SQLite"),
        ("run_expense", "Build an Expense Tracker CLI with Python and SQLite"),
    ]

    recorded_contexts: dict[str, list[tuple[str, str, str]]] = {}

    for run_id, idea in ideas:
        spec = _domain_spec_for_idea(idea)
        mod = spec["module"]
        store = ArtifactStore(run_id=run_id, base_dir=base_dir)
        el = EventLogger(run_id=run_id, base_dir=base_dir)
        recorded_contexts[run_id] = []

        def _make_agent_recorder(stage_label: str, mode: str, _spec=spec, _mod=mod, _run=run_id):
            def _run_side_effect(ctx: AgentContext):
                recorded_contexts[_run].append(
                    (stage_label, ctx.project_idea, ctx.state.get("project_idea", ""))
                )
                if mode == "req":
                    req = {
                        "project_name": _spec["name"],
                        "summary": f"Implementation for {ctx.project_idea}",
                        "requirements": [
                            {
                                "id": _spec["rid"],
                                "title": _spec["title"],
                                "description": f"Core flow for {_spec['entity']}",
                                "priority": "P0",
                                "acceptance_criteria": [
                                    f"Given input When executed Then {_spec['entity']} works."
                                ],
                            }
                        ],
                    }
                    store.save_json("requirements.json", req)
                    store.save_markdown("requirements", f"# {_spec['name']}\n{ctx.project_idea}\n")
                    return AgentOutcome(
                        success=True, artifacts={"requirements": req}, tokens=50, duration=0.1
                    )
                if mode == "des":
                    man = {
                        "modules": [_mod],
                        "files": [f"src/{_mod}.py", f"tests/test_{_mod}.py"],
                        "endpoints": [],
                        "data_models": [f"{_spec['entity']}(id: str)"],
                        "requirement_map": {
                            _spec["rid"]: [f"src/{_mod}.py", f"tests/test_{_mod}.py"]
                        },
                    }
                    store.save_json("manifest.json", man)
                    store.save_markdown("design", f"# {_spec['name']} Design\nModule: {_mod}\n")
                    return AgentOutcome(
                        success=True, artifacts={"manifest": man}, tokens=50, duration=0.1
                    )
                if mode == "dev":
                    store.save_project_file(f"src/{_mod}.py", _spec["src_code"])
                    return AgentOutcome(
                        success=True,
                        artifacts={"files": [f"src/{_mod}.py"]},
                        tokens=80,
                        duration=0.1,
                    )
                if mode == "tst":
                    store.save_project_file(f"tests/test_{_mod}.py", _spec["test_code"])
                    rep = {
                        "total": 1,
                        "passed": 1,
                        "failed": 0,
                        "failures": [],
                        "coverage": 100.0,
                        "summary": "1 passed",
                    }
                    store.save_json("test_report.json", rep)
                    return AgentOutcome(
                        success=True, artifacts={"test_report": rep}, tokens=60, duration=0.1
                    )
                if mode == "rev":
                    rev = {
                        "verdict": "pass",
                        "summary": f"Clean review for {_spec['name']}",
                        "findings": [],
                    }
                    store.save_json("review.json", rev)
                    store.save_markdown("review", f"# Review: {_spec['name']}\n")
                    return AgentOutcome(
                        success=True,
                        artifacts={"review_report": rev, "deterministic": False},
                        tokens=40,
                        duration=0.1,
                    )
                store.save_project_file("README.md", _spec["readme"])
                store.save_project_file(
                    "docs/ARCHITECTURE.md", f"# Architecture for {_spec['name']}\n"
                )
                return AgentOutcome(
                    success=True, artifacts={"deterministic": False}, tokens=30, duration=0.1
                )

            m = MagicMock()
            m.run.side_effect = _run_side_effect
            return m

        with (
            patch(
                "devfactory.orchestrator.pipeline.create_requirements_agent",
                return_value=_make_agent_recorder("requirements", "req"),
            ),
            patch(
                "devfactory.orchestrator.pipeline.create_design_agent",
                return_value=_make_agent_recorder("design", "des"),
            ),
            patch(
                "devfactory.orchestrator.pipeline.create_developer_agent",
                return_value=_make_agent_recorder("development", "dev"),
            ),
            patch(
                "devfactory.orchestrator.pipeline.create_tester_agent",
                return_value=_make_agent_recorder("testing", "tst"),
            ),
            patch(
                "devfactory.orchestrator.pipeline.create_reviewer_agent",
                return_value=_make_agent_recorder("review", "rev"),
            ),
            patch(
                "devfactory.orchestrator.pipeline.create_documenter_agent",
                return_value=_make_agent_recorder("documentation", "doc"),
            ),
            patch(
                "devfactory.orchestrator.pipeline.evaluate_gate_g3",
                return_value=GateResult(name="G3", passed=True, message="OK"),
            ),
            patch(
                "devfactory.orchestrator.pipeline.evaluate_gate_g4",
                return_value=GateResult(name="G4", passed=True, message="OK"),
            ),
            patch(
                "devfactory.orchestrator.pipeline.evaluate_gate_g5",
                return_value=GateResult(name="G5", passed=True, message="OK"),
            ),
            patch(
                "devfactory.orchestrator.pipeline.evaluate_gate_g6",
                return_value=GateResult(name="G6", passed=True, message="OK"),
            ),
        ):
            pipe = FactoryPipeline(
                config=PipelineConfig(idea=idea, run_id=run_id, reuse_existing=False),
                store=store,
                event_logger=el,
                app_config=_make_cfg(tmp_path, project_root=project_root),
            )
            final_state = pipe.run()

        assert final_state.status == "completed"
        assert final_state.idea == idea
        for stg_label, ctx_idea, state_idea in recorded_contexts[run_id]:
            assert ctx_idea == idea, f"{stg_label} missed ctx.project_idea"
            assert state_idea == idea, f"{stg_label} missed state['project_idea']"

    todo_req = json.loads(
        (base_dir / "run_todo" / "artifacts" / "requirements.json").read_text(encoding="utf-8")
    )
    exp_req = json.loads(
        (base_dir / "run_expense" / "artifacts" / "requirements.json").read_text(encoding="utf-8")
    )
    assert todo_req["project_name"] == "TodoTaskApp"
    assert exp_req["project_name"] == "ExpenseTrackerCLI"

    todo_readme = (base_dir / "run_todo" / "project" / "README.md").read_text(encoding="utf-8")
    exp_readme = (base_dir / "run_expense" / "project" / "README.md").read_text(encoding="utf-8")
    assert "TodoTaskApp" in todo_readme and "ExpenseTrackerCLI" not in todo_readme
    assert "ExpenseTrackerCLI" in exp_readme and "TodoTaskApp" not in exp_readme


def test_fallback_model_and_resume_preserve_project_idea(tmp_path):
    """Fallback models on quota error and --resume keep the exact run project_idea."""
    base_dir = tmp_path / "runs"
    run_id = "run_todo_fallback_resume"
    idea = "Build an Inventory Management System with Python and SQLite"
    store = ArtifactStore(run_id=run_id, base_dir=base_dir)
    el = EventLogger(run_id=run_id, base_dir=base_dir)

    seen_calls: list[tuple[str, str, str]] = []

    def _req_agent_factory(model: str = DEFAULT_MODEL):
        m = MagicMock()

        def _run(ctx: AgentContext):
            seen_calls.append(("requirements", model, ctx.project_idea))
            if model == "openai/gpt-oss-120b":
                raise DailyQuotaExceededError(
                    "TPD hit", limit=200000, used=200000, requested=1000, model=model
                )
            req = {
                "project_name": "InventorySys",
                "summary": f"Tracks stock: {ctx.project_idea}",
                "requirements": [
                    {
                        "id": "R-001",
                        "title": "Add Stock Item",
                        "description": "Add item to inventory.",
                        "priority": "P0",
                        "acceptance_criteria": ["Given item When added Then stored."],
                    }
                ],
            }
            store.save_json("requirements.json", req)
            return AgentOutcome(
                success=True, artifacts={"requirements": req}, tokens=50, duration=0.1
            )

        m.run.side_effect = _run
        return m

    def _des_agent_factory(model: str = DEFAULT_MODEL):
        m = MagicMock()

        def _run(ctx: AgentContext):
            seen_calls.append(("design", model, ctx.project_idea))
            raise DailyQuotaExceededError(
                "TPD also hit on fallback", limit=200000, used=200000, requested=1000, model=model
            )

        m.run.side_effect = _run
        return m

    with (
        patch(
            "devfactory.orchestrator.pipeline.create_requirements_agent",
            side_effect=_req_agent_factory,
        ),
        patch(
            "devfactory.orchestrator.pipeline.create_design_agent", side_effect=_des_agent_factory
        ),
    ):
        p1 = FactoryPipeline(
            config=PipelineConfig(
                idea=idea,
                run_id=run_id,
                model_name="openai/gpt-oss-120b",
                use_stage_routing=False,
                auto_fallback=True,
            ),
            store=store,
            event_logger=el,
        )
        st1 = p1.run()

    assert st1.status == "paused_quota"
    # Fallback model (20b) received identical project_idea as primary (120b)
    assert ("requirements", "openai/gpt-oss-120b", idea) in seen_calls
    assert ("requirements", "openai/gpt-oss-20b", idea) in seen_calls

    # Resume even if caller passes empty/stale idea -> stored state.json idea stays authoritative
    resumed_design_ideas: list[str] = []

    def _des_resume_factory(model: str = DEFAULT_MODEL):
        m = MagicMock()

        def _run(ctx: AgentContext):
            resumed_design_ideas.append(ctx.project_idea)
            man = {
                "modules": ["inventory"],
                "files": ["src/inventory.py", "tests/test_inventory.py"],
                "endpoints": [],
                "data_models": ["Item(sku: str, qty: int)"],
                "requirement_map": {"R-001": ["src/inventory.py", "tests/test_inventory.py"]},
            }
            store.save_json("manifest.json", man)
            return AgentOutcome(success=True, artifacts={"manifest": man}, tokens=40, duration=0.1)

        m.run.side_effect = _run
        return m

    with (
        patch(
            "devfactory.orchestrator.pipeline.create_design_agent", side_effect=_des_resume_factory
        ),
        patch("devfactory.orchestrator.pipeline.create_developer_agent") as m_dev,
        patch("devfactory.orchestrator.pipeline.create_tester_agent") as m_tst,
        patch("devfactory.orchestrator.pipeline.create_reviewer_agent") as m_rev,
        patch("devfactory.orchestrator.pipeline.create_documenter_agent") as m_doc,
        patch(
            "devfactory.orchestrator.pipeline.evaluate_gate_g3",
            return_value=GateResult(name="G3", passed=True, message="OK"),
        ),
        patch(
            "devfactory.orchestrator.pipeline.evaluate_gate_g4",
            return_value=GateResult(name="G4", passed=True, message="OK"),
        ),
        patch(
            "devfactory.orchestrator.pipeline.evaluate_gate_g5",
            return_value=GateResult(name="G5", passed=True, message="OK"),
        ),
        patch(
            "devfactory.orchestrator.pipeline.evaluate_gate_g6",
            return_value=GateResult(name="G6", passed=True, message="OK"),
        ),
    ):
        for mock_ag in (m_dev, m_tst, m_rev, m_doc):
            mock_ag.return_value.run.return_value = AgentOutcome(
                success=True, artifacts={"deterministic": False}, tokens=20, duration=0.1
            )
        p2 = FactoryPipeline(
            config=PipelineConfig(
                idea="WRONG_STALE_IDEA",
                run_id=run_id,
                resume=True,
                model_name="openai/gpt-oss-20b",
            ),
            store=ArtifactStore(run_id=run_id, base_dir=base_dir),
            event_logger=EventLogger(run_id=run_id, base_dir=base_dir),
        )
        st2 = p2.run()

    assert st2.status == "completed"
    assert st2.idea == idea
    assert resumed_design_ideas == [idea]
    # Verify downstream resumed stages also received the original run's idea
    assert m_dev.return_value.run.call_args.args[0].project_idea == idea
    assert m_tst.return_value.run.call_args.args[0].project_idea == idea
    assert m_rev.return_value.run.call_args.args[0].project_idea == idea
    assert m_doc.return_value.run.call_args.args[0].project_idea == idea


def test_standalone_agents_resolve_project_idea_into_prompts(tmp_path):
    """Standalone Developer, Tester, Debugger, Reviewer, and Documenter inject state.json idea into prompts."""
    base_dir = tmp_path / "runs"
    run_id = "run_chatbot"
    idea = "Build an AI-powered support chatbot API with FastAPI and SQLite"
    store = ArtifactStore(run_id=run_id, base_dir=base_dir)
    (store.run_dir / "state.json").write_text(
        json.dumps({"run_id": run_id, "idea": idea}), encoding="utf-8"
    )
    store.save_json(
        "requirements.json",
        {
            "project_name": "SupportBot",
            "summary": "AI chatbot service",
            "requirements": [
                {
                    "id": "R-001",
                    "title": "Chat Reply",
                    "description": "Reply to user",
                    "priority": "P0",
                    "acceptance_criteria": ["Given msg When sent Then reply returned."],
                }
            ],
        },
    )
    store.save_json(
        "manifest.json",
        {
            "modules": ["chatbot"],
            "files": ["src/chatbot.py", "tests/test_chatbot.py"],
            "endpoints": ["POST /chat - Send message"],
            "data_models": ["Message(text: str)"],
            "requirement_map": {"R-001": ["src/chatbot.py", "tests/test_chatbot.py"]},
        },
    )
    store.save_json(
        "test_report.json",
        {
            "total": 1,
            "passed": 0,
            "failed": 1,
            "failures": [
                {
                    "test": "tests/test_chatbot.py::test_r001",
                    "error": "AssertionError",
                    "traceback": "assert False",
                }
            ],
            "coverage": 50.0,
            "summary": "1 failed",
        },
    )
    (store.project_dir / "src").mkdir(parents=True, exist_ok=True)
    (store.project_dir / "tests").mkdir(parents=True, exist_ok=True)
    (store.project_dir / "src" / "chatbot.py").write_text(
        "def reply(q: str) -> str:\n    return 'ok'\n", encoding="utf-8"
    )
    (store.project_dir / "tests" / "test_chatbot.py").write_text(
        "def test_r001():\n    assert True\n", encoding="utf-8"
    )

    project_root = Path(__file__).resolve().parent.parent

    # Verify helper resolves cleanly from state.json even when ctx.project_idea is empty
    bare_ctx = AgentContext(run_id=run_id, task="Do work", store=store)
    assert resolve_project_idea(bare_ctx) == idea

    def _capture_prompt_mock():
        prompts: list[str] = []
        llm = MagicMock()
        llm.format_tool_schema.return_value = []

        def _chat(messages, **_kwargs):
            prompts.append("\n".join(str(m.get("content", "")) for m in messages))
            return LLMResponse(
                content='{"verdict":"pass","summary":"ok","findings":[]}',
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
            )

        llm.chat.side_effect = _chat
        return llm, prompts

    # 1. Developer
    llm_dev, dev_prompts = _capture_prompt_mock()
    DeveloperAgent().run(
        AgentContext(
            run_id=run_id,
            task="Implement",
            store=store,
            config=_make_cfg(store.project_dir, project_root),
            llm_client=llm_dev,
        )
    )
    assert any(idea in p for p in dev_prompts)

    # 2. Tester
    llm_tst, tst_prompts = _capture_prompt_mock()
    create_tester_agent().run(
        AgentContext(
            run_id=run_id,
            task="Test",
            store=store,
            config=_make_cfg(store.project_dir, project_root),
            llm_client=llm_tst,
            state={"generate_tests": True},
        )
    )
    assert any(idea in p for p in tst_prompts)

    # 3. Debugger (re-write failing report since Tester step above overwrote it with passing pytest result)
    store.save_json(
        "test_report.json",
        {
            "total": 1,
            "passed": 0,
            "failed": 1,
            "failures": [
                {
                    "test": "tests/test_chatbot.py::test_r001",
                    "error": "AssertionError",
                    "traceback": "assert False",
                }
            ],
            "coverage": 50.0,
            "summary": "1 failed",
        },
    )
    llm_dbg, dbg_prompts = _capture_prompt_mock()
    create_debugger_agent().run(
        AgentContext(
            run_id=run_id,
            task="Debug",
            store=store,
            config=_make_cfg(store.project_dir, project_root),
            llm_client=llm_dbg,
        )
    )
    assert any(idea in p for p in dbg_prompts)

    # 4. Reviewer
    llm_rev, rev_prompts = _capture_prompt_mock()
    create_reviewer_agent().run(
        AgentContext(
            run_id=run_id,
            task="Review",
            store=store,
            config=_make_cfg(store.project_dir, project_root),
            llm_client=llm_rev,
        )
    )
    assert any(idea in p for p in rev_prompts)

    # 5. Documenter
    llm_doc, doc_prompts = _capture_prompt_mock()
    create_documenter_agent().run(
        AgentContext(
            run_id=run_id,
            task="Docs",
            store=store,
            config=_make_cfg(store.project_dir, project_root),
            llm_client=llm_doc,
        )
    )
    assert any(idea in p for p in doc_prompts)


def test_gates_g2_and_developer_fail_when_required_artifacts_missing_or_unmapped(tmp_path):
    """Gate G2 enforces requirement_map coverage and DeveloperAgent fails when a manifest src file is missing."""
    store = ArtifactStore(run_id="gate_checks", base_dir=tmp_path / "runs")
    store.save_json(
        "requirements.json",
        {
            "project_name": "AttendanceTracker",
            "summary": "Track student attendance",
            "requirements": [
                {
                    "id": "R-001",
                    "title": "Check-in",
                    "description": "Record check-in",
                    "priority": "P0",
                    "acceptance_criteria": ["Given student When checked in Then saved."],
                },
                {
                    "id": "R-002",
                    "title": "Report",
                    "description": "Monthly summary",
                    "priority": "P1",
                    "acceptance_criteria": ["Given month When requested Then report returned."],
                },
            ],
        },
    )
    # Missing R-002 in requirement_map -> G2 fails when expected_requirements passed
    store.save_json(
        "manifest.json",
        {
            "modules": ["attendance", "main"],
            "files": ["src/attendance.py", "src/main.py"],
            "requirement_map": {"R-001": ["src/attendance.py"]},
        },
    )
    g2_bad = evaluate_gate_g2(store.artifacts_dir, expected_requirements=["R-001", "R-002"])
    assert g2_bad.passed is False
    assert "R-002" in g2_bad.message

    # Complete requirement_map -> G2 passes
    store.save_json(
        "manifest.json",
        {
            "modules": ["attendance", "main"],
            "files": ["src/attendance.py", "src/main.py"],
            "requirement_map": {"R-001": ["src/attendance.py"], "R-002": ["src/main.py"]},
        },
    )
    assert (
        evaluate_gate_g2(store.artifacts_dir, expected_requirements=["R-001", "R-002"]).passed
        is True
    )

    # Missing manifest src/attendance.py when main.py is valid -> G3 still requires compile/lint cleanly,
    # and DeveloperAgent marks per_file_metrics['src/attendance.py']['verified'] == False
    (store.project_dir / "src").mkdir(parents=True, exist_ok=True)
    (store.project_dir / "src" / "main.py").write_text(
        '"""Entry."""\n\n\ndef main() -> int:\n    """Run."""\n    return 0\n', encoding="utf-8"
    )
    assert (
        evaluate_gate_g3(
            store.project_dir, manifest_path=store.artifacts_dir / "manifest.json"
        ).passed
        is True
    )

    mock_llm = MagicMock()
    mock_llm.format_tool_schema.return_value = []
    mock_llm.chat.return_value = LLMResponse(
        content="Done without writing file.", prompt_tokens=10, completion_tokens=5, total_tokens=15
    )
    dev_out = DeveloperAgent().run(
        AgentContext(
            run_id="gate_checks",
            task="Implement",
            store=store,
            config=_make_cfg(store.project_dir, Path(__file__).resolve().parent.parent),
            llm_client=mock_llm,
        )
    )
    assert dev_out.success is False
    assert dev_out.per_file_metrics["src/attendance.py"]["verified"] is False


def test_developer_handles_supporting_assets_and_nested_python_packages(tmp_path):
    """DeveloperAgent verifies non-Python frontend/config assets and nested src packages cleanly."""
    proj = tmp_path / "project"
    (proj / "src" / "static").mkdir(parents=True)
    (proj / "src" / "routers").mkdir(parents=True)
    (proj / "src" / "__init__.py").write_text("", encoding="utf-8")
    (proj / "src" / "routers" / "__init__.py").write_text("", encoding="utf-8")
    (proj / "src" / "routers" / "orders.py").write_text(
        '"""Orders."""\n\n\ndef list_orders() -> list:\n    """List."""\n    return []\n',
        encoding="utf-8",
    )
    (proj / "src" / "static" / "index.html").write_text(
        "<html><body>Storefront</body></html>", encoding="utf-8"
    )
    (proj / "src" / "static" / "settings.json").write_text('{"currency": "USD"}', encoding="utf-8")

    dev = DeveloperAgent()
    assert dev._verify_file("src/routers/orders.py", proj) == (True, None)
    assert dev._verify_file("src/static/index.html", proj) == (True, None)
    assert dev._verify_file("src/static/settings.json", proj) == (True, None)

    (proj / "src" / "static" / "bad.json").write_text("{bad json", encoding="utf-8")
    ok_bad, err_bad = dev._verify_file("src/static/bad.json", proj)
    assert ok_bad is False
    assert "Invalid JSON" in (err_bad or "")


def test_documenter_generates_complete_dynamic_readme_sections(tmp_path):
    """DocumenterAgent generates Overview, Features, Tech Stack, Setup, Config, Run, Tests, and Project Structure."""
    store = ArtifactStore(run_id="doc_sections", base_dir=tmp_path / "runs")
    (store.project_dir / "src").mkdir(parents=True, exist_ok=True)
    (store.project_dir / "tests").mkdir(parents=True, exist_ok=True)
    (store.project_dir / "requirements.txt").write_text(
        "fastapi>=0.110\nuvicorn\npytest\n", encoding="utf-8"
    )
    (store.project_dir / "src" / "store.py").write_text(
        'import os\nimport sqlite3\nDB_PATH = os.getenv("ECOMMERCE_DB_PATH", "store.db")\n',
        encoding="utf-8",
    )
    (store.project_dir / "tests" / "test_store.py").write_text(
        "def test_r001():\n    assert True\n", encoding="utf-8"
    )

    req_data = {
        "project_name": "MiniShopAPI",
        "summary": "E-commerce product catalog and order checkout API",
        "constraints": ["FastAPI", "SQLite"],
        "requirements": [
            {
                "id": "R-001",
                "title": "Product Catalog",
                "description": "Browse catalog items",
                "priority": "P0",
            }
        ],
    }
    man_data = {
        "modules": ["store"],
        "files": ["src/store.py", "tests/test_store.py"],
        "endpoints": ["GET /api/products - List products"],
        "data_models": ["Product(id: str, price: float)"],
        "requirement_map": {"R-001": ["src/store.py", "tests/test_store.py"]},
    }
    readme = generate_project_readme(req_data, man_data, "", project_dir=store.project_dir)
    for expected_heading in (
        "## Overview",
        "## Key Features",
        "## Technology Stack",
        "## Setup & Installation",
        "## Configuration",
        "## How to Run",
        "## Usage Examples",
        "## How to Run Tests",
        "## Project Structure",
        "## Requirements Traceability Table",
    ):
        assert expected_heading in readme
    assert "ECOMMERCE_DB_PATH" in readme
    assert "SQLite" in readme
    assert "src/store.py" in readme
    assert "tests/test_store.py" in readme
    assert "GET /api/products" in readme
    assert "/api/v1/books" not in readme


def test_pipeline_halts_when_required_stage_artifacts_missing_or_invalid(tmp_path):
    """Pipeline must not mark design completed or continue if DesignAgent produces invalid/incomplete manifest."""
    from devfactory.agents.design import create_design_agent

    base_dir = tmp_path / "runs"
    run_id = "run_halt_invalid_design"
    store = ArtifactStore(run_id=run_id, base_dir=base_dir)
    el = EventLogger(run_id=run_id, base_dir=base_dir)

    def _req_run(ctx):
        store.save_json(
            "requirements.json",
            {
                "project_name": "TodoApp",
                "summary": "To-do tracker",
                "requirements": [
                    {
                        "id": "R-001",
                        "title": "Create Todo",
                        "description": "Add",
                        "priority": "P0",
                        "acceptance_criteria": ["Given x When y Then z"],
                    },
                    {
                        "id": "R-002",
                        "title": "Complete Todo",
                        "description": "Mark done",
                        "priority": "P0",
                        "acceptance_criteria": ["Given x When y Then z"],
                    },
                ],
            },
        )
        return AgentOutcome(success=True, artifacts={}, tokens=40, duration=0.1)

    bad_manifest_json = json.dumps(
        {
            "modules": ["todos"],
            "files": ["src/todos.py"],
            "requirement_map": {"R-001": ["src/todos.py"]},
        }
    )
    mock_des_llm = MagicMock()
    mock_des_llm.format_tool_schema.return_value = []
    mock_des_llm.chat.return_value = LLMResponse(
        content=bad_manifest_json, prompt_tokens=20, completion_tokens=20, total_tokens=40
    )

    def _des_factory(model: str = DEFAULT_MODEL):
        return create_design_agent(model=model)

    with (
        patch("devfactory.orchestrator.pipeline.create_requirements_agent") as m_req,
        patch("devfactory.orchestrator.pipeline.create_design_agent", side_effect=_des_factory),
        patch("devfactory.orchestrator.pipeline.create_developer_agent") as m_dev,
    ):
        m_req.return_value.run.side_effect = _req_run
        pipe = FactoryPipeline(
            config=PipelineConfig(
                idea="Build a To-Do List app", run_id=run_id, max_stage_retries=1
            ),
            store=store,
            event_logger=el,
            llm_client=mock_des_llm,
            app_config=_make_cfg(store.run_dir, Path(__file__).resolve().parent.parent),
        )
        final_state = pipe.run()

    assert final_state.status == "failed"
    assert final_state.stages["requirements"].status == "completed"
    assert final_state.stages["design"].status == "failed"
    assert "R-002" in (final_state.stages["design"].error or "")
    assert final_state.stages["development"].status == "pending"
    assert m_dev.return_value.run.call_count == 0
