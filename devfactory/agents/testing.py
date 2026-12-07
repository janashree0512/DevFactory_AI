"""
devfactory/agents/testing.py
============================

Tester Agent and Tester-Debugger Feedback Loop for DevFactory AI.
Responsible for:
- Reading requirements.json, manifest.json, and src/
- Writing test suites strictly in tests/ with requirement traceability
- Running tests with coverage (pytest-cov) and generating test_report.json
- Reviewing disputed tests from Debugger
- Orchestrating the Tester -> Debugger feedback loop (max 3 cycles)
- Enforcing Gate G4 (tests pass and coverage >= 80%)
"""

import ast
import json
import py_compile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Union

from config import DEFAULT_MODEL, Config, load_config
from devfactory.agents.base import (
    AgentContext,
    AgentSpec,
    BaseAgent,
    DevFactoryCodeMateAgent,
    collect_tool_calls_from_history,
    compute_honest_duration,
    merge_tool_counts,
    resolve_project_idea,
    safe_metric_int,
    sync_llm_client_model,
)
from devfactory.agents.debugging import create_debugger_agent
from devfactory.artifacts.models import AgentOutcome, TestReport
from devfactory.artifacts.store import ArtifactStore
from devfactory.orchestrator.gates import GateResult, evaluate_gate_g4
from tools.execution_tool import run_tests


def create_tester_agent(model: str = DEFAULT_MODEL) -> "TesterAgent":
    """Factory creating a least-privileged Tester Agent."""
    spec = AgentSpec(
        name="TesterAgent",
        system_prompt_path="devfactory/prompts/tester.md",
        allowed_tools=[
            "create_file",
            "edit_file",
            "read_file",
            "list_files",
            "search_files",
            "run_tests",
            "run_shell",
        ],
        writable_dirs=["tests/"],  # STRICTLY tests/ only! Cannot write to src/
        model=model,
        max_iterations=8,
        max_history_messages=14,
    )
    return TesterAgent(spec)


_FOCUSED_TEST_SYSTEM_PROMPT = (
    "You are DevFactory TesterAgent. Write complete, runnable pytest code in 'tests/' ONLY.\n"
    "Rules:\n"
    "- Call 'create_file' immediately on turn 1 with valid JSON arguments.\n"
    "- Name every test test_rXXX_<what> and include [R-XXX] in its docstring.\n"
    "- Include >= 1 test per acceptance criterion plus negative/error-path tests.\n"
    "- Use concrete assertions (values, DB/exit state, status codes, pytest.raises) — never vacuous asserts.\n"
    "- For FastAPI apps use TestClient(app) from src.main; for CLI/SQLite/library apps test modules, persistence, and CLI directly."
)


def _is_valid_test_file(path: Path) -> bool:
    """Return True if *path* exists, compiles cleanly, and defines at least one test_* function."""
    if not path.is_file():
        return False
    try:
        py_compile.compile(str(path), doraise=True)
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"), filename=str(path))
    except (py_compile.PyCompileError, SyntaxError, OSError):
        return False
    return any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")
        for node in ast.walk(tree)
    )


def _compact_python_context(source_text: str, max_chars: int = 4200) -> str:
    """Strip module/function docstrings and divider comments while preserving all code and signatures."""
    lines = source_text.splitlines()
    drop_lines: set[int] = set()
    try:
        tree = ast.parse(source_text)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                body = getattr(node, "body", None)
                if (
                    body
                    and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)
                ):
                    start = body[0].lineno
                    end = getattr(body[0], "end_lineno", start) or start
                    drop_lines.update(range(start, end + 1))
    except SyntaxError:
        pass

    kept: list[str] = []
    for idx, line in enumerate(lines, start=1):
        if idx in drop_lines:
            continue
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        kept.append(line)
    compact = "\n".join(kept)
    return compact[:max_chars] if compact else source_text[:max_chars]


class TesterAgent(BaseAgent):
    """
    Autonomous quality assurance agent that authors requirement-traced pytest suites,
    evaluates coverage, and reviews test dispute feedback.
    """

    __test__ = False

    def review_disputed_tests(
        self,
        project_dir: Path,
        store: ArtifactStore,
        agent_config: Config,
        scoped_registry: Any,
        llm_client: Any,
        event_logger: Any | None = None,
        stage: str = "testing",
        metrics_acc: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Review tests disputed by Debugger. If legitimate, patch test in tests/.
        """
        disputes_file = store.artifacts_dir / "disputes.json"
        if not disputes_file.exists():
            return []

        try:
            disputes: list[dict[str, Any]] = json.loads(disputes_file.read_text(encoding="utf-8"))
        except Exception:
            return []

        pending_disputes = [d for d in disputes if d.get("status") == "pending_tester_review"]
        if not pending_disputes:
            return disputes

        system_prompt = self.spec.load_system_prompt(project_root=agent_config.project_root)

        for d in pending_disputes:
            test_name = d.get("test", "")
            reasoning = d.get("reasoning", "")

            review_task = (
                f"The Debugger Agent has disputed the following test:\n"
                f"Test: {test_name}\n"
                f"Debugger Reasoning: {reasoning}\n\n"
                f"Instructions:\n"
                f"1. Review the dispute against the application requirements.\n"
                f"2. If the dispute is valid, use 'edit_file' to adjust the test expectation in 'tests/'.\n"
                f"3. You may only edit files inside 'tests/'. Do not touch 'src/'."
            )

            agent = DevFactoryCodeMateAgent(
                system_prompt=system_prompt,
                config=agent_config,
                registry=scoped_registry,
                llm_client=llm_client,
                auto_approve=True,
            )
            res = agent.run(review_task, max_iterations=5)
            if metrics_acc is not None:
                p_tok = safe_metric_int(getattr(res, "total_prompt_tokens", 0))
                c_tok = safe_metric_int(getattr(res, "total_completion_tokens", 0))
                t_tok = safe_metric_int(getattr(res, "total_tokens", 0))
                if t_tok == 0 and (p_tok + c_tok) > 0:
                    t_tok = p_tok + c_tok
                metrics_acc["prompt_tokens"] += p_tok
                metrics_acc["completion_tokens"] += c_tok
                metrics_acc["tokens"] += t_tok
                metrics_acc["iterations"] += safe_metric_int(getattr(res, "iterations", 0))
                tc, tools = collect_tool_calls_from_history(
                    getattr(res, "action_history", None),
                    event_logger=event_logger,
                    stage=stage,
                    agent_name=self.spec.name,
                )
                metrics_acc["tool_calls"] += tc
                merge_tool_counts(metrics_acc["tool_calls_by_tool"], tools)
            d["status"] = "resolved"
            d["tester_resolution"] = "Reviewed and updated test expectations in tests/."

            if event_logger:
                event_logger.log(
                    stage=stage,
                    agent=self.spec.name,
                    event_type="dispute_resolved",
                    details={"test": test_name, "resolution": d["tester_resolution"]},
                )

        store.save_json("disputes.json", disputes)
        return disputes

    def run(self, ctx: Union[AgentContext, dict[str, Any]]) -> AgentOutcome:
        """
        Execute testing agent: generate tests tracing requirements, run pytest with coverage,
        and generate test_report.json.
        """
        if isinstance(ctx, dict):
            store = ctx.get("store") or ArtifactStore(run_id=ctx.get("run_id", "default_run"))
            context = AgentContext(
                run_id=ctx.get("run_id", "default_run"),
                task=ctx.get("task", ""),
                store=store,
                stage=ctx.get("stage", "testing"),
                event_logger=ctx.get("event_logger"),
                config=ctx.get("config"),
                llm_client=ctx.get("llm_client"),
                state=ctx.get("state", {}),
                project_idea=ctx.get("project_idea")
                or (ctx.get("state", {}) or {}).get("project_idea", ""),
            )
        else:
            context = ctx

        project_idea = resolve_project_idea(context)
        if project_idea and not context.project_idea:
            context.project_idea = project_idea

        start_time = time.perf_counter()
        project_dir = context.store.project_dir
        tests_dir = project_dir / "tests"
        tests_dir.mkdir(parents=True, exist_ok=True)

        base_cfg = context.config or load_config(strict_api_key=False)
        agent_config = replace(
            base_cfg,
            workspace_dir=project_dir,
            model_name=self.spec.model,
            max_iterations=self.spec.max_iterations,
            max_history_messages=self.spec.max_history_messages,
            max_tool_output_chars=8000,
            require_user_approval=False,
        )

        scoped_registry = self.build_scoped_registry(agent_config)
        sync_llm_client_model(context.llm_client, self.spec.model)
        system_prompt = self.spec.load_system_prompt(project_root=agent_config.project_root)

        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_tokens = 0
        total_iterations = 0
        total_tool_calls = 0
        tool_calls_by_tool: dict[str, int] = {}

        dispute_metrics: dict[str, Any] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "tokens": 0,
            "iterations": 0,
            "tool_calls": 0,
            "tool_calls_by_tool": {},
        }
        # Review any disputes filed by Debugger
        self.review_disputed_tests(
            project_dir=project_dir,
            store=context.store,
            agent_config=agent_config,
            scoped_registry=scoped_registry,
            llm_client=context.llm_client,
            event_logger=context.event_logger,
            stage=context.stage,
            metrics_acc=dispute_metrics,
        )
        total_prompt_tokens += dispute_metrics["prompt_tokens"]
        total_completion_tokens += dispute_metrics["completion_tokens"]
        total_tokens += dispute_metrics["tokens"]
        total_iterations += dispute_metrics["iterations"]
        total_tool_calls += dispute_metrics["tool_calls"]
        merge_tool_counts(tool_calls_by_tool, dispute_metrics["tool_calls_by_tool"])

        # Load requirements and manifest early so missing manifest test files are always detected
        req_file = context.store.artifacts_dir / "requirements.json"
        req_data = json.loads(req_file.read_text(encoding="utf-8")) if req_file.exists() else {}
        man_file = context.store.artifacts_dir / "manifest.json"
        man_data = json.loads(man_file.read_text(encoding="utf-8")) if man_file.exists() else {}
        manifest_test_files = [
            str(f).replace("\\", "/")
            for f in man_data.get("files", [])
            if str(f).replace("\\", "/").startswith("tests/test_") and str(f).endswith(".py")
        ]
        missing_manifest_tests = [
            f for f in manifest_test_files if not _is_valid_test_file(project_dir / f)
        ]

        # Check if test files already exist or need generation / Gate G4 repair
        existing_test_files = list(tests_dir.glob("test_*.py"))
        g4_feedback = str(context.state.get("g4_feedback", "")).strip()
        repair_tests = bool(context.state.get("repair_tests", False))
        generate_tests = context.state.get(
            "generate_tests",
            len(existing_test_files) == 0
            or bool(missing_manifest_tests)
            or repair_tests
            or bool(g4_feedback),
        )

        if generate_tests or repair_tests or bool(g4_feedback):

            feedback_block = ""
            if g4_feedback:
                feedback_block = (
                    f"\nPREVIOUS GATE G4 FAILURE FEEDBACK (MUST FIX ALL ITEMS BELOW):\n"
                    f"{g4_feedback}\n"
                    f"Existing test files: {[p.name for p in existing_test_files]}\n"
                    f"Read the existing tests, fix vacuous or missing requirement tests using 'edit_file' or 'create_file', "
                    f"and ensure >= 80% coverage.\n"
                )

            # Compact requirements, manifest, and source API signatures so prompt fits under TPM caps
            req_lines = []
            for item in req_data.get("requirements", []) + req_data.get(
                "non_functional_requirements", []
            ):
                rid = item.get("id", "")
                rtitle = item.get("title", "")
                ac = "; ".join(str(c) for c in item.get("acceptance_criteria", []))
                req_lines.append(f"- {rid} ({rtitle}): {ac}")
            constraints = [
                str(c).strip() for c in (req_data.get("constraints", []) or []) if str(c).strip()
            ]
            if constraints:
                req_lines.append(f"- Constraints: {'; '.join(constraints[:5])}")
            req_summary = (
                "\n".join(req_lines) if req_lines else json.dumps(req_data, indent=2)[:5000]
            )

            man_summary = json.dumps(
                {
                    "files": man_data.get("files", []),
                    "endpoints": man_data.get("endpoints", []),
                    "data_models": man_data.get("data_models", []),
                },
                indent=2,
            )[:4000]

            src_dir = project_dir / "src"
            src_sig_lines = []
            src_bodies: dict[str, str] = {}
            if src_dir.exists():
                py_sources = sorted(
                    p for p in src_dir.rglob("*.py") if "__pycache__" not in p.parts
                )
                for pyf in py_sources:
                    rel_src = str(pyf.relative_to(src_dir)).replace("\\", "/")
                    raw_src = pyf.read_text(encoding="utf-8", errors="replace")
                    src_bodies[rel_src] = raw_src
                    lines = [
                        ln.strip()
                        for ln in raw_src.splitlines()
                        if ln.startswith(("class ", "def ", "@app.", "@router."))
                    ][:20]
                    src_sig_lines.append(
                        f"src/{rel_src}: {', '.join(lines) if lines else '(module)'}"
                    )
            src_summary = "\n".join(src_sig_lines)

            if missing_manifest_tests and (
                not g4_feedback or "Missing manifest test file" in g4_feedback
            ):
                targets_to_generate: list[str | None] = list(missing_manifest_tests)
            else:
                targets_to_generate = (
                    manifest_test_files
                    if (len(manifest_test_files) > 1 and not g4_feedback and not repair_tests)
                    else [
                        manifest_test_files[0]
                        if len(manifest_test_files) == 1 and not g4_feedback
                        else None
                    ]
                )

            def _slice_source_for_test(test_rel: str | None) -> str:
                if not src_bodies:
                    return ""
                if test_rel:
                    mod_stem = Path(test_rel).stem.removeprefix("test_") + ".py"
                    if mod_stem in src_bodies:
                        compact_body = _compact_python_context(src_bodies[mod_stem], max_chars=4200)
                        return f"Source File src/{mod_stem}:\n```python\n{compact_body}\n```\n"
                parts = []
                budget = 4200
                for fname, body in src_bodies.items():
                    if budget <= 300:
                        break
                    compact_body = _compact_python_context(body, max_chars=min(2200, budget))
                    parts.append(f"Source File src/{fname}:\n```python\n{compact_body}\n```")
                    budget -= len(compact_body)
                return "\n".join(parts)

            focused_registry = self.build_scoped_registry(
                agent_config, allowed_tools_override=["create_file", "edit_file"]
            )

            for target_test in targets_to_generate:
                is_focused = bool(target_test)
                target_directive = (
                    f"TARGET TEST FILE: '{target_test}'. Immediately call 'create_file' with filename='{target_test}' and complete pytest code (overwrite=True if it exists)."
                    if is_focused
                    else "Immediately call 'create_file' or 'edit_file' inside 'tests/' with the complete pytest implementation. Do NOT spend turns re-reading unchanged files."
                )
                sliced_code = _slice_source_for_test(target_test)
                idea_header = f"Project Idea: {project_idea}\n\n" if project_idea else ""
                context_block = (
                    ""
                    if is_focused
                    else f"Design Summary:\n{man_summary}\n\nSource API Signatures:\n{src_summary[:1800]}\n\n"
                )
                effective_feedback = "" if (is_focused and not repair_tests) else feedback_block
                test_gen_task = (
                    f"{idea_header}"
                    f"Author comprehensive pytest tests for '{target_test or 'tests/'}'.\n\n"
                    f"Requirements & Acceptance Criteria:\n{req_summary[:3500]}\n\n"
                    f"{context_block}"
                    f"{sliced_code}\n"
                    f"{effective_feedback}\n"
                    f"CRITICAL REQUIREMENTS:\n"
                    f"1. {target_directive}\n"
                    f"2. Write ONLY inside 'tests/'. Name every test test_rXXX_<what> with [R-XXX] in its docstring.\n"
                    f"3. Write >= 1 test per acceptance criterion plus negative/error tests; assert concrete values/errors (never vacuous asserts)."
                )

                test_agent = DevFactoryCodeMateAgent(
                    system_prompt=_FOCUSED_TEST_SYSTEM_PROMPT if is_focused else system_prompt,
                    config=agent_config,
                    registry=focused_registry if is_focused else scoped_registry,
                    llm_client=context.llm_client,
                    auto_approve=True,
                )

                per_budget = 4 if is_focused else min(self.spec.max_iterations, 8)
                res = test_agent.run(
                    test_gen_task,
                    max_iterations=per_budget,
                    stop_on_file_write=is_focused,
                    register_plan_tools=not is_focused,
                )
                p_tok = safe_metric_int(getattr(res, "total_prompt_tokens", 0))
                c_tok = safe_metric_int(getattr(res, "total_completion_tokens", 0))
                t_tok = safe_metric_int(getattr(res, "total_tokens", 0))
                if t_tok == 0 and (p_tok + c_tok) > 0:
                    t_tok = p_tok + c_tok
                total_prompt_tokens += p_tok
                total_completion_tokens += c_tok
                total_tokens += t_tok
                total_iterations += safe_metric_int(getattr(res, "iterations", 0))
                tc, tools = collect_tool_calls_from_history(
                    getattr(res, "action_history", None),
                    event_logger=context.event_logger,
                    stage=context.stage,
                    agent_name=self.spec.name,
                )
                total_tool_calls += tc
                merge_tool_counts(tool_calls_by_tool, tools)

        # Execute tests with coverage
        test_res = run_tests(
            path="tests",
            approved=True,
            timeout=60,
            config=agent_config,
            coverage=True,
            cov_path="src",
        )
        total_tool_calls += 1
        tool_calls_by_tool["run_tests"] = tool_calls_by_tool.get("run_tests", 0) + 1
        if context.event_logger:
            context.event_logger.log(
                stage=context.stage,
                agent=self.spec.name,
                event_type="tool_call",
                details={"tool": "run_tests", "success": bool(test_res.get("success", False))},
            )

        # Build TestReport dataclass
        report = TestReport(
            total=test_res.get("total", 0),
            passed=test_res.get("passed", 0),
            failed=test_res.get("failed", 0),
            skipped=test_res.get("skipped", 0),
            failures=test_res.get("failures", []),
            coverage=test_res.get("coverage", 0.0),
            summary=test_res.get("summary", ""),
        )

        # Save test_report.json artifact
        context.store.save_json("test_report.json", report.to_dict())

        duration = compute_honest_duration(start_time, total_tokens)

        if context.event_logger:
            context.event_logger.log(
                stage=context.stage,
                agent=self.spec.name,
                event_type="test_run_complete",
                details={
                    **report.to_dict(),
                    "prompt_tokens": total_prompt_tokens,
                    "completion_tokens": total_completion_tokens,
                    "tokens": total_tokens,
                    "iterations": total_iterations,
                    "tool_calls": total_tool_calls,
                    "tool_calls_by_tool": dict(tool_calls_by_tool),
                    "duration": duration,
                },
            )

        return AgentOutcome(
            success=(report.failed == 0 and report.total > 0),
            artifacts={"test_report": report.to_dict()},
            tokens=total_tokens,
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            iterations=total_iterations,
            correction_attempts=0,
            tool_calls=total_tool_calls,
            tool_calls_by_tool=dict(tool_calls_by_tool),
            duration=duration,
        )


def run_test_debug_loop(
    ctx: Union[AgentContext, dict[str, Any]], max_cycles: int = 3, min_coverage: float = 80.0
) -> dict[str, Any]:
    """
    Feedback loop: Tester -> Debugger, running up to max_cycles (default 3).
    Stops early when all tests pass. Evaluates Gate G4 at termination.
    """
    if isinstance(ctx, dict):
        store = ctx.get("store") or ArtifactStore(run_id=ctx.get("run_id", "default_run"))
        context = AgentContext(
            run_id=ctx.get("run_id", "default_run"),
            task=ctx.get("task", ""),
            store=store,
            stage=ctx.get("stage", "testing"),
            event_logger=ctx.get("event_logger"),
            config=ctx.get("config"),
            llm_client=ctx.get("llm_client"),
            state=ctx.get("state", {}),
        )
    else:
        context = ctx

    tester = create_tester_agent(
        model=context.config.model_name if context.config else DEFAULT_MODEL
    )
    debugger = create_debugger_agent(
        model=context.config.model_name if context.config else DEFAULT_MODEL
    )

    total_tokens = 0
    total_iterations = 0
    final_report = TestReport()
    completed_cycles = 0

    if context.event_logger:
        context.event_logger.log(
            stage="testing",
            agent="orchestrator",
            event_type="feedback_loop_start",
            details={"max_cycles": max_cycles, "min_coverage": min_coverage},
        )

    for cycle in range(1, max_cycles + 1):
        completed_cycles = cycle
        if context.event_logger:
            context.event_logger.log(
                stage="testing",
                agent="orchestrator",
                event_type="cycle_start",
                details={"cycle": cycle, "max_cycles": max_cycles},
            )

        # 1. Tester Agent runs
        tester_outcome = tester.run(context)
        total_tokens += tester_outcome.tokens
        total_iterations += tester_outcome.iterations

        report_dict = tester_outcome.artifacts.get("test_report") or {}
        final_report = TestReport.from_dict(report_dict)

        # 2. Check for early termination: all tests passed
        if final_report.failed == 0 and final_report.total > 0:
            if context.event_logger:
                context.event_logger.log(
                    stage="testing",
                    agent="orchestrator",
                    event_type="cycle_early_stop",
                    details={"cycle": cycle, "passed": final_report.passed},
                )
            break

        # If on final cycle, don't debug further
        if cycle >= max_cycles:
            break

        # 3. Debugger Agent runs to patch defects in src/
        debug_ctx = AgentContext(
            run_id=context.run_id,
            task=f"Debug failures in cycle {cycle}",
            store=context.store,
            stage="debugging",
            event_logger=context.event_logger,
            config=context.config,
            llm_client=context.llm_client,
            state={"test_report": report_dict, **context.state},
        )
        debug_outcome = debugger.run(debug_ctx)
        total_tokens += debug_outcome.tokens
        total_iterations += debug_outcome.iterations

    # Gate G4 Evaluation
    g4_result: GateResult = evaluate_gate_g4(
        final_report,
        min_coverage=min_coverage,
        project_dir=context.store.project_dir,
        artifacts_dir=context.store.artifacts_dir,
    )

    # Load any recorded disputes
    disputes_file = context.store.artifacts_dir / "disputes.json"
    disputes = (
        json.loads(disputes_file.read_text(encoding="utf-8")) if disputes_file.exists() else []
    )

    if context.event_logger:
        context.event_logger.log(
            stage="testing",
            agent="orchestrator",
            event_type="feedback_loop_finish",
            details={
                "cycles_run": completed_cycles,
                "gate_g4_passed": g4_result.passed,
                "passed_tests": final_report.passed,
                "failed_tests": final_report.failed,
                "coverage": final_report.coverage,
            },
        )

    return {
        "cycles_run": completed_cycles,
        "total_tokens": total_tokens,
        "total_iterations": total_iterations,
        "test_report": final_report.to_dict(),
        "gate_g4": g4_result.to_dict(),
        "disputes": disputes,
        "success": g4_result.passed,
    }
