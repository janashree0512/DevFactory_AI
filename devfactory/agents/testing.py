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
- Enforcing Gate G4 (tests pass and coverage >= 70%)
"""

import json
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
    safe_metric_int,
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
            "run_shell"
        ],
        writable_dirs=["tests/"],  # STRICTLY tests/ only! Cannot write to src/
        model=model,
        max_iterations=16,
        max_history_messages=22
    )
    return TesterAgent(spec)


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
                auto_approve=True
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
                    details={"test": test_name, "resolution": d["tester_resolution"]}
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
                state=ctx.get("state", {})
            )
        else:
            context = ctx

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
            require_user_approval=False
        )

        scoped_registry = self.build_scoped_registry(agent_config)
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

        # Check if test files already exist or need generation / Gate G4 repair
        existing_test_files = list(tests_dir.glob("test_*.py"))
        g4_feedback = str(context.state.get("g4_feedback", "")).strip()
        repair_tests = bool(context.state.get("repair_tests", False))
        generate_tests = context.state.get(
            "generate_tests",
            len(existing_test_files) == 0 or repair_tests or bool(g4_feedback),
        )

        if generate_tests or repair_tests or bool(g4_feedback):
            # Load requirements and manifest
            req_file = context.store.artifacts_dir / "requirements.json"
            req_data = json.loads(req_file.read_text(encoding="utf-8")) if req_file.exists() else {}
            man_file = context.store.artifacts_dir / "manifest.json"
            man_data = json.loads(man_file.read_text(encoding="utf-8")) if man_file.exists() else {}

            feedback_block = ""
            if g4_feedback:
                feedback_block = (
                    f"\nPREVIOUS GATE G4 FAILURE FEEDBACK (MUST FIX ALL ITEMS BELOW):\n"
                    f"{g4_feedback}\n"
                    f"Existing test files: {[p.name for p in existing_test_files]}\n"
                    f"Read the existing tests, fix vacuous or missing requirement tests using 'edit_file' or 'create_file', "
                    f"and ensure >= 80% coverage.\n"
                )

            test_gen_task = (
                f"Author comprehensive pytest test suites for the project inside 'tests/'.\n\n"
                f"Requirements Specification:\n{json.dumps(req_data, indent=2)[:16000]}\n\n"
                f"Design Manifest:\n{json.dumps(man_data, indent=2)[:8000]}\n"
                f"{feedback_block}\n"
                f"CRITICAL REQUIREMENTS:\n"
                f"1. You may write ONLY inside 'tests/' using 'create_file' or 'edit_file' (e.g. 'tests/test_api.py').\n"
                f"2. For API projects, test endpoints end-to-end with FastAPI TestClient(app) imported from src.main.\n"
                f"3. Name every test test_rXXX_<what> AND include [R-XXX] in its docstring.\n"
                f"4. Write >= 1 test per acceptance criterion translating Given/When/Then literally, "
                f"plus at least one negative test per requirement (401, 404, 422).\n"
                f"5. Assert concrete behaviors/status codes/values — NEVER write vacuous assertions "
                f"(isinstance-only, is-not-None-only, or missing assert).\n"
                f"6. Immediately call 'create_file' or 'edit_file' with the test implementation."
            )

            test_agent = DevFactoryCodeMateAgent(
                system_prompt=system_prompt,
                config=agent_config,
                registry=scoped_registry,
                llm_client=context.llm_client,
                auto_approve=True
            )

            res = test_agent.run(test_gen_task, max_iterations=self.spec.max_iterations)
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
            cov_path="src"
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
            failures=test_res.get("failures", []),
            coverage=test_res.get("coverage", 0.0),
            summary=test_res.get("summary", "")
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
                }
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
            duration=duration
        )


def run_test_debug_loop(
    ctx: Union[AgentContext, dict[str, Any]],
    max_cycles: int = 3,
    min_coverage: float = 80.0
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
            state=ctx.get("state", {})
        )
    else:
        context = ctx

    tester = create_tester_agent(model=context.config.model_name if context.config else DEFAULT_MODEL)
    debugger = create_debugger_agent(model=context.config.model_name if context.config else DEFAULT_MODEL)

    total_tokens = 0
    total_iterations = 0
    final_report = TestReport()
    completed_cycles = 0

    if context.event_logger:
        context.event_logger.log(
            stage="testing",
            agent="orchestrator",
            event_type="feedback_loop_start",
            details={"max_cycles": max_cycles, "min_coverage": min_coverage}
        )

    for cycle in range(1, max_cycles + 1):
        completed_cycles = cycle
        if context.event_logger:
            context.event_logger.log(
                stage="testing",
                agent="orchestrator",
                event_type="cycle_start",
                details={"cycle": cycle, "max_cycles": max_cycles}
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
                    details={"cycle": cycle, "passed": final_report.passed}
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
            state={"test_report": report_dict, **context.state}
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
    disputes = json.loads(disputes_file.read_text(encoding="utf-8")) if disputes_file.exists() else []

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
                "coverage": final_report.coverage
            }
        )

    return {
        "cycles_run": completed_cycles,
        "total_tokens": total_tokens,
        "total_iterations": total_iterations,
        "test_report": final_report.to_dict(),
        "gate_g4": g4_result.to_dict(),
        "disputes": disputes,
        "success": g4_result.passed
    }
