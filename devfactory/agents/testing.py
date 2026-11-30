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
from devfactory.agents.base import AgentContext, AgentSpec, BaseAgent, DevFactoryCodeMateAgent
from devfactory.agents.debugging import create_debugger_agent
from devfactory.artifacts.models import AgentOutcome, TestReport
from devfactory.artifacts.store import ArtifactStore
from devfactory.orchestrator.gates import GateResult, evaluate_gate_g4
from tools.execution_tool import run_tests


def create_tester_agent(model: str = DEFAULT_MODEL) -> "TesterAgent":
    """Factory creating a least-privileged Tester Agent."""
    spec = AgentSpec(
        name="tester",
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
        max_iterations=10,
        max_history_messages=12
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
        event_logger: Any | None = None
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
            agent.run(review_task, max_iterations=5)
            d["status"] = "resolved"
            d["tester_resolution"] = "Reviewed and updated test expectations in tests/."

            if event_logger:
                event_logger.log(
                    stage="testing",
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

        total_tokens = 0
        total_iterations = 0

        # Review any disputes filed by Debugger
        self.review_disputed_tests(
            project_dir=project_dir,
            store=context.store,
            agent_config=agent_config,
            scoped_registry=scoped_registry,
            llm_client=context.llm_client,
            event_logger=context.event_logger
        )

        # Check if test files already exist or need generation
        existing_test_files = list(tests_dir.glob("test_*.py"))
        generate_tests = context.state.get("generate_tests", len(existing_test_files) == 0)

        if generate_tests:
            # Load requirements and manifest
            req_file = context.store.artifacts_dir / "requirements.json"
            req_data = json.loads(req_file.read_text(encoding="utf-8")) if req_file.exists() else {}
            man_file = context.store.artifacts_dir / "manifest.json"
            man_data = json.loads(man_file.read_text(encoding="utf-8")) if man_file.exists() else {}

            test_gen_task = (
                f"Author comprehensive pytest test suites for the project inside 'tests/'.\n\n"
                f"Requirements Specification:\n{json.dumps(req_data, indent=2)[:3000]}\n\n"
                f"Design Manifest:\n{json.dumps(man_data, indent=2)[:2000]}\n\n"
                f"CRITICAL REQUIREMENTS:\n"
                f"1. You may write ONLY inside 'tests/' using 'create_file' (e.g. 'tests/test_api.py').\n"
                f"2. Every test function name or docstring MUST explicitly include the requirement ID (e.g., test_r001_add_book).\n"
                f"3. Verify both happy paths and edge cases.\n"
                f"4. Tests must import from src/ and execute cleanly under pytest.\n"
                f"5. Immediately call 'create_file' with the test implementation."
            )

            test_agent = DevFactoryCodeMateAgent(
                system_prompt=system_prompt,
                config=agent_config,
                registry=scoped_registry,
                llm_client=context.llm_client,
                auto_approve=True
            )

            res = test_agent.run(test_gen_task, max_iterations=self.spec.max_iterations)
            total_tokens += res.total_tokens
            total_iterations += res.iterations

        # Execute tests with coverage
        test_res = run_tests(
            path="tests",
            approved=True,
            config=agent_config,
            coverage=True,
            cov_path="src"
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

        elapsed = time.perf_counter() - start_time

        if context.event_logger:
            context.event_logger.log(
                stage=context.stage,
                agent=self.spec.name,
                event_type="test_run_complete",
                details=report.to_dict()
            )

        return AgentOutcome(
            success=(report.failed == 0 and report.total > 0),
            artifacts={"test_report": report.to_dict()},
            tokens=total_tokens,
            iterations=total_iterations,
            correction_attempts=0,
            duration=round(elapsed, 2)
        )


def run_test_debug_loop(
    ctx: Union[AgentContext, dict[str, Any]],
    max_cycles: int = 3,
    min_coverage: float = 70.0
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
    g4_result: GateResult = evaluate_gate_g4(final_report, min_coverage=min_coverage)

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
