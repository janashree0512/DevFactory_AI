"""
devfactory/agents/debugging.py
==============================

Debugger Agent for DevFactory AI.
Responsible for:
- Reading test_report.json and failure tracebacks
- Diagnosing errors with structured diagnostics (reusing agent/diagnostics.py)
- Applying minimal, safe bug fixes strictly within src/ using edit_file
- Filing structured disputes if a test is considered incorrect
- Strictly prohibited from modifying files in tests/
"""

import json
import time
from dataclasses import replace
from typing import Any, Union

from agent.agent import AgentResult
from agent.diagnostics import DiagnosticReport, parse_execution_error
from config import DEFAULT_MODEL, load_config
from devfactory.agents.base import (
    AgentContext,
    AgentSpec,
    BaseAgent,
    DevFactoryCodeMateAgent,
    collect_tool_calls_from_history,
    compute_honest_duration,
    merge_tool_counts,
    resolve_project_idea,
    resolve_provider_label,
    safe_metric_int,
    sync_llm_client_model,
)
from devfactory.artifacts.models import AgentOutcome, TestReport
from devfactory.artifacts.store import ArtifactStore


def create_debugger_agent(model: str = DEFAULT_MODEL) -> "DebuggerAgent":
    """Factory creating a least-privileged Debugger Agent."""
    spec = AgentSpec(
        name="DebuggerAgent",
        system_prompt_path="devfactory/prompts/debugger.md",
        allowed_tools=[
            "create_file",
            "edit_file",
            "read_file",
            "list_files",
            "search_files",
            "execute_python",
            "run_shell",
        ],
        writable_dirs=["src/"],  # STRICTLY src/ only! Cannot write to tests/
        model=model,
        max_iterations=10,
        max_history_messages=12,
    )
    return DebuggerAgent(spec)


class DebuggerAgent(BaseAgent):
    """
    Autonomous debugging agent that repairs defects in application source code (src/)
    in response to test failures, or files disputes if tests are incorrect.
    """

    def diagnose_failure(self, failure: dict[str, Any]) -> DiagnosticReport:
        """
        Use CodeMate error diagnostics to parse test failure traceback.
        """
        traceback_str = failure.get("traceback", "")
        error_str = failure.get("error", "")
        diag = parse_execution_error(
            stdout="", stderr=traceback_str or error_str, exit_code=1, timed_out=False
        )
        return diag

    def file_dispute(self, test_name: str, reasoning: str, store: ArtifactStore) -> dict[str, Any]:
        """
        Record a formal dispute against a test without modifying test files.
        """
        dispute_entry = {
            "test": test_name,
            "reasoning": reasoning,
            "status": "pending_tester_review",
            "timestamp": time.time(),
        }
        disputes_file = store.artifacts_dir / "disputes.json"
        existing_disputes: list[dict[str, Any]] = []
        if disputes_file.exists():
            try:
                existing_disputes = json.loads(disputes_file.read_text(encoding="utf-8"))
            except Exception:
                existing_disputes = []

        existing_disputes.append(dispute_entry)
        store.save_json("disputes.json", existing_disputes)
        return dispute_entry

    def run(self, ctx: Union[AgentContext, dict[str, Any]]) -> AgentOutcome:
        """
        Execute debugging flow on reported test failures.
        """
        if isinstance(ctx, dict):
            store = ctx.get("store") or ArtifactStore(run_id=ctx.get("run_id", "default_run"))
            context = AgentContext(
                run_id=ctx.get("run_id", "default_run"),
                task=ctx.get("task", ""),
                store=store,
                stage=ctx.get("stage", "debugging"),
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

        # Check for test report
        test_report_dict = context.state.get("test_report")
        if not test_report_dict:
            report_path = context.store.artifacts_dir / "test_report.json"
            if report_path.exists():
                try:
                    test_report_dict = json.loads(report_path.read_text(encoding="utf-8"))
                except Exception:
                    test_report_dict = None

        if not test_report_dict:
            return AgentOutcome(
                success=True,
                artifacts={"message": "No test_report.json found; nothing to debug."},
                tokens=0,
                iterations=0,
                correction_attempts=0,
                duration=0.0,
            )

        test_report = TestReport.from_dict(test_report_dict)
        if test_report.total > 0 and test_report.failed == 0 and not test_report.failures:
            return AgentOutcome(
                success=True,
                artifacts={"message": "All tests passed; no debugging required."},
                tokens=0,
                iterations=0,
                correction_attempts=0,
                duration=0.0,
            )

        failures_to_process = list(test_report.failures)
        if not failures_to_process:
            failures_to_process = [
                {
                    "test": "<pytest_collection_or_zero_tests>",
                    "error": test_report.summary or "Pytest exited with 0 executed tests.",
                    "traceback": test_report.summary
                    or "No tests executed (total=0); check syntax/imports in src/.",
                }
            ]

        start_time = time.perf_counter()
        project_dir = context.store.project_dir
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
        disputes_raised: list[dict[str, Any]] = []
        patched_files: list[str] = []

        if context.event_logger:
            context.event_logger.log(
                stage=context.stage,
                agent=self.spec.name,
                event_type="debugger_start",
                details={
                    "provider": resolve_provider_label(context.llm_client),
                    "model": self.spec.model,
                    "failures_count": len(test_report.failures),
                },
            )

        # Check if caller specified test disputes explicitly in state (e.g., test simulation)
        force_disputes = context.state.get("disputed_tests", [])
        actionable_failures: list[tuple[dict[str, Any], DiagnosticReport]] = []

        for failure in failures_to_process:
            test_name = failure.get("test", "unknown_test")
            diag: DiagnosticReport = self.diagnose_failure(failure)

            # Check if this test is marked as disputed
            if test_name in force_disputes or "dispute" in str(failure.get("error", "")).lower():
                reason = failure.get("dispute_reason") or (
                    f"Test '{test_name}' asserts behavior contrary to specifications."
                )
                disp = self.file_dispute(test_name, reason, context.store)
                disputes_raised.append(disp)
                if context.event_logger:
                    context.event_logger.log(
                        stage=context.stage,
                        agent=self.spec.name,
                        event_type="dispute_raised",
                        details={"test": test_name, "reasoning": reason},
                    )
                continue

            actionable_failures.append((failure, diag))

        if actionable_failures:
            # Batch all actionable failures into one consolidated debug pass to stay within TPM/TPD limits
            failure_sections: list[str] = []
            seen_tbs: set[str] = set()
            for idx, (failure, diag) in enumerate(actionable_failures[:8], start=1):
                test_name = failure.get("test", "unknown_test")
                tb_raw = str(
                    failure.get("traceback_summary")
                    or failure.get("traceback")
                    or diag.traceback_summary
                    or ""
                )
                tb_snip = tb_raw[:1200] if tb_raw not in seen_tbs else "(same traceback as above)"
                if tb_raw:
                    seen_tbs.add(tb_raw)
                failure_sections.append(
                    f"[{idx}] Failing Test: {test_name}\n"
                    f"    Category: {diag.category} | Exception: {diag.exception_name} ({diag.exception_message})\n"
                    f"    Likely Location: File '{diag.failed_file}', Line {diag.failed_line}\n"
                    f"    Suggestion: {diag.actionable_suggestion}\n"
                    f"    Traceback:\n{tb_snip}"
                )

            extra_omitted = len(actionable_failures) - 8
            if extra_omitted > 0:
                failure_sections.append(f"... plus {extra_omitted} additional failing test(s).")

            req_note = ""
            req_path = context.store.artifacts_dir / "requirements.json"
            if req_path.exists():
                try:
                    rdata = json.loads(req_path.read_text(encoding="utf-8"))
                    ritems = rdata.get("requirements", []) if isinstance(rdata, dict) else []
                    if ritems:
                        req_note = (
                            "Requirements Summary: "
                            + "; ".join(
                                f"{r.get('id', '')} ({r.get('title', '')})"
                                for r in ritems[:8]
                                if isinstance(r, dict)
                            )
                            + "\n"
                        )
                except Exception:
                    req_note = ""

            idea_header = f"Project Idea: {project_idea}\n" if project_idea else ""
            debug_task = (
                f"{idea_header}"
                f"{req_note}"
                f"Diagnose and fix the following {len(actionable_failures)} failing test(s) in the source code:\n\n"
                + "\n\n".join(failure_sections)
                + "\n\nRULES:\n"
                "1. You may ONLY edit source files inside 'src/' using 'edit_file' (or 'create_file' with overwrite=True).\n"
                "2. You are STRICTLY FORBIDDEN from editing any test file inside 'tests/'.\n"
                "3. Inspect the relevant 'src/' file(s), apply the minimal patch needed to resolve all defects, and verify with 'run_shell' ('pytest -q')."
            )

            debug_agent = DevFactoryCodeMateAgent(
                system_prompt=system_prompt,
                config=agent_config,
                registry=scoped_registry,
                llm_client=context.llm_client,
                auto_approve=True,
            )

            res: AgentResult = debug_agent.run(debug_task, max_iterations=self.spec.max_iterations)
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

            if isinstance(getattr(res, "action_history", None), list):
                for rec in res.action_history:
                    if getattr(rec, "tool_name", None) in {"edit_file", "create_file"}:
                        targs = getattr(rec, "arguments", {}) or {}
                        fname = targs.get("filename") or targs.get("path")
                        if fname and fname not in patched_files:
                            patched_files.append(fname)
            for action in debug_agent.state.action_logs:
                tool_name = action.get("action") or action.get("tool")
                tool_args = action.get("details") or action.get("arguments", {})
                if tool_name in {"edit_file", "create_file"}:
                    fname = tool_args.get("filename") or tool_args.get("path")
                    if fname and fname not in patched_files:
                        patched_files.append(fname)

        duration = compute_honest_duration(start_time, total_tokens)
        success = len(disputes_raised) > 0 or len(patched_files) > 0

        if context.event_logger:
            context.event_logger.log(
                stage=context.stage,
                agent=self.spec.name,
                event_type="debugger_finish",
                details={
                    "patched_files": patched_files,
                    "disputes_raised": len(disputes_raised),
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
            success=success,
            artifacts={"patched_files": patched_files, "disputes_raised": disputes_raised},
            tokens=total_tokens,
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            iterations=total_iterations,
            correction_attempts=0,
            tool_calls=total_tool_calls,
            tool_calls_by_tool=dict(tool_calls_by_tool),
            duration=duration,
        )
