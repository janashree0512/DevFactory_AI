"""
devfactory/orchestrator/pipeline.py
===================================

DevFactory AI Multi-Agent SDLC Orchestrator.
Manages a clean state machine across the 7 canonical SDLC stages:

  1. requirements  (RequirementsAgent  -> Gate G1) [human approval gate]
  2. design        (DesignAgent        -> Gate G2) [human approval gate]
  3. development   (DeveloperAgent     -> Gate G3)
  4. testing       (TesterAgent        -> Gate G4 initial evaluation)
  5. debugging     (DebuggerAgent loop -> Gate G4 re-eval, skipped if G4 passed)
  6. review        (ReviewerAgent      -> Gate G5; critical -> Dev once -> Test -> G5)
  7. documentation (DocumenterAgent   -> Gate G6)

Design rules (Step 13 / 13b):
- Agents are ALWAYS invoked when a stage executes. No "if gate already passes,
  skip agent" shortcut exists. Reuse only happens under --resume RUN_ID.
- state.json records agent_invoked and reused per stage.
- agent_invoked is set directly from the execution code path: True when an
  agent run() (LLM call path) executes in that stage, False for deterministic
  or skipped stages (never inferred from tokens > 0).
- STAGES is the single source of truth imported from orchestrator.state.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

from agent.llm_client import DailyQuotaExceededError, LLMAuthenticationError, LLMRateLimitError
from config import DEFAULT_MODEL, SAFE_MODELS, Config, get_stage_model_map, load_config
from devfactory.agents.base import AgentContext
from devfactory.agents.coding import create_developer_agent
from devfactory.agents.debugging import create_debugger_agent
from devfactory.agents.design import create_design_agent
from devfactory.agents.documenter import create_documenter_agent
from devfactory.agents.requirements import create_requirements_agent
from devfactory.agents.review import create_reviewer_agent
from devfactory.agents.testing import create_tester_agent
from devfactory.artifacts.models import AgentOutcome
from devfactory.artifacts.store import ArtifactStore
from devfactory.observability.events import EventLogger
from devfactory.orchestrator.gates import (
    GateResult,
    evaluate_gate_g1,
    evaluate_gate_g2,
    evaluate_gate_g3,
    evaluate_gate_g4,
    evaluate_gate_g5,
    evaluate_gate_g6,
)
from devfactory.orchestrator.state import (
    STAGES,
    PipelineState,
    collect_stage_artifact_paths,
)
from devfactory.orchestrator.traceability import build_traceability_matrix


@dataclass
class PipelineConfig:
    """Configuration options for the Factory Pipeline."""
    idea: str
    run_id: str
    resume: bool = False
    approve_stages: bool = False
    interactive: bool = False
    approval_callback: Callable[[str, Any], str] | None = None
    global_max_tokens: int = 500_000
    max_stage_iterations: int = 10
    max_stage_retries: int = 2
    max_debug_cycles: int = 3
    min_test_coverage: float = 80.0
    reuse_existing: bool = False
    model_name: str = DEFAULT_MODEL
    auto_fallback: bool = True
    use_stage_routing: bool = True
    stage_models: dict[str, str] = field(default_factory=dict)
    stage_callback: Callable[[str, str, dict[str, Any]], None] | None = None


class FactoryPipeline:
    """
    Autonomous software factory orchestrator.

    Drives specialised agents through the full SDLC pipeline. Each stage
    runner always invokes its agent -- there is no "skip-if-artifacts-exist"
    shortcut. Reuse (--resume) is tracked via agent_invoked=False /
    reused=True in state.json.
    """

    def __init__(
        self,
        config: PipelineConfig,
        store: ArtifactStore | None = None,
        event_logger: EventLogger | None = None,
        llm_client: Any | None = None,
        app_config: Config | None = None,
    ) -> None:
        self.config = config
        self.store = store or ArtifactStore(run_id=config.run_id)
        self.event_logger = event_logger or EventLogger(
            run_id=config.run_id,
            base_dir=self.store.base_dir,
        )
        base_app_cfg = app_config or load_config(strict_api_key=False)
        self.app_config = replace(base_app_cfg, model_name=config.model_name) if config.model_name else base_app_cfg
        self.llm_client = llm_client
        if self.llm_client is not None and config.model_name and isinstance(getattr(self.llm_client, "model_name", None), str):
            self.llm_client.model_name = config.model_name
        self._exhausted_models: set[str] = set()

        # Initialise or resume PipelineState
        if config.resume:
            existing = PipelineState.load(self.store)
            self.state = existing if existing else PipelineState(run_id=config.run_id, idea=config.idea)
            if existing and not self.config.idea and existing.idea:
                self.config.idea = existing.idea
            if existing and existing.model_routing and config.use_stage_routing and not config.stage_models:
                self.resolved_stage_models = dict(existing.model_routing)
            else:
                self.resolved_stage_models = get_stage_model_map(
                    default_model=config.model_name,
                    stage_overrides=config.stage_models,
                    use_stage_routing=config.use_stage_routing,
                )
        else:
            self.state = PipelineState(run_id=config.run_id, idea=config.idea)
            self.resolved_stage_models = get_stage_model_map(
                default_model=config.model_name,
                stage_overrides=config.stage_models,
                use_stage_routing=config.use_stage_routing,
            )
        self.state.model_routing = dict(self.resolved_stage_models)

    # ------------------------------------------------------------------
    # Budget helpers
    # ------------------------------------------------------------------

    def _check_budget(self, pending_tokens: int = 0) -> tuple[bool, str | None]:
        """Return (ok, reason). Reason is set when global token budget is reached or exceeded."""
        used = self.state.total_tokens + pending_tokens
        if used >= self.config.global_max_tokens:
            reason = (
                f"Global token budget exceeded: {used} tokens used "
                f"(limit: {self.config.global_max_tokens})."
            )
            return False, reason
        return True, None

    def _trigger_budget_stop(
        self,
        stage_name: str,
        reason: str,
        spent_tokens: int = 0,
        spent_iters: int = 0,
        spent_dur: float = 0.0,
        agent_invoked: bool = False,
        spent_prompt_tokens: int = 0,
        spent_completion_tokens: int = 0,
        spent_corrections: int = 0,
        spent_tool_calls: int = 0,
        spent_tool_calls_by_tool: dict[str, int] | None = None,
    ) -> None:
        """Persist stopped_budget status mid-stage or between stages."""
        if (
            spent_tokens
            or spent_prompt_tokens
            or spent_completion_tokens
            or spent_iters
            or spent_dur
            or spent_tool_calls
            or agent_invoked
        ):
            self.state.add_partial_stage_metrics(
                stage_name=stage_name,
                tokens=spent_tokens,
                prompt_tokens=spent_prompt_tokens,
                completion_tokens=spent_completion_tokens,
                iterations=spent_iters,
                correction_attempts=spent_corrections,
                tool_calls=spent_tool_calls,
                tool_calls_by_tool=spent_tool_calls_by_tool,
                duration=spent_dur,
                agent_invoked=agent_invoked,
            )
            stg = self.state.stages.get(stage_name)
            if stg:
                stg.status = "failed"
                stg.error = reason

        self.state.status = "stopped_budget"
        self.state.stop_reason = reason
        self.state.save(self.store)
        self._persist_metrics(generate_report=False)
        self.event_logger.log(
            stage=stage_name,
            agent="orchestrator",
            event_type="budget_stop",
            details={"reason": reason},
        )
        if self.config.stage_callback:
            try:
                self.config.stage_callback(stage_name, "stopped_budget", {"reason": reason})
            except Exception:
                pass

    def _persist_metrics(self, generate_report: bool = False) -> None:
        """Persist metrics.json (and optionally RUN_REPORT.md) from state.json."""
        try:
            from devfactory.observability.metrics import collect_run_metrics, save_run_metrics
            from devfactory.observability.report import generate_run_report

            metrics = collect_run_metrics(self.config.run_id, store=self.store)
            save_run_metrics(metrics, store=self.store)
            if generate_report:
                generate_run_report(self.config.run_id, store=self.store)
        except Exception:
            pass

    @staticmethod
    def _get_fallback_model(failed_model: str) -> str | None:
        """Return the next safe model distinct from failed_model, or None if unavailable."""
        for candidate in SAFE_MODELS:
            if candidate != failed_model:
                return candidate
        return None

    def _switch_active_model(self, new_model: str) -> None:
        """Switch active model across PipelineConfig, app_config, and llm_client."""
        self.config.model_name = new_model
        self.app_config = replace(self.app_config, model_name=new_model)
        if self.llm_client is not None:
            if isinstance(getattr(self.llm_client, "model_name", None), str):
                self.llm_client.model_name = new_model
            client_cfg = getattr(self.llm_client, "config", None)
            if client_cfg is not None:
                try:
                    self.llm_client.config = replace(client_cfg, model_name=new_model)
                except Exception:
                    pass

    def _record_partial_exception_metrics(self, stage_name: str, exc: Exception) -> None:
        """Attach partial stage telemetry carried by an exception if present."""
        partial = getattr(exc, "_partial_metrics", None)
        if isinstance(partial, dict):
            self.state.add_partial_stage_metrics(stage_name=stage_name, **partial)

    def _log_fallback_result(
        self,
        stage_name: str,
        from_model: str,
        to_model: str,
        success: bool,
        status: str,
        error: str | None = None,
    ) -> None:
        """Emit structured fallback_model_result telemetry."""
        details: dict[str, Any] = {
            "from_model": from_model,
            "to_model": to_model,
            "model": to_model,
            "success": success,
            "status": status,
        }
        if error:
            details["error"] = error
        self.event_logger.log(
            stage=stage_name,
            agent="orchestrator",
            event_type="fallback_model_result",
            details=details,
        )

    def _run_stage_with_recovery(
        self,
        stage_name: str,
        stage_fn: Callable[[], tuple[bool, str | None]],
    ) -> tuple[bool, str | None, DailyQuotaExceededError | None, str]:
        """Run a stage with transient retries and optional single fallback-model retry on TPD quota."""
        success, error_msg = False, None
        quota_exc: DailyQuotaExceededError | None = None
        model_used = self.config.model_name

        for attempt in range(1, self.config.max_stage_retries + 1):
            try:
                success, error_msg = stage_fn()
                model_used = self.config.model_name
                break
            except DailyQuotaExceededError as exc:
                self._record_partial_exception_metrics(stage_name, exc)
                failed_model = self.config.model_name
                self._exhausted_models.add(failed_model)
                cand_fallback = self._get_fallback_model(failed_model) if self.config.auto_fallback else None
                fallback_model = (
                    cand_fallback
                    if (cand_fallback is not None and cand_fallback not in self._exhausted_models)
                    else None
                )

                if fallback_model is not None:
                    self.event_logger.log(
                        stage=stage_name,
                        agent="orchestrator",
                        event_type="fallback_model_attempt",
                        details={"from_model": failed_model, "to_model": fallback_model, "reason": str(exc)},
                    )
                    if self.config.stage_callback:
                        try:
                            self.config.stage_callback(
                                stage_name,
                                "fallback_model_attempt",
                                {"from_model": failed_model, "to_model": fallback_model},
                            )
                        except Exception:
                            pass

                    self._switch_active_model(fallback_model)
                    model_used = fallback_model
                    try:
                        success, error_msg = stage_fn()
                        self._log_fallback_result(
                            stage_name,
                            failed_model,
                            fallback_model,
                            success=bool(success),
                            status="completed" if success else "failed",
                            error=None if success else error_msg,
                        )
                        break
                    except DailyQuotaExceededError as fb_exc:
                        self._record_partial_exception_metrics(stage_name, fb_exc)
                        self._exhausted_models.add(fallback_model)
                        quota_exc = fb_exc
                        error_msg = str(fb_exc)
                        self._log_fallback_result(
                            stage_name,
                            failed_model,
                            fallback_model,
                            success=False,
                            status="paused_quota",
                            error=error_msg,
                        )
                    except Exception as fb_other_exc:
                        self._record_partial_exception_metrics(stage_name, fb_other_exc)
                        error_msg = str(fb_other_exc)
                        self._log_fallback_result(
                            stage_name,
                            failed_model,
                            fallback_model,
                            success=False,
                            status="failed",
                            error=error_msg,
                        )
                        break
                else:
                    quota_exc = exc
                    error_msg = str(exc)

                self.event_logger.log(
                    stage=stage_name,
                    agent="orchestrator",
                    event_type="stage_paused_quota",
                    details={
                        "attempt": attempt,
                        "model": model_used,
                        "error": error_msg,
                        "limit": quota_exc.limit,
                        "used": quota_exc.used,
                        "requested": quota_exc.requested,
                        "retry_after": quota_exc.retry_after,
                    },
                )
                break
            except Exception as exc:
                error_msg = str(exc)
                self._record_partial_exception_metrics(stage_name, exc)
                self.event_logger.log(
                    stage=stage_name,
                    agent="orchestrator",
                    event_type="stage_exception_retry",
                    details={"attempt": attempt, "error": error_msg},
                )
                if isinstance(exc, (LLMAuthenticationError, LLMRateLimitError)):
                    break
                if attempt < self.config.max_stage_retries:
                    time.sleep(0.05)

        return success, error_msg, quota_exc, model_used

    @staticmethod
    def _outcome_metrics(outcome: AgentOutcome) -> dict[str, Any]:
        """Extract metric kwargs from an AgentOutcome for PipelineState."""
        return {
            "tokens": int(getattr(outcome, "tokens", 0)),
            "prompt_tokens": int(getattr(outcome, "prompt_tokens", 0)),
            "completion_tokens": int(getattr(outcome, "completion_tokens", 0)),
            "iterations": int(getattr(outcome, "iterations", 0)),
            "correction_attempts": int(getattr(outcome, "correction_attempts", 0)),
            "tool_calls": int(getattr(outcome, "tool_calls", 0)),
            "tool_calls_by_tool": dict(getattr(outcome, "tool_calls_by_tool", {}) or {}),
            "duration": float(getattr(outcome, "duration", 0.0)),
        }

    # ------------------------------------------------------------------
    # Human approval gate
    # ------------------------------------------------------------------

    def _handle_stage_approval(self, stage_name: str, artifact_summary: str) -> str:
        """
        Return 'accept' or 'reject'.

        When approve_stages is False always returns 'accept'.
        In non-interactive mode auto-approves and records it in events.jsonl.
        """
        if not self.config.approve_stages:
            return "accept"

        if self.config.approval_callback:
            decision = self.config.approval_callback(stage_name, artifact_summary)
        elif not self.config.interactive:
            decision = "accept"
            self.event_logger.log(
                stage=stage_name,
                agent="orchestrator",
                event_type="approval_auto_accepted",
                details={"stage": stage_name, "mode": "non_interactive"},
            )
        else:
            print("\n" + "=" * 80)
            print(f"HUMAN APPROVAL GATE: Stage '{stage_name.upper()}' Complete")
            print("=" * 80)
            print(artifact_summary[:1500])
            print("\nChoices: [a]ccept, [r]eject")
            user_in = input("Your choice (default 'a'): ").strip().lower()
            decision = "reject" if user_in.startswith("r") else "accept"

        self.event_logger.log(
            stage=stage_name,
            agent="orchestrator",
            event_type="approval_evaluated",
            details={"stage": stage_name, "decision": decision},
        )
        return decision

    # ------------------------------------------------------------------
    # Agent context factory
    # ------------------------------------------------------------------

    def _make_ctx(self, stage: str, task: str, state_extras: dict[str, Any] | None = None) -> AgentContext:
        state_payload: dict[str, Any] = {"reuse_existing": bool(self.config.reuse_existing)}
        if state_extras:
            state_payload.update(state_extras)
        return AgentContext(
            run_id=self.config.run_id,
            task=task,
            store=self.store,
            stage=stage,
            event_logger=self.event_logger,
            config=self.app_config,
            llm_client=self.llm_client,
            state=state_payload,
        )

    # ------------------------------------------------------------------
    # Main pipeline loop
    # ------------------------------------------------------------------

    def run(self) -> PipelineState:
        """Execute the factory pipeline across all canonical STAGES."""
        if self.config.resume and self.state.status in {
            "paused_quota",
            "failed",
            "stopped_approval",
            "stopped_budget",
        }:
            self.state.status = "in_progress"
            self.state.stop_reason = None

        self.event_logger.log(
            stage="pipeline",
            agent="orchestrator",
            event_type="pipeline_start",
            details={
                "run_id": self.config.run_id,
                "idea": self.config.idea,
                "resume": self.config.resume,
                "stages": list(STAGES),
                "model_routing": self.resolved_stage_models,
            },
        )
        self.state.save(self.store)

        stage_dispatch: dict[str, Callable[[], tuple[bool, str | None]]] = {
            "requirements": self._run_requirements_stage,
            "design": self._run_design_stage,
            "development": self._run_development_stage,
            "testing": self._run_testing_stage,
            "debugging": self._run_debugging_stage,
            "review": self._run_review_stage,
            "documentation": self._run_documentation_stage,
        }

        for stage_name in STAGES:
            self.state.current_stage = stage_name
            if self.config.stage_callback:
                try:
                    self.config.stage_callback(stage_name, "start", {"current_stage": stage_name})
                except Exception:
                    pass

            # 1. Resume check: only --resume can reuse completed stages
            if self.config.resume and self.state.is_stage_completed(stage_name):
                self.state.mark_stage_reused(stage_name)
                self.event_logger.log(
                    stage=stage_name,
                    agent="orchestrator",
                    event_type="stage_reused",
                    details={"reason": "already_completed_in_previous_run"},
                )
                if self.config.stage_callback:
                    try:
                        self.config.stage_callback(stage_name, "reused", {})
                    except Exception:
                        pass
                continue

            # 2. Budget check before entering stage
            budget_ok, budget_reason = self._check_budget()
            if not budget_ok:
                self._trigger_budget_stop(stage_name, budget_reason or "Budget exceeded")
                return self.state

            # 3. Route active model for this stage & execute with recovery
            stage_fn = stage_dispatch.get(stage_name)
            if not stage_fn:
                continue

            routed_model = self.resolved_stage_models.get(stage_name, self.config.model_name)
            if routed_model in self._exhausted_models and self.config.auto_fallback:
                alt_model = self._get_fallback_model(routed_model)
                if alt_model and alt_model not in self._exhausted_models:
                    routed_model = alt_model
            self._switch_active_model(routed_model)

            stage_t0 = time.perf_counter()
            success, error_msg, quota_exc, stage_model_used = self._run_stage_with_recovery(stage_name, stage_fn)
            stage_elapsed = max(0.0001, round(time.perf_counter() - stage_t0, 4))

            # Check if stage ended via daily TPD quota exhaustion (recoverable via --resume)
            if quota_exc is not None:
                stg_obj = self.state.stages.get(stage_name)
                extra_dur = (
                    max(0.0, round(stage_elapsed - stg_obj.duration, 4))
                    if (stg_obj is not None and stg_obj.duration > 0.0)
                    else stage_elapsed
                )
                drafts = collect_stage_artifact_paths(self.store.run_dir, stage_name)
                self.state.mark_stage_paused_quota(
                    stage_name,
                    error_msg or "Groq daily token quota exceeded.",
                    duration=extra_dur,
                    model=stage_model_used,
                    draft_artifacts=drafts,
                )
                self.state.save(self.store)
                self._persist_metrics(generate_report=True)
                self.event_logger.log(
                    stage=stage_name,
                    agent="orchestrator",
                    event_type="pipeline_paused_quota",
                    details={
                        "stage": stage_name,
                        "model": stage_model_used,
                        "duration": self.state.stages[stage_name].duration,
                        "draft_artifacts": drafts,
                        "error": error_msg,
                        "limit": quota_exc.limit,
                        "used": quota_exc.used,
                        "requested": quota_exc.requested,
                        "retry_after": quota_exc.retry_after,
                    },
                )
                if self.config.stage_callback:
                    try:
                        self.config.stage_callback(
                            stage_name,
                            "paused_quota",
                            {
                                "error": error_msg,
                                "model": stage_model_used,
                                "duration": self.state.stages[stage_name].duration,
                                "draft_artifacts": drafts,
                                "limit": quota_exc.limit,
                                "used": quota_exc.used,
                                "requested": quota_exc.requested,
                                "retry_after": quota_exc.retry_after,
                            },
                        )
                    except Exception:
                        pass
                return self.state

            # Check if stage ended via mid-stage budget stop
            if self.state.status == "stopped_budget":
                return self.state

            if not success:
                drafts = collect_stage_artifact_paths(self.store.run_dir, stage_name)
                stg_obj = self.state.stages.get(stage_name)
                extra_dur = (
                    max(0.0, round(stage_elapsed - stg_obj.duration, 4))
                    if (stg_obj is not None and stg_obj.duration > 0.0)
                    else stage_elapsed
                )
                if stg_obj is None or stg_obj.status != "failed":
                    self.state.mark_stage_failed(
                        stage_name,
                        error_msg or "Stage failed gate checks",
                        duration=extra_dur,
                        model=stage_model_used,
                        draft_artifacts=drafts,
                    )
                else:
                    stg_obj.model = stage_model_used
                    stg_obj.duration = max(stg_obj.duration, stage_elapsed)
                    stg_obj.draft_artifacts = list(drafts)
                    stg_obj.artifact_status = "draft" if drafts else "none"
                    stg_obj.gate_passed = False
                    self.state.recompute_totals()
                self.state.save(self.store)
                self._persist_metrics(generate_report=True)
                self.event_logger.log(
                    stage=stage_name,
                    agent="orchestrator",
                    event_type="pipeline_failed",
                    details={
                        "stage": stage_name,
                        "model": stage_model_used,
                        "duration": self.state.stages[stage_name].duration,
                        "draft_artifacts": drafts,
                        "error": error_msg,
                    },
                )
                if self.config.stage_callback:
                    try:
                        self.config.stage_callback(stage_name, "failed", {"error": error_msg})
                    except Exception:
                        pass
                return self.state

            # Stage completion bookkeeping & callback
            st_data = self.state.stages.get(stage_name)
            if st_data is not None:
                if st_data.status != "skipped":
                    st_data.model = stage_model_used
                    if st_data.duration <= 0.0:
                        st_data.duration = stage_elapsed
                if st_data.gate_passed is True:
                    st_data.artifact_status = "passed"
                    st_data.draft_artifacts = []
                self.state.recompute_totals()
            if self.config.stage_callback:
                action = "skipped" if (st_data and st_data.status == "skipped") else "completed"
                try:
                    self.config.stage_callback(
                        stage_name,
                        action,
                        {
                            "gate_name": st_data.gate_name if st_data else None,
                            "gate_passed": st_data.gate_passed if st_data else True,
                            "duration": st_data.duration if st_data else 0.0,
                            "tokens": st_data.tokens if st_data else 0,
                            "gate_message": st_data.gate_message if st_data else "",
                            "agent_invoked": st_data.agent_invoked if st_data else False,
                        },
                    )
                except Exception:
                    pass

            # 4. Human approval gate (requirements and design only)
            if stage_name in {"requirements", "design"} and self.config.approve_stages:
                summary_file = "requirements.md" if stage_name == "requirements" else "design.md"
                summary_path = self.store.artifacts_dir / summary_file
                art_summary = summary_path.read_text(encoding="utf-8") if summary_path.exists() else ""
                decision = self._handle_stage_approval(stage_name, art_summary)
                if decision in {"reject", "pause", "pending"}:
                    self.state.status = "stopped_approval"
                    self.state.stop_reason = (
                        f"Stage '{stage_name}' was rejected at human approval gate."
                        if decision == "reject"
                        else f"Stage '{stage_name}' stopped at human approval gate."
                    )
                    self.state.save(self.store)
                    return self.state

            self.state.save(self.store)

        # 5. Traceability matrix
        try:
            build_traceability_matrix(self.store)
        except Exception:
            pass

        # 6. Pipeline completed
        self.state.status = "completed"
        self.state.save(self.store)
        self.event_logger.log(
            stage="pipeline",
            agent="orchestrator",
            event_type="pipeline_completed",
            details={
                "total_prompt_tokens": self.state.total_prompt_tokens,
                "total_completion_tokens": self.state.total_completion_tokens,
                "total_tokens": self.state.total_tokens,
                "total_tool_calls": self.state.total_tool_calls,
                "total_duration": self.state.total_duration,
            },
        )

        # 7. Metrics and run report
        self._persist_metrics(generate_report=True)

        return self.state

    # ------------------------------------------------------------------
    # Stage runners (agents ALWAYS invoked; no artifact-reuse shortcut)
    # ------------------------------------------------------------------

    def _run_requirements_stage(self) -> tuple[bool, str | None]:
        """Stage 1 -- Requirements: always runs RequirementsAgent, then evaluates G1."""
        stage_name = "requirements"
        self.state.mark_stage_start(stage_name)

        agent = create_requirements_agent(model=self.config.model_name)
        ctx = self._make_ctx(stage_name, f"Produce requirements for product idea: {self.config.idea}")
        outcome: AgentOutcome = agent.run(ctx)

        g1: GateResult = evaluate_gate_g1(self.store.artifacts_dir)
        # agent.run(ctx) executed -> agent_invoked=True regardless of token count
        m = self._outcome_metrics(outcome)
        if not g1.passed:
            self.state.mark_stage_failed(
                stage_name=stage_name,
                error=g1.message,
                gate_name=g1.name,
                gate_message=g1.message,
                agent_invoked=True,
                **m,
            )
            return False, g1.message

        self.state.mark_stage_completed(
            stage_name=stage_name,
            gate_name=g1.name,
            gate_passed=g1.passed,
            gate_message=g1.message,
            agent_invoked=True,
            **m,
        )
        return True, None

    def _run_design_stage(self) -> tuple[bool, str | None]:
        """Stage 2 -- Design: always runs DesignAgent, then evaluates G2."""
        stage_name = "design"
        self.state.mark_stage_start(stage_name)

        agent = create_design_agent(model=self.config.model_name)
        ctx = self._make_ctx(stage_name, f"Create technical design and manifest for: {self.config.idea}")
        outcome: AgentOutcome = agent.run(ctx)

        g2: GateResult = evaluate_gate_g2(self.store.artifacts_dir)
        m = self._outcome_metrics(outcome)
        if not g2.passed:
            self.state.mark_stage_failed(
                stage_name=stage_name,
                error=g2.message,
                gate_name=g2.name,
                gate_message=g2.message,
                agent_invoked=True,
                **m,
            )
            return False, g2.message

        self.state.mark_stage_completed(
            stage_name=stage_name,
            gate_name=g2.name,
            gate_passed=g2.passed,
            gate_message=g2.message,
            agent_invoked=True,
            **m,
        )
        return True, None

    def _run_development_stage(self) -> tuple[bool, str | None]:
        """Stage 3 -- Development: always runs DeveloperAgent, then evaluates G3."""
        stage_name = "development"
        self.state.mark_stage_start(stage_name)

        agent = create_developer_agent(model=self.config.model_name)
        ctx = self._make_ctx(stage_name, "Implement source code from manifest.json in dependency order")
        outcome: AgentOutcome = agent.run(ctx)

        g3: GateResult = evaluate_gate_g3(
            self.store.project_dir,
            manifest_path=self.store.artifacts_dir / "manifest.json",
        )
        m = self._outcome_metrics(outcome)
        if not g3.passed:
            self.state.mark_stage_failed(
                stage_name=stage_name,
                error=g3.message,
                gate_name=g3.name,
                gate_message=g3.message,
                agent_invoked=True,
                **m,
            )
            return False, g3.message

        self.state.mark_stage_completed(
            stage_name=stage_name,
            gate_name=g3.name,
            gate_passed=g3.passed,
            gate_message=g3.message,
            agent_invoked=True,
            **m,
        )
        return True, None

    def _run_testing_stage(self) -> tuple[bool, str | None]:
        """
        Stage 4 -- Testing: runs TesterAgent and evaluates Gate G4.
        If Gate G4 fails, feeds the G4 failure back to TesterAgent once before
        proceeding to Stage 5 (the Debugger loop).
        """
        stage_name = "testing"
        self.state.mark_stage_start(stage_name)

        tester = create_tester_agent(model=self.config.model_name)
        ctx = self._make_ctx(stage_name, "Author requirement-traced tests and execute pytest with coverage")
        outcome: AgentOutcome = tester.run(ctx)

        om0 = self._outcome_metrics(outcome)
        total_tokens = om0["tokens"]
        total_prompt = om0["prompt_tokens"]
        total_comp = om0["completion_tokens"]
        total_iters = om0["iterations"]
        total_corrections = om0["correction_attempts"]
        total_tools = om0["tool_calls"]
        tools_by_tool: dict[str, int] = dict(om0["tool_calls_by_tool"])
        total_dur = om0["duration"]

        report_source = outcome.artifacts.get("test_report") or (self.store.artifacts_dir / "test_report.json")
        g4: GateResult = evaluate_gate_g4(
            report_source,
            min_coverage=self.config.min_test_coverage,
            project_dir=self.store.project_dir,
            artifacts_dir=self.store.artifacts_dir,
        )

        # Gate G4 failure feeds the Tester once before entering Debugger loop
        if not g4.passed:
            self.event_logger.log(
                stage=stage_name,
                agent="orchestrator",
                event_type="g4_tester_retry",
                details={"message": g4.message, **g4.details},
            )
            budget_ok, budget_reason = self._check_budget(pending_tokens=total_tokens)
            if not budget_ok:
                self._trigger_budget_stop(
                    stage_name,
                    budget_reason or "Budget exceeded",
                    spent_tokens=total_tokens,
                    spent_iters=total_iters,
                    spent_dur=total_dur,
                    agent_invoked=True,
                    spent_prompt_tokens=total_prompt,
                    spent_completion_tokens=total_comp,
                    spent_corrections=total_corrections,
                    spent_tool_calls=total_tools,
                    spent_tool_calls_by_tool=tools_by_tool,
                )
                return False, budget_reason

            retry_ctx = self._make_ctx(
                stage_name,
                f"Gate G4 failed. Fix missing/vacuous/failing tests or coverage gaps in tests/:\n{g4.message}",
                state_extras={
                    "generate_tests": True,
                    "repair_tests": True,
                    "g4_feedback": g4.message,
                    "g4_details": g4.details,
                },
            )
            retry_outcome: AgentOutcome = tester.run(retry_ctx)
            om1 = self._outcome_metrics(retry_outcome)
            total_tokens += om1["tokens"]
            total_prompt += om1["prompt_tokens"]
            total_comp += om1["completion_tokens"]
            total_iters += om1["iterations"]
            total_corrections += om1["correction_attempts"]
            total_tools += om1["tool_calls"]
            for tn, tc in om1["tool_calls_by_tool"].items():
                tools_by_tool[tn] = tools_by_tool.get(tn, 0) + tc
            total_dur += om1["duration"]

            retry_report_source = (
                retry_outcome.artifacts.get("test_report")
                or (self.store.artifacts_dir / "test_report.json")
            )
            g4 = evaluate_gate_g4(
                retry_report_source,
                min_coverage=self.config.min_test_coverage,
                project_dir=self.store.project_dir,
                artifacts_dir=self.store.artifacts_dir,
            )

        self.state.mark_stage_completed(
            stage_name=stage_name,
            tokens=total_tokens,
            prompt_tokens=total_prompt,
            completion_tokens=total_comp,
            iterations=total_iters,
            correction_attempts=total_corrections,
            tool_calls=total_tools,
            tool_calls_by_tool=tools_by_tool,
            duration=total_dur,
            gate_name="G4",
            gate_passed=g4.passed,
            gate_message=g4.message,
            agent_invoked=True,
        )
        return True, None

    def _run_debugging_stage(self) -> tuple[bool, str | None]:
        """
        Stage 5 -- Debugging:
        - If Stage 4 passed Gate G4: skip DebuggerAgent and record deterministic skip.
        - Otherwise: run up to max_debug_cycles (default 3) Debugger -> Tester cycles.
          Enforces global token budget between cycles so budget stops mid-stage cleanly.
        """
        stage_name = "debugging"
        self.state.mark_stage_start(stage_name)

        testing_state = self.state.stages.get("testing")
        if testing_state is not None and testing_state.gate_passed is True:
            self.state.mark_stage_skipped(
                stage_name=stage_name,
                reason="All tests passed in testing stage",
                gate_name="G4",
                gate_passed=True,
                gate_message="Debugging skipped: zero test failures",
            )
            return True, None

        total_tokens = 0
        total_prompt = 0
        total_comp = 0
        total_iters = 0
        total_corrections = 0
        total_tools = 0
        tools_by_tool: dict[str, int] = {}
        total_dur = 0.0
        invoked_in_stage = False
        debugger = create_debugger_agent(model=self.config.model_name)
        tester = create_tester_agent(model=self.config.model_name)
        g4: GateResult | None = None

        def _accum(out: AgentOutcome) -> None:
            nonlocal total_tokens, total_prompt, total_comp, total_iters, total_corrections, total_tools, total_dur
            om = self._outcome_metrics(out)
            total_tokens += om["tokens"]
            total_prompt += om["prompt_tokens"]
            total_comp += om["completion_tokens"]
            total_iters += om["iterations"]
            total_corrections += om["correction_attempts"]
            total_tools += om["tool_calls"]
            for tn, tc in om["tool_calls_by_tool"].items():
                tools_by_tool[tn] = tools_by_tool.get(tn, 0) + tc
            total_dur += om["duration"]

        for cycle in range(1, self.config.max_debug_cycles + 1):
            # Inspect current test_report.json: if all executed tests passed (total > 0, failed == 0,
            # no failures) and Gate G4 failed solely due to coverage/vacuity/missing-test gaps,
            # route repair to TesterAgent instead of running DebuggerAgent (which cannot write tests/).
            tr_path = self.store.artifacts_dir / "test_report.json"
            tr_data: dict[str, Any] = {}
            if tr_path.exists():
                try:
                    import json as _json
                    tr_data = _json.loads(tr_path.read_text(encoding="utf-8"))
                except Exception:
                    tr_data = {}
            is_test_gap_only = (
                int(tr_data.get("total", 0) or 0) > 0
                and int(tr_data.get("failed", 0) or 0) == 0
                and not (tr_data.get("failures") or [])
            )

            if not is_test_gap_only:
                # Budget check before running Debugger
                budget_ok, budget_reason = self._check_budget(pending_tokens=total_tokens)
                if not budget_ok:
                    self._trigger_budget_stop(
                        stage_name, budget_reason or "Budget exceeded",
                        spent_tokens=total_tokens, spent_iters=total_iters, spent_dur=total_dur,
                        agent_invoked=invoked_in_stage,
                        spent_prompt_tokens=total_prompt, spent_completion_tokens=total_comp,
                        spent_corrections=total_corrections, spent_tool_calls=total_tools,
                        spent_tool_calls_by_tool=tools_by_tool,
                    )
                    return False, budget_reason

                dbg_ctx = self._make_ctx(stage_name, f"Debug failing tests (cycle {cycle}/{self.config.max_debug_cycles})")
                dbg_outcome: AgentOutcome = debugger.run(dbg_ctx)
                invoked_in_stage = True
                _accum(dbg_outcome)

            # Budget check mid-stage before re-running Tester
            budget_ok, budget_reason = self._check_budget(pending_tokens=total_tokens)
            if not budget_ok:
                self._trigger_budget_stop(
                    stage_name, budget_reason or "Budget exceeded",
                    spent_tokens=total_tokens, spent_iters=total_iters, spent_dur=total_dur,
                    agent_invoked=invoked_in_stage,
                    spent_prompt_tokens=total_prompt, spent_completion_tokens=total_comp,
                    spent_corrections=total_corrections, spent_tool_calls=total_tools,
                    spent_tool_calls_by_tool=tools_by_tool,
                )
                return False, budget_reason

            g4_fb_msg = g4.message if g4 is not None else (testing_state.gate_message if testing_state else "")
            if is_test_gap_only:
                invoked_in_stage = True
                tst_ctx = self._make_ctx(
                    stage_name,
                    f"Gate G4 failed on coverage or missing/vacuous tests. Repair tests/:\n{g4_fb_msg}",
                    state_extras={
                        "generate_tests": True,
                        "repair_tests": True,
                        "g4_feedback": g4_fb_msg,
                    },
                )
            else:
                tst_ctx = self._make_ctx(
                    stage_name,
                    f"Re-run tests after debug cycle {cycle}",
                    state_extras={"generate_tests": False},
                )
            tst_outcome: AgentOutcome = tester.run(tst_ctx)
            _accum(tst_outcome)

            report_source = tst_outcome.artifacts.get("test_report") or (self.store.artifacts_dir / "test_report.json")
            g4 = evaluate_gate_g4(
                report_source,
                min_coverage=self.config.min_test_coverage,
                project_dir=self.store.project_dir,
                artifacts_dir=self.store.artifacts_dir,
            )
            if g4.passed:
                break

        if g4 is None or not g4.passed:
            msg = g4.message if g4 else "Gate G4 failed after debugging cycles"
            self.state.mark_stage_failed(
                stage_name=stage_name,
                error=msg,
                tokens=total_tokens,
                prompt_tokens=total_prompt,
                completion_tokens=total_comp,
                iterations=total_iters,
                correction_attempts=total_corrections,
                tool_calls=total_tools,
                tool_calls_by_tool=tools_by_tool,
                duration=total_dur,
                gate_name="G4",
                gate_message=msg,
                agent_invoked=invoked_in_stage,
            )
            return False, msg

        self.state.mark_stage_completed(
            stage_name=stage_name,
            tokens=total_tokens,
            prompt_tokens=total_prompt,
            completion_tokens=total_comp,
            iterations=total_iters,
            correction_attempts=total_corrections,
            tool_calls=total_tools,
            tool_calls_by_tool=tools_by_tool,
            duration=total_dur,
            gate_name="G4",
            gate_passed=True,
            gate_message=g4.message,
            agent_invoked=invoked_in_stage,
        )
        return True, None

    def _run_review_stage(self) -> tuple[bool, str | None]:
        """
        Stage 6 -- Review: runs ReviewerAgent, evaluates Gate G5.
        If G5 fails due to critical findings:
          1. Invokes DeveloperAgent once to fix critical findings.
          2. Re-runs TesterAgent once to verify fixes pass tests.
          3. Re-runs ReviewerAgent and re-evaluates Gate G5.
        """
        stage_name = "review"
        self.state.mark_stage_start(stage_name)

        reviewer = create_reviewer_agent(model=self.config.model_name)
        ctx = self._make_ctx(stage_name, "Perform static security and maintainability review")
        review_outcome: AgentOutcome = reviewer.run(ctx)

        om0 = self._outcome_metrics(review_outcome)
        total_tokens = om0["tokens"]
        total_prompt = om0["prompt_tokens"]
        total_comp = om0["completion_tokens"]
        total_iters = om0["iterations"]
        total_corrections = om0["correction_attempts"]
        total_tools = om0["tool_calls"]
        tools_by_tool: dict[str, int] = dict(om0["tool_calls_by_tool"])
        total_dur = om0["duration"]
        # ReviewerAgent marks pure static AST review with artifacts["deterministic"]=True;
        # mocked or LLM-backed agent runs report agent_invoked=True regardless of token count.
        invoked_in_stage = not bool(review_outcome.artifacts.get("deterministic", False))

        def _accum_rev(out: AgentOutcome) -> None:
            nonlocal total_tokens, total_prompt, total_comp, total_iters, total_corrections, total_tools, total_dur
            om = self._outcome_metrics(out)
            total_tokens += om["tokens"]
            total_prompt += om["prompt_tokens"]
            total_comp += om["completion_tokens"]
            total_iters += om["iterations"]
            total_corrections += om["correction_attempts"]
            total_tools += om["tool_calls"]
            for tn, tc in om["tool_calls_by_tool"].items():
                tools_by_tool[tn] = tools_by_tool.get(tn, 0) + tc
            total_dur += om["duration"]

        review_source = review_outcome.artifacts.get("review_report") or (self.store.artifacts_dir / "review.json")
        g5: GateResult = evaluate_gate_g5(review_source)

        if not g5.passed:
            self.event_logger.log(
                stage=stage_name,
                agent="orchestrator",
                event_type="g5_critical_feedback_loop",
                details={"message": g5.message},
            )

            # Mid-stage budget check before Developer fix
            budget_ok, budget_reason = self._check_budget(pending_tokens=total_tokens)
            if not budget_ok:
                self._trigger_budget_stop(
                    stage_name, budget_reason or "Budget exceeded",
                    spent_tokens=total_tokens, spent_iters=total_iters, spent_dur=total_dur,
                    agent_invoked=invoked_in_stage,
                    spent_prompt_tokens=total_prompt, spent_completion_tokens=total_comp,
                    spent_corrections=total_corrections, spent_tool_calls=total_tools,
                    spent_tool_calls_by_tool=tools_by_tool,
                )
                return False, budget_reason

            dev_agent = create_developer_agent(model=self.config.model_name)
            critical_details = g5.details.get("critical_findings", [])
            dev_task = (
                "Fix the following critical security/quality findings in the source code:\n"
                + "\n".join(
                    f"- [{f.get('severity', 'critical')}] "
                    f"{f.get('file', '')}{':' + str(f.get('line')) if f.get('line') else ''}: "
                    f"{f.get('description') or f.get('message', '')}"
                    + (f" (Fix: {f.get('recommendation')})" if f.get("recommendation") else "")
                    for f in critical_details
                )
            )
            dev_ctx = self._make_ctx(stage_name, dev_task)
            dev_outcome: AgentOutcome = dev_agent.run(dev_ctx)
            invoked_in_stage = True
            _accum_rev(dev_outcome)

            # Mid-stage budget check before Tester re-run
            budget_ok, budget_reason = self._check_budget(pending_tokens=total_tokens)
            if not budget_ok:
                self._trigger_budget_stop(
                    stage_name, budget_reason or "Budget exceeded",
                    spent_tokens=total_tokens, spent_iters=total_iters, spent_dur=total_dur,
                    agent_invoked=invoked_in_stage,
                    spent_prompt_tokens=total_prompt, spent_completion_tokens=total_comp,
                    spent_corrections=total_corrections, spent_tool_calls=total_tools,
                    spent_tool_calls_by_tool=tools_by_tool,
                )
                return False, budget_reason

            tester = create_tester_agent(model=self.config.model_name)
            tester_ctx = self._make_ctx(
                stage_name,
                "Re-run tests after critical-finding fixes",
                state_extras={"generate_tests": False},
            )
            tester_outcome: AgentOutcome = tester.run(tester_ctx)
            _accum_rev(tester_outcome)

            # Verify Tester re-run didn't break tests if test report exists
            report_source = tester_outcome.artifacts.get("test_report")
            if report_source is not None or (self.store.artifacts_dir / "test_report.json").exists():
                retest_g4 = evaluate_gate_g4(
                    report_source or (self.store.artifacts_dir / "test_report.json"),
                    min_coverage=self.config.min_test_coverage,
                    project_dir=self.store.project_dir,
                    artifacts_dir=self.store.artifacts_dir,
                )
                if not retest_g4.passed:
                    err = f"Tester re-run after G5 fix failed: {retest_g4.message}"
                    self.state.mark_stage_failed(
                        stage_name=stage_name,
                        error=err,
                        tokens=total_tokens,
                        prompt_tokens=total_prompt,
                        completion_tokens=total_comp,
                        iterations=total_iters,
                        correction_attempts=total_corrections,
                        tool_calls=total_tools,
                        tool_calls_by_tool=tools_by_tool,
                        duration=total_dur,
                        gate_name=g5.name,
                        gate_message=err,
                        agent_invoked=invoked_in_stage,
                    )
                    return False, err

            # Re-run Reviewer and re-evaluate G5
            review_outcome2: AgentOutcome = reviewer.run(
                self._make_ctx(stage_name, "Re-review code after critical-finding fixes")
            )
            _accum_rev(review_outcome2)

            review_source2 = review_outcome2.artifacts.get("review_report") or (self.store.artifacts_dir / "review.json")
            g5 = evaluate_gate_g5(review_source2)
            if not g5.passed:
                self.state.mark_stage_failed(
                    stage_name=stage_name,
                    error=g5.message,
                    tokens=total_tokens,
                    prompt_tokens=total_prompt,
                    completion_tokens=total_comp,
                    iterations=total_iters,
                    correction_attempts=total_corrections,
                    tool_calls=total_tools,
                    tool_calls_by_tool=tools_by_tool,
                    duration=total_dur,
                    gate_name=g5.name,
                    gate_message=g5.message,
                    agent_invoked=invoked_in_stage,
                )
                return False, g5.message

        self.state.mark_stage_completed(
            stage_name=stage_name,
            tokens=total_tokens,
            prompt_tokens=total_prompt,
            completion_tokens=total_comp,
            iterations=total_iters,
            correction_attempts=total_corrections,
            tool_calls=total_tools,
            tool_calls_by_tool=tools_by_tool,
            duration=total_dur,
            gate_name=g5.name,
            gate_passed=g5.passed,
            gate_message=g5.message,
            agent_invoked=invoked_in_stage,
        )
        return True, None

    def _run_documentation_stage(self) -> tuple[bool, str | None]:
        """Stage 7 -- Documentation: always runs DocumenterAgent, then evaluates G6."""
        stage_name = "documentation"
        self.state.mark_stage_start(stage_name)

        agent = create_documenter_agent(model=self.config.model_name)
        ctx = self._make_ctx(stage_name, "Author README.md and docs/ARCHITECTURE.md")
        outcome: AgentOutcome = agent.run(ctx)

        g6: GateResult = evaluate_gate_g6(self.store.project_dir)
        # DocumenterAgent marks deterministic template generation with artifacts["deterministic"]=True;
        # mocked or LLM-backed agent runs report agent_invoked=True regardless of token count.
        invoked = not bool(outcome.artifacts.get("deterministic", False))
        m = self._outcome_metrics(outcome)
        if not g6.passed:
            self.state.mark_stage_failed(
                stage_name=stage_name,
                error=g6.message,
                gate_name=g6.name,
                gate_message=g6.message,
                agent_invoked=invoked,
                **m,
            )
            return False, g6.message

        self.state.mark_stage_completed(
            stage_name=stage_name,
            gate_name=g6.name,
            gate_passed=g6.passed,
            gate_message=g6.message,
            agent_invoked=invoked,
            **m,
        )
        return True, None
