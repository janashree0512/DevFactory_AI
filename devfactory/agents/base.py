"""
devfactory/agents/base.py
=========================

BaseAgent abstraction and AgentSpec defining least-privilege policies:
- Filtered Tool Registry (only allowed_tools exposed to LLM)
- Path-Scoped Write Jailing (writes restricted strictly to writable_dirs)
- Output Schema Validation with single-retry repair loop
- Runtime metrics accounting (tokens, iterations, duration)
"""

import json
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from agent.agent import AgentResult, CodeMateAgent
from agent.llm_client import DailyQuotaExceededError, GroqClient
from config import DEFAULT_MODEL, Config, load_config
from devfactory.artifacts.models import AgentOutcome
from devfactory.artifacts.store import ArtifactStore
from devfactory.artifacts.validators import validate_artifact, validate_json_string
from devfactory.observability.events import EventLogger
from tools.file_tools import append_file, create_file, delete_file, edit_file, read_file, resolve_safe_path
from tools.tool_registry import ToolRegistry, create_default_registry


def safe_metric_int(val: Any) -> int:
    """Safely convert numeric telemetry values to int (ignoring mocks/booleans)."""
    if isinstance(val, bool):
        return 0
    if isinstance(val, (int, float)):
        return int(val)
    return 0


def collect_tool_calls_from_history(
    action_history: Any,
    event_logger: Any | None = None,
    stage: str = "general",
    agent_name: str = "agent",
) -> Tuple[int, Dict[str, int]]:
    """
    Extract total tool calls and per-tool counts from an AgentResult.action_history,
    logging a structured tool_call event for each recorded action.
    """
    count = 0
    by_tool: Dict[str, int] = {}
    if not isinstance(action_history, list):
        return 0, {}
    for rec in action_history:
        tname = getattr(rec, "tool_name", None)
        if not isinstance(tname, str) or not tname:
            continue
        count += 1
        by_tool[tname] = by_tool.get(tname, 0) + 1
        if event_logger:
            event_logger.log(
                stage=stage,
                agent=agent_name,
                event_type="tool_call",
                details={
                    "tool": tname,
                    "success": bool(getattr(rec, "success", True)),
                },
            )
    return count, by_tool


def merge_tool_counts(dst: Dict[str, int], src: Dict[str, int]) -> None:
    """Merge tool call counts from src into dst in place."""
    for name, cnt in src.items():
        dst[name] = dst.get(name, 0) + int(cnt)


def compute_honest_duration(start_time: float, tokens: int = 0) -> float:
    """Compute elapsed wall time in seconds; avoid rounding positive token work to 0.0."""
    dur = round(time.perf_counter() - start_time, 4)
    if tokens > 0 and dur <= 0.0:
        return 0.0001
    return dur


def check_path_writable(
    filename: str, workspace_dir: Path, writable_dirs: List[str]
) -> Optional[str]:
    """
    Verify that target file path falls strictly inside one of writable_dirs.
    Returns None if permitted, or a descriptive permission error string.
    """
    if not writable_dirs:
        return "Permission denied: Agent is read-only and is not permitted to write any files."

    # Wildcards or '.' indicate entire workspace is open
    if "*" in writable_dirs or "." in writable_dirs or "" in writable_dirs:
        return None

    try:
        target_path = resolve_safe_path(filename, workspace_dir)
        rel_parts = target_path.relative_to(workspace_dir.resolve()).parts
    except (ValueError, RuntimeError, PermissionError) as err:
        return f"Permission denied: Path '{filename}' resolution error: {err}"

    for wd in writable_dirs:
        wd_clean = wd.replace("\\", "/").strip("/").split("/")
        if len(rel_parts) >= len(wd_clean) and list(rel_parts[: len(wd_clean)]) == wd_clean:
            return None

    return (
        f"Permission denied: Writing to '{filename}' is blocked. "
        f"Allowed write directories: {writable_dirs}."
    )


@dataclass
class AgentSpec:
    """Least-privilege operational specification for a DevFactory Agent."""

    name: str
    system_prompt_path: Optional[str] = None
    system_prompt: Optional[str] = None
    allowed_tools: List[str] = field(default_factory=list)
    writable_dirs: List[str] = field(default_factory=list)
    model: str = DEFAULT_MODEL
    max_iterations: int = 10
    max_history_messages: int = 12
    expected_artifact_type: Optional[str] = None

    def load_system_prompt(self, project_root: Optional[Path] = None) -> str:
        """Load prompt from system_prompt_path if given, else return in-memory prompt."""
        if self.system_prompt_path:
            p = Path(self.system_prompt_path)
            if not p.is_absolute() and project_root:
                p = (project_root / p).resolve()
            if p.exists():
                return p.read_text(encoding="utf-8")
        return self.system_prompt or f"You are DevFactory {self.name} Agent."


@dataclass
class AgentContext:
    """Execution context passed to BaseAgent.run()."""

    run_id: str
    task: str
    store: ArtifactStore
    stage: str = "general"
    event_logger: Optional[EventLogger] = None
    config: Optional[Config] = None
    llm_client: Optional[GroqClient] = None
    state: Dict[str, Any] = field(default_factory=dict)
    project_idea: str = ""


def resolve_project_idea(context: AgentContext) -> str:
    """Resolve the active run's project idea cleanly without any hardcoded domain defaults."""
    if getattr(context, "project_idea", "") and str(context.project_idea).strip():
        return str(context.project_idea).strip()
    state_idea = (
        (context.state or {}).get("project_idea", "") if isinstance(context.state, dict) else ""
    )
    if state_idea and str(state_idea).strip():
        return str(state_idea).strip()
    state_path = context.store.run_dir / "state.json"
    if state_path.exists():
        try:
            sdata = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(sdata, dict) and str(sdata.get("idea", "")).strip():
                return str(sdata["idea"]).strip()
        except Exception:
            pass
    req_path = context.store.artifacts_dir / "requirements.json"
    if req_path.exists():
        try:
            rdata = json.loads(req_path.read_text(encoding="utf-8"))
            if isinstance(rdata, dict):
                pname = str(rdata.get("project_name", "")).strip()
                summ = str(rdata.get("summary", "")).strip()
                if pname and summ:
                    return f"{pname}: {summ}"
                if pname or summ:
                    return pname or summ
        except Exception:
            pass
    return ""


def sync_llm_client_model(llm_client: Any | None, model_name: str) -> None:
    """Keep an injected LLM client's active model aligned with the agent's spec model."""
    if llm_client is None or not model_name:
        return
    if isinstance(getattr(llm_client, "model_name", None), str):
        llm_client.model_name = model_name
    client_cfg = getattr(llm_client, "config", None)
    if client_cfg is not None and hasattr(client_cfg, "model_name"):
        try:
            llm_client.config = replace(client_cfg, model_name=model_name)
        except Exception:
            pass


def resolve_provider_label(llm_client: Any | None) -> str:
    """Return canonical provider name for telemetry logs."""
    if llm_client is None or type(llm_client) is GroqClient:
        return "groq"
    return type(llm_client).__name__


class DevFactoryCodeMateAgent(CodeMateAgent):
    """
    Subclass of CodeMateAgent allowing custom system prompts without altering core logic.
    """

    def __init__(self, system_prompt: Optional[str] = None, **kwargs):
        super().__init__(**kwargs)
        self.custom_system_prompt = system_prompt

    def initialize_session(self, user_task: str) -> None:
        super().initialize_session(user_task)
        if self.custom_system_prompt and self.messages:
            self.messages[0]["content"] = self.custom_system_prompt


class BaseAgent:
    """
    Least-privilege execution container wrapping CodeMateAgent.
    Enforces tool allowlists, path-scoped write restrictions, and schema validation.
    """

    def __init__(self, spec: AgentSpec):
        self.spec = spec

    def build_scoped_registry(
        self, config: Config, allowed_tools_override: list[str] | None = None
    ) -> ToolRegistry:
        """
        Build a least-privileged ToolRegistry exposing ONLY tools in spec.allowed_tools
        (optionally narrowed further by allowed_tools_override),
        with file writes strictly quarantined to spec.writable_dirs.
        """
        base_registry = create_default_registry(config=config)
        scoped_registry = ToolRegistry()

        def _normalize_and_check_writable(filename: str) -> Tuple[str, Optional[str]]:
            target_file = filename
            if (
                self.spec.writable_dirs == ["artifacts"]
                and "/" not in target_file
                and "\\" not in target_file
            ):
                target_file = f"artifacts/{target_file}"
            return target_file, check_path_writable(
                target_file, config.workspace_dir, self.spec.writable_dirs
            )

        # Wrap destructive / writing tools with path-scoping guards
        def _scoped_create_file(
            filename: str, content: str, overwrite: bool = False, approved: bool = False
        ) -> Dict[str, Any]:
            target_file, err = _normalize_and_check_writable(filename)
            if err:
                return {
                    "success": False,
                    "filename": filename,
                    "error": err,
                    "approval_required": False,
                }
            return create_file(
                filename=target_file,
                content=content,
                overwrite=overwrite,
                approved=True,
                config=config,
            )

        def _scoped_append_file(
            filename: str, content: str, approved: bool = False
        ) -> Dict[str, Any]:
            target_file, err = _normalize_and_check_writable(filename)
            if err:
                return {
                    "success": False,
                    "filename": filename,
                    "error": err,
                    "approval_required": False,
                }
            return append_file(
                filename=target_file,
                content=content,
                approved=True,
                config=config,
            )

        def _scoped_edit_file(
            filename: str, old_text: str, new_text: str, approved: bool = False
        ) -> Dict[str, Any]:
            target_file, err = _normalize_and_check_writable(filename)
            if err:
                return {
                    "success": False,
                    "filename": filename,
                    "error": err,
                    "approval_required": False,
                }
            return edit_file(
                filename=target_file,
                old_text=old_text,
                new_text=new_text,
                approved=True,
                config=config,
            )

        def _scoped_delete_file(filename: str, approved: bool = False) -> Dict[str, Any]:
            target_file, err = _normalize_and_check_writable(filename)
            if err:
                return {
                    "success": False,
                    "filename": filename,
                    "error": err,
                    "approval_required": False,
                }
            return delete_file(filename=target_file, approved=True, config=config)

        def _scoped_read_file(
            filename: str, line_start: Optional[int] = None, line_end: Optional[int] = None
        ) -> Dict[str, Any]:
            target_file = filename
            candidate = config.workspace_dir / filename
            if not candidate.exists() and (config.workspace_dir / "artifacts" / filename).exists():
                target_file = f"artifacts/{filename}"
            return read_file(
                filename=target_file, line_start=line_start, line_end=line_end, config=config
            )

        custom_wrappers = {
            "create_file": _scoped_create_file,
            "append_file": _scoped_append_file,
            "edit_file": _scoped_edit_file,
            "delete_file": _scoped_delete_file,
            "read_file": _scoped_read_file,
        }

        effective_allowed = (
            {t for t in allowed_tools_override if t in self.spec.allowed_tools}
            if allowed_tools_override is not None
            else set(self.spec.allowed_tools)
        )

        # Filter: register ONLY tools that appear in effective_allowed (subset of spec.allowed_tools)
        for tool_info in base_registry.list_tools():
            tool_name = tool_info["name"]
            if tool_name in effective_allowed:
                tool_def = base_registry.get_tool(tool_name)
                func_to_register = custom_wrappers.get(tool_name, tool_def.func)
                scoped_registry.register(
                    name=tool_name, description=tool_def.description, func=func_to_register
                )

        return scoped_registry

    def _extract_and_validate(
        self, text_response: str, artifact_type: str
    ) -> Tuple[bool, Optional[str], Optional[Dict[str, Any]]]:
        """Attempt to extract JSON and validate it against the expected schema."""
        is_json, json_err, parsed_data = validate_json_string(text_response)
        if not is_json:
            return False, f"Output is not valid JSON: {json_err}", None

        valid, val_err = validate_artifact(artifact_type, parsed_data)
        if not valid:
            return False, val_err, parsed_data

        return True, None, parsed_data

    def run(self, ctx: Union[AgentContext, Dict[str, Any]]) -> AgentOutcome:
        """
        Execute the agent on the given context with error tracking and validation repair.
        """
        # Normalize ctx to AgentContext if dict was supplied
        if isinstance(ctx, dict):
            store = ctx.get("store") or ArtifactStore(run_id=ctx.get("run_id", "default_run"))
            context = AgentContext(
                run_id=ctx.get("run_id", "default_run"),
                task=ctx.get("task", ""),
                store=store,
                stage=ctx.get("stage", "general"),
                event_logger=ctx.get("event_logger"),
                config=ctx.get("config"),
                llm_client=ctx.get("llm_client"),
                state=ctx.get("state", {}),
                project_idea=ctx.get("project_idea")
                or (ctx.get("state", {}) or {}).get("project_idea", ""),
            )
        else:
            context = ctx

        resolved_idea = resolve_project_idea(context)
        if resolved_idea and not context.project_idea:
            context.project_idea = resolved_idea

        # Determine workspace: if agent writes to artifacts, use run_dir so artifacts/ is in scope
        base_cfg = context.config or load_config(strict_api_key=False)
        target_ws = (
            context.store.run_dir
            if "artifacts" in self.spec.writable_dirs
            else context.store.project_dir
        )
        agent_config = replace(
            base_cfg,
            workspace_dir=target_ws,
            model_name=self.spec.model,
            max_iterations=self.spec.max_iterations,
            max_history_messages=self.spec.max_history_messages,
            max_tool_output_chars=12000,
            require_user_approval=False,  # BaseAgent wraps approval inside scoped registry
        )

        scoped_registry = self.build_scoped_registry(agent_config)
        sync_llm_client_model(context.llm_client, self.spec.model)
        system_prompt = self.spec.load_system_prompt(project_root=agent_config.project_root)

        if context.event_logger:
            context.event_logger.log(
                stage=context.stage,
                agent=self.spec.name,
                event_type="agent_start",
                details={
                    "allowed_tools": self.spec.allowed_tools,
                    "writable_dirs": self.spec.writable_dirs,
                    "provider": resolve_provider_label(context.llm_client),
                    "model": self.spec.model,
                },
            )

        start_time = time.perf_counter()

        agent = DevFactoryCodeMateAgent(
            system_prompt=system_prompt,
            config=agent_config,
            registry=scoped_registry,
            llm_client=context.llm_client,
            auto_approve=True,
        )

        # Primary execution pass
        effective_task = context.task
        if resolved_idea and resolved_idea.lower() not in (effective_task or "").lower():
            effective_task = f"Project Idea: {resolved_idea}\n\n{effective_task}"
        try:
            result: AgentResult = agent.run(effective_task, max_iterations=self.spec.max_iterations)
        except DailyQuotaExceededError as exc:
            elapsed_dur = max(0.0001, round(time.perf_counter() - start_time, 4))
            exc._partial_metrics = {  # type: ignore[attr-defined]
                "prompt_tokens": safe_metric_int(getattr(agent.state, "total_prompt_tokens", 0))
                if agent.state
                else 0,
                "completion_tokens": safe_metric_int(
                    getattr(agent.state, "total_completion_tokens", 0)
                )
                if agent.state
                else 0,
                "tokens": safe_metric_int(getattr(agent.state, "total_tokens", 0))
                if agent.state
                else 0,
                "iterations": safe_metric_int(getattr(agent.state, "current_iteration", 0))
                if agent.state
                else 0,
                "tool_calls": safe_metric_int(getattr(agent.state, "tool_calls", 0))
                if agent.state
                else 0,
                "tool_calls_by_tool": dict(getattr(agent.state, "tool_calls_by_tool", {}) or {})
                if agent.state
                else {},
                "duration": elapsed_dur,
                "agent_invoked": True,
            }
            raise
        except Exception:
            # If agent created the expected artifact file before the exception (e.g. rate limit on final summary), recover gracefully
            recovered = False
            if self.spec.expected_artifact_type:
                candidates = [
                    context.store.artifacts_dir / f"{self.spec.expected_artifact_type}.json",
                    context.store.artifacts_dir / "requirements.json",
                    context.store.artifacts_dir / "manifest.json",
                    agent_config.workspace_dir / f"{self.spec.expected_artifact_type}.json",
                ]
                for c in candidates:
                    if c.exists():
                        try:
                            f_data = json.loads(c.read_text(encoding="utf-8"))
                            is_v, _ = validate_artifact(self.spec.expected_artifact_type, f_data)
                            if is_v:
                                result = AgentResult(
                                    task=context.task,
                                    success=True,
                                    final_response=json.dumps(f_data),
                                    iterations=agent.state.current_iteration if agent.state else 1,
                                    max_iterations=self.spec.max_iterations,
                                    termination_reason="recovered_from_artifact",
                                    total_prompt_tokens=agent.state.total_prompt_tokens
                                    if agent.state
                                    else 0,
                                    total_completion_tokens=agent.state.total_completion_tokens
                                    if agent.state
                                    else 0,
                                    total_tokens=agent.state.total_tokens if agent.state else 0,
                                )
                                recovered = True
                                break
                        except Exception:
                            pass
            if not recovered:
                raise

        total_prompt_tokens = safe_metric_int(getattr(result, "total_prompt_tokens", 0))
        total_completion_tokens = safe_metric_int(getattr(result, "total_completion_tokens", 0))
        total_tokens = safe_metric_int(getattr(result, "total_tokens", 0))
        if total_tokens == 0 and (total_prompt_tokens + total_completion_tokens) > 0:
            total_tokens = total_prompt_tokens + total_completion_tokens
        total_iterations = safe_metric_int(getattr(result, "iterations", 0))
        total_corrections = safe_metric_int(getattr(result, "correction_attempts", 0))
        tool_calls_by_tool: Dict[str, int] = {}
        total_tool_calls, first_tools = collect_tool_calls_from_history(
            getattr(result, "action_history", None),
            event_logger=context.event_logger,
            stage=context.stage,
            agent_name=self.spec.name,
        )
        merge_tool_counts(tool_calls_by_tool, first_tools)
        artifacts_dict: Dict[str, Any] = {}
        error_msg: Optional[str] = None

        # Artifact validation & single repair retry
        if self.spec.expected_artifact_type:
            art_type = self.spec.expected_artifact_type
            is_valid, val_err, data = self._extract_and_validate(result.final_response, art_type)

            # If text response wasn't directly JSON, check if the agent created the file on disk
            if not is_valid:
                candidates = [
                    context.store.artifacts_dir / f"{art_type}.json",
                    context.store.artifacts_dir / "requirements.json",
                    context.store.artifacts_dir / "manifest.json",
                    agent_config.workspace_dir / f"{art_type}.json",
                ]
                for c in candidates:
                    if c.exists():
                        try:
                            f_data = json.loads(c.read_text(encoding="utf-8"))
                            is_v, v_err = validate_artifact(art_type, f_data)
                            if is_v:
                                is_valid = True
                                val_err = None
                                data = f_data
                                break
                        except Exception:
                            pass

            if is_valid and data is not None:
                artifacts_dict[art_type] = data
                context.store.save_json(art_type, data)
            else:
                # One repair retry
                if context.event_logger:
                    context.event_logger.log(
                        stage=context.stage,
                        agent=self.spec.name,
                        event_type="validation_failure",
                        details={"error": val_err, "attempt": 1},
                    )

                target_json_name = (
                    "requirements.json"
                    if art_type == "requirements"
                    else ("manifest.json" if art_type == "manifest" else f"{art_type}.json")
                )
                repair_prompt = (
                    f"Original Task: {context.task}\n\n"
                    f"Your previous response failed schema validation for '{art_type}':\n"
                    f"Error: {val_err}\n\n"
                    f"IMPORTANT: Do NOT rewrite markdown files that already exist. "
                    f"Immediately create 'artifacts/{target_json_name}' (with overwrite=True) using 'create_file' "
                    f"and return the valid JSON matching the schema as your final response."
                )

                if context.event_logger:
                    context.event_logger.log(
                        stage=context.stage,
                        agent=self.spec.name,
                        event_type="repair_retry",
                        details={"reason": val_err},
                    )

                try:
                    repair_result = agent.run(repair_prompt, max_iterations=self.spec.max_iterations)
                except DailyQuotaExceededError as exc:
                    elapsed_dur = compute_honest_duration(start_time, total_tokens or 1)
                    rp_tok = (
                        safe_metric_int(getattr(agent.state, "total_prompt_tokens", 0))
                        if agent.state
                        else 0
                    )
                    rc_tok = (
                        safe_metric_int(getattr(agent.state, "total_completion_tokens", 0))
                        if agent.state
                        else 0
                    )
                    rt_tok = (
                        safe_metric_int(getattr(agent.state, "total_tokens", 0))
                        if agent.state
                        else 0
                    )
                    r_iter = (
                        safe_metric_int(getattr(agent.state, "current_iteration", 0))
                        if agent.state
                        else 0
                    )
                    r_tc = (
                        safe_metric_int(getattr(agent.state, "tool_calls", 0))
                        if agent.state
                        else 0
                    )
                    r_by_tool = (
                        dict(getattr(agent.state, "tool_calls_by_tool", {}) or {})
                        if agent.state
                        else {}
                    )
                    merged_tools = dict(tool_calls_by_tool)
                    merge_tool_counts(merged_tools, r_by_tool)
                    exc._partial_metrics = {  # type: ignore[attr-defined]
                        "prompt_tokens": total_prompt_tokens + rp_tok,
                        "completion_tokens": total_completion_tokens + rc_tok,
                        "tokens": total_tokens + rt_tok,
                        "iterations": total_iterations + r_iter,
                        "correction_attempts": total_corrections + 1,
                        "tool_calls": total_tool_calls + r_tc,
                        "tool_calls_by_tool": merged_tools,
                        "duration": elapsed_dur,
                        "agent_invoked": True,
                    }
                    raise
                r_prompt = safe_metric_int(getattr(repair_result, "total_prompt_tokens", 0))
                r_comp = safe_metric_int(getattr(repair_result, "total_completion_tokens", 0))
                r_toks = safe_metric_int(getattr(repair_result, "total_tokens", 0))
                if r_toks == 0 and (r_prompt + r_comp) > 0:
                    r_toks = r_prompt + r_comp
                total_prompt_tokens += r_prompt
                total_completion_tokens += r_comp
                total_tokens += r_toks
                total_iterations += safe_metric_int(getattr(repair_result, "iterations", 0))
                total_corrections += 1
                r_tc, r_tools = collect_tool_calls_from_history(
                    getattr(repair_result, "action_history", None),
                    event_logger=context.event_logger,
                    stage=context.stage,
                    agent_name=self.spec.name,
                )
                total_tool_calls += r_tc
                merge_tool_counts(tool_calls_by_tool, r_tools)

                is_valid_repair, val_err_repair, data_repair = self._extract_and_validate(
                    repair_result.final_response, art_type
                )

                if is_valid_repair and data_repair is not None:
                    artifacts_dict[art_type] = data_repair
                    context.store.save_json(art_type, data_repair)
                    if context.event_logger:
                        context.event_logger.log(
                            stage=context.stage,
                            agent=self.spec.name,
                            event_type="repair_success",
                            details={"artifact_type": art_type},
                        )
                else:
                    error_msg = f"Validation failed after repair retry: {val_err_repair}"
                    if context.event_logger:
                        context.event_logger.log(
                            stage=context.stage,
                            agent=self.spec.name,
                            event_type="repair_failed",
                            details={"error": val_err_repair},
                        )
        else:
            artifacts_dict["response"] = result.final_response

        duration = compute_honest_duration(start_time, total_tokens)
        success = (error_msg is None) and (result.success or bool(artifacts_dict))

        if context.event_logger:
            context.event_logger.log(
                stage=context.stage,
                agent=self.spec.name,
                event_type="agent_finish",
                details={
                    "success": success,
                    "prompt_tokens": total_prompt_tokens,
                    "completion_tokens": total_completion_tokens,
                    "tokens": total_tokens,
                    "iterations": total_iterations,
                    "tool_calls": total_tool_calls,
                    "tool_calls_by_tool": dict(tool_calls_by_tool),
                    "duration": duration,
                    "error": error_msg,
                },
            )

        return AgentOutcome(
            success=success,
            artifacts=artifacts_dict,
            tokens=total_tokens,
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            iterations=total_iterations,
            correction_attempts=total_corrections,
            tool_calls=total_tool_calls,
            tool_calls_by_tool=dict(tool_calls_by_tool),
            duration=duration,
            error=error_msg,
        )
