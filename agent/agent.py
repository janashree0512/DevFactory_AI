"""
CodeMate AI - Core Autonomous Agent Controller (agent/agent.py)
==============================================================

Implements the ReAct (Reason + Act + Observe) autonomous execution loop.
Directly communicates with the Groq API using standard function/tool-calling schemas,
dispatches tool executions through the Python tool registry, captures runtime feedback,
analyzes tracebacks with the diagnostics engine, and autonomously attempts error self-correction.

Self-Correction Workflow:
1. Generate & save code to workspace/
2. Execute in restricted subprocess sandbox
3. Capture stdout, stderr, and exit_code
4. If failed, analyze via diagnostics engine (SyntaxError vs RuntimeError vs Timeout vs AssertionError)
5. Feed structured diagnostic feedback into conversation history
6. Model inspects diagnostics, patches file (approved=True, overwrite=True)
7. Re-execute and observe until verified success or max retries
"""

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from agent.diagnostics import DiagnosticReport, parse_execution_error
from agent.llm_client import GroqClient, LLMResponse, ToolCallRequest
from agent.prompts import SYSTEM_PROMPT
from config import Config, load_config
from tools.tool_registry import ToolRegistry, create_default_registry

# Configure module-level logger
logger = logging.getLogger("CodeMateAI.Agent")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [AgentController]: %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def truncate_tool_output(result: dict[str, Any], max_chars: int) -> dict[str, Any]:
    """
    Truncate large text fields (stdout, stderr, content) in tool results
    before sending them back to the LLM context.
    """
    if max_chars <= 0:
        return result

    sanitized = dict(result)
    for key in ("stdout", "stderr", "content"):
        val = sanitized.get(key)
        if isinstance(val, str) and len(val) > max_chars:
            truncated_len = len(val) - max_chars
            sanitized[key] = val[:max_chars] + f"...[truncated {truncated_len} chars]"
    return sanitized


def _serialized_chars(msgs: list[dict[str, Any]]) -> int:
    """Estimate serialized character length across a list of chat messages."""
    try:
        return len(json.dumps(msgs, default=str))
    except Exception:
        return sum(len(str(m)) for m in msgs)


def compress_conversation_history(
    messages: list[dict[str, Any]],
    max_messages: int,
    max_chars: int = 16000,
) -> list[dict[str, Any]]:
    """
    Keep total conversation history under max_messages and max_chars while preserving:
    1. System prompt (messages[0])
    2. Original user task (messages[1])
    3. Tool-call / tool-result pairing integrity (never split an assistant message from its tool response)
    Oldest intermediate tool messages are compressed into compact summaries.
    """
    if (len(messages) <= max_messages and _serialized_chars(messages) <= max_chars) or len(
        messages
    ) <= 3:
        return messages

    # Always keep system prompt and original task
    system_msg = messages[0]
    user_task_msg = messages[1]
    rest = list(messages[2:])

    # We need to drop/compress from the front of `rest` until within limits.
    # Group messages into coherent units so tool_call - tool result pairs never split.
    units: list[list[dict[str, Any]]] = []
    i = 0
    while i < len(rest):
        msg = rest[i]
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            unit = [msg]
            i += 1
            while i < len(rest) and rest[i].get("role") == "tool":
                unit.append(rest[i])
                i += 1
            units.append(unit)
        else:
            units.append([msg])
            i += 1

    # Compress oldest units first when either message count or char budget is exceeded
    compressed_units: list[list[dict[str, Any]]] = []
    total_msgs = 2 + sum(len(u) for u in units)
    base_chars = _serialized_chars([system_msg, user_task_msg])
    unit_chars = [_serialized_chars(u) for u in units]
    total_chars = base_chars + sum(unit_chars)

    for idx, unit in enumerate(units):
        keep_tail = 1 if total_chars > max_chars else 2
        need_compress = (total_msgs > max_messages or total_chars > max_chars) and idx < len(
            units
        ) - keep_tail
        if need_compress:
            tool_desc = []
            for m in unit:
                if m.get("role") == "assistant" and m.get("tool_calls"):
                    for tc in m["tool_calls"]:
                        fn_obj = tc.get("function", {})
                        fn = fn_obj.get("name", "unknown")
                        args_raw = str(fn_obj.get("arguments", ""))
                        hint = ""
                        try:
                            ad = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
                            if isinstance(ad, dict) and ad.get("filename"):
                                hint = f"('{ad['filename']}')"
                        except Exception:
                            pass
                        tool_desc.append(f"{fn}{hint}")
            summary_text = (
                f"[Prior step summary: Agent executed {', '.join(tool_desc) if tool_desc else 'action'}. "
                f"Do not re-read identical files; proceed to next step.]"
            )
            compressed_msg = {"role": "system", "content": summary_text}
            total_msgs = total_msgs - len(unit) + 1
            total_chars = total_chars - unit_chars[idx] + _serialized_chars([compressed_msg])
            compressed_units.append([compressed_msg])
        else:
            compressed_units.append(unit)

    # If still exceeding max_messages due to many single compressed summaries, drop oldest summaries
    flattened = [system_msg, user_task_msg]
    body: list[dict[str, Any]] = []
    for u in compressed_units:
        body.extend(u)

    if len(body) + 2 > max_messages:
        # Keep the most recent (max_messages - 2) messages from body
        body = body[-(max_messages - 2) :]

    flattened.extend(body)
    return flattened


@dataclass
class ToolExecutionRecord:
    """Telemetry record for a single tool execution action."""

    iteration: int
    tool_name: str
    tool_id: str
    arguments: dict[str, Any]
    result: dict[str, Any]
    success: bool


def _safe_token_int(val: Any) -> int:
    """Safely convert numeric token counts to int (ignoring mocks/booleans)."""
    if isinstance(val, bool):
        return 0
    if isinstance(val, (int, float)):
        return int(val)
    return 0


class AgentExecutionState:
    """Tracks state and telemetry across iterations of a task."""

    def __init__(self, task: str, max_iterations: int):
        self.task = task
        self.max_iterations = max_iterations
        self.current_iteration = 0
        self.completed = False
        self.success = False
        self.error_count = 0
        self.plan: list[str] = []
        self.action_logs: list[dict[str, Any]] = []
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0
        self.total_tokens: int = 0
        self.tool_calls: int = 0
        self.tool_calls_by_tool: dict[str, int] = {}

    def set_plan(self, steps: list[str]) -> None:
        """Store or update the numbered task plan."""
        self.plan = [str(step).strip() for step in steps if str(step).strip()]
        self.log_action("update_plan", {"plan": list(self.plan), "step_count": len(self.plan)})

    def get_plan(self) -> list[str]:
        """Return the current task plan."""
        return list(self.plan)

    def log_action(self, action_type: str, details: dict[str, Any]) -> None:
        """Record an action summary for the user interface."""
        self.action_logs.append(
            {"iteration": self.current_iteration, "action": action_type, "details": details}
        )


@dataclass
class AgentResult:
    """Final output and execution report returned by the agent controller."""

    task: str
    success: bool
    final_response: str
    iterations: int
    max_iterations: int
    termination_reason: str
    correction_attempts: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    plan: list[str] = field(default_factory=list)
    execution_history: list[dict[str, Any]] = field(default_factory=list)
    action_history: list[ToolExecutionRecord] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)


class CodeMateAgent:
    """
    Autonomous Coding Agent Controller implementing the ReAct loop
    with automated error detection, diagnosis, and self-correction.
    """

    def __init__(
        self,
        config: Config | None = None,
        registry: ToolRegistry | None = None,
        llm_client: GroqClient | None = None,
        auto_approve: bool = True,
        approval_callback: Callable[[str, dict[str, Any]], bool] | None = None,
    ):
        """
        Initialize the CodeMate AI agent.

        Args:
            config: Application configuration instance.
            registry: Tool registry with available functions.
            llm_client: Groq API client instance.
            auto_approve: If True, automatically approves safe workspace file operations
                          and execution during autonomous runs.
            approval_callback: Optional callback (tool_name, args) -> bool to query approval decisions.
        """
        self.config = config or load_config(strict_api_key=False)
        self.registry = registry or create_default_registry(config=self.config)
        self.llm_client = llm_client or GroqClient(config=self.config)
        self.auto_approve = auto_approve
        self.approval_callback = approval_callback
        self.messages: list[dict[str, Any]] = []
        self.state: AgentExecutionState | None = None

    def initialize_session(self, user_task: str) -> None:
        """
        Initialize message history and execution state for a new programming task.
        """
        self.state = AgentExecutionState(task=user_task, max_iterations=self.config.max_iterations)
        self.messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_task},
        ]

    def get_conversation_history(self) -> list[dict[str, Any]]:
        """Return the current conversation message thread."""
        return list(self.messages)

    def update_plan(self, steps: list[str]) -> dict[str, Any]:
        """
        Store or update a numbered task plan in the agent execution state.
        """
        if self.state is None:
            return {"success": False, "error": "Agent session has not been initialized."}
        if not isinstance(steps, list):
            return {"success": False, "error": "steps must be a list of strings."}

        self.state.set_plan(steps)
        return {
            "success": True,
            "message": f"Plan updated with {len(self.state.plan)} steps.",
            "plan": self.state.get_plan(),
        }

    def show_plan(self) -> dict[str, Any]:
        """
        Return the current numbered task plan.
        """
        if self.state is None:
            return {"success": False, "error": "Agent session has not been initialized."}

        plan = self.state.get_plan()
        return {"success": True, "plan": plan, "total_steps": len(plan)}

    def execute_step(self) -> dict[str, Any]:
        """
        Execute or step forward one iteration in the ReAct lifecycle.
        """
        if self.state is None:
            raise RuntimeError("Agent session must be initialized before executing steps.")

        if self.state.current_iteration >= self.state.max_iterations:
            return {
                "terminated": True,
                "reason": "max_iterations_reached",
                "message": f"Execution halted: Reached limit of {self.state.max_iterations} iterations.",
            }

        self.state.current_iteration += 1
        return {
            "terminated": False,
            "iteration": self.state.current_iteration,
            "status": "ready_for_llm_dispatch",
        }

    def _execute_tool_call(self, tool_call: ToolCallRequest, iteration: int) -> ToolExecutionRecord:
        """
        Dispatch a single tool call through the registry.
        Applies diagnostics on execution failures and maintains error state.
        """
        if not isinstance(tool_call.arguments, dict):
            err_result = {
                "success": False,
                "tool_name": tool_call.tool_name,
                "error": (
                    f"Malformed tool arguments for '{tool_call.tool_name}': "
                    f"expected JSON object, got {type(tool_call.arguments).__name__}."
                ),
            }
            logger.warning("[Iter %d] %s", iteration, err_result["error"])
            return ToolExecutionRecord(
                iteration=iteration,
                tool_name=tool_call.tool_name,
                tool_id=tool_call.id,
                arguments={},
                result=err_result,
                success=False,
            )

        args = dict(tool_call.arguments)

        # Never trust an 'approved' flag supplied by the model in tool_call.arguments.
        # Always set args['approved'] from the agent's own decision (auto_approve or approval_callback).
        tool_def = self.registry.get_tool(tool_call.tool_name)
        if tool_def and "approved" in tool_def.signature.parameters:
            if self.approval_callback is not None:
                args["approved"] = bool(
                    self.approval_callback(tool_call.tool_name, dict(tool_call.arguments))
                )
            else:
                args["approved"] = self.auto_approve

        logger.info(
            "[Iter %d] Dispatching tool: '%s' with arguments: %s",
            iteration,
            tool_call.tool_name,
            args,
        )

        # Execute through Python tool registry
        result = self.registry.dispatch(tool_call.tool_name, **args)
        is_success = bool(result.get("success", False))

        # Perform error diagnostics for Python code execution failures
        if tool_call.tool_name == "execute_python" and not is_success:
            report: DiagnosticReport = parse_execution_error(
                stdout=result.get("stdout", ""),
                stderr=result.get("stderr", ""),
                exit_code=result.get("exit_code"),
                timed_out=result.get("timed_out", False),
            )
            result["diagnostics"] = report.to_dict()
            logger.warning(
                "[Iter %d] Execution failure diagnosed: Category='%s', Type='%s', Line=%s: %s",
                iteration,
                report.category,
                report.exception_name,
                report.failed_line,
                report.actionable_suggestion,
            )
        elif is_success:
            logger.info(
                "[Iter %d] Tool '%s' executed successfully.", iteration, tool_call.tool_name
            )
        else:
            logger.warning(
                "[Iter %d] Tool '%s' reported failure/error: %s",
                iteration,
                tool_call.tool_name,
                result.get("error", "Unknown error"),
            )

        return ToolExecutionRecord(
            iteration=iteration,
            tool_name=tool_call.tool_name,
            tool_id=tool_call.id,
            arguments=args,
            result=result,
            success=is_success,
        )

    def run(
        self,
        task: str,
        max_iterations: int | None = None,
        stop_on_file_write: bool = False,
        register_plan_tools: bool = True,
    ) -> AgentResult:
        """
        Run the autonomous agent loop with error diagnosis and self-correction.

        Args:
            task: Natural language programming instruction.
            max_iterations: Maximum ReAct cycles (defaults to config.max_iterations).

        Returns:
            AgentResult: Execution report with verified answer, attempts, and history.
        """
        limit = max_iterations if max_iterations is not None else self.config.max_iterations
        if limit <= 0:
            limit = 10

        logger.info("Starting CodeMate AI agent task: %s (Max iterations: %d)", task, limit)

        # 1. Initialize conversation history with system prompt and user task
        self.initialize_session(task)
        if self.state:
            self.state.max_iterations = limit

        # Bind plan tools only when multi-step planning is enabled for the task
        if register_plan_tools:
            self.registry.register(
                name="update_plan",
                description="Store or update a numbered step-by-step task plan. Call this first for multi-step tasks.",
                func=self.update_plan,
            )
            self.registry.register(
                name="show_plan",
                description="View the current active task plan.",
                func=self.show_plan,
            )

        action_history: list[ToolExecutionRecord] = []
        execution_history: list[dict[str, Any]] = []
        correction_attempts = 0
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_tokens = 0
        current_iteration = 0
        final_response_text = ""
        termination_reason = "max_iterations_reached"
        success = False

        # Format tool schemas for the LLM
        tool_schemas = self.llm_client.format_tool_schema(self.registry)

        # 2. Main Agent Execution Loop
        failure_tracker: dict[str, int] = {}
        read_counts: dict[str, int] = {}
        malformed_json_counts: dict[str, int] = {}
        total_malformed_json = 0
        max_malformed_retries = max(1, int(getattr(self.config, "max_malformed_tool_retries", 2)))
        repeated_failure_intervened: bool = False

        while current_iteration < limit:
            current_iteration += 1
            if self.state:
                self.state.current_iteration = current_iteration
            logger.info("=== Agent Loop Iteration %d / %d ===", current_iteration, limit)

            # Stage 2: Enforce conversation history ceiling
            self.messages = compress_conversation_history(
                self.messages, self.config.max_history_messages
            )

            # Step A: Query LLM with current conversation history and available tools
            llm_response: LLMResponse = self.llm_client.chat(
                messages=self.messages, tools=tool_schemas, temperature=0.2
            )

            # Track token usage metrics
            p_tok = _safe_token_int(getattr(llm_response, "prompt_tokens", 0))
            c_tok = _safe_token_int(getattr(llm_response, "completion_tokens", 0))
            t_tok = _safe_token_int(getattr(llm_response, "total_tokens", 0))
            if t_tok == 0 and (p_tok + c_tok) > 0:
                t_tok = p_tok + c_tok
            total_prompt_tokens += p_tok
            total_completion_tokens += c_tok
            total_tokens += t_tok
            if self.state:
                self.state.total_prompt_tokens = total_prompt_tokens
                self.state.total_completion_tokens = total_completion_tokens
                self.state.total_tokens = total_tokens

            # Step B: Check if model emitted any tool calls
            if llm_response.has_tool_calls:
                logger.info(
                    "[Iter %d] Model requested %d tool call(s).",
                    current_iteration,
                    len(llm_response.tool_calls),
                )

                # Append assistant message with tool calls to history
                assistant_tool_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": llm_response.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.tool_name,
                                "arguments": json.dumps(tc.arguments)
                                if isinstance(tc.arguments, dict)
                                else str(tc.arguments),
                            },
                        }
                        for tc in llm_response.tool_calls
                    ],
                }
                self.messages.append(assistant_tool_msg)

                # Step C: Execute each tool call and append 'tool' response messages
                abort_for_repeated_failure = False
                abort_for_malformed_tool = False
                malformed_halt_msg = ""
                file_write_tools_only = bool(llm_response.tool_calls)
                all_tools_succeeded = True

                for tool_call in llm_response.tool_calls:
                    if tool_call.tool_name not in {"create_file", "edit_file", "append_file"}:
                        file_write_tools_only = False
                    # Check if tool call arguments was a malformed JSON error from llm_client
                    if (
                        isinstance(tool_call.arguments, dict)
                        and tool_call.arguments.get("__error__") == "malformed_json"
                    ):
                        all_tools_succeeded = False
                        total_malformed_json += 1
                        raw_invalid = str(tool_call.arguments.get("raw", ""))
                        mal_sig = f"{tool_call.tool_name}::{raw_invalid[:160]}"
                        malformed_json_counts[mal_sig] = malformed_json_counts.get(mal_sig, 0) + 1
                        logger.warning(
                            "[Iter %d] Malformed JSON received for tool '%s' (attempt %d, dup %d): %s",
                            current_iteration,
                            tool_call.tool_name,
                            total_malformed_json,
                            malformed_json_counts[mal_sig],
                            raw_invalid,
                        )
                        extra_hint = ""
                        if (
                            "missing properties" in raw_invalid
                            or "did not match schema" in raw_invalid
                        ):
                            extra_hint = (
                                " Put the entire file text or JSON inside the 'content' string argument and pass"
                                " 'filename' as a string; do NOT pass JSON object keys as top-level tool arguments."
                            )
                        elif tool_call.tool_name in {"create_file", "edit_file"}:
                            extra_hint = (
                                " Avoid oversized single JSON arguments: write the initial skeleton/helpers with"
                                " 'create_file' (under ~70 lines) and append remaining functions in chunks using 'append_file'."
                            )
                        err_msg = (
                            f"Invalid JSON or schema in tool call arguments for '{tool_call.tool_name}'."
                            f"{extra_hint} Please resend with strictly valid JSON syntax."
                        )
                        tool_response_msg: dict[str, Any] = {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "name": tool_call.tool_name,
                            "content": json.dumps({"success": False, "error": err_msg}),
                        }
                        self.messages.append(tool_response_msg)
                        if (
                            malformed_json_counts[mal_sig] >= 2
                            or total_malformed_json > max_malformed_retries
                        ):
                            abort_for_malformed_tool = True
                            malformed_halt_msg = (
                                f"Agent halted: tool '{tool_call.tool_name}' repeatedly produced "
                                f"malformed JSON arguments ({total_malformed_json} failure(s))."
                            )
                        continue

                    if tool_call.tool_name == "read_file" and isinstance(tool_call.arguments, dict):
                        rk = json.dumps(tool_call.arguments, sort_keys=True, default=str)
                        read_counts[rk] = read_counts.get(rk, 0) + 1
                        if read_counts[rk] > 1:
                            all_tools_succeeded = False
                            fname = tool_call.arguments.get("filename", "file")
                            msg = (
                                f"Already read '{fname}' with the exact same arguments and no edits occurred. "
                                f"Stop re-reading and proceed directly to writing code/tests or running tests."
                            )
                            self.messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tool_call.id,
                                    "name": tool_call.tool_name,
                                    "content": json.dumps({"success": False, "error": msg}),
                                }
                            )
                            continue

                    record = self._execute_tool_call(tool_call, current_iteration)
                    if record.success and tool_call.tool_name in {"create_file", "edit_file"}:
                        read_counts.clear()
                    action_history.append(record)
                    if self.state:
                        self.state.log_action(tool_call.tool_name, record.result)
                        self.state.tool_calls += 1
                        self.state.tool_calls_by_tool[tool_call.tool_name] = (
                            self.state.tool_calls_by_tool.get(tool_call.tool_name, 0) + 1
                        )

                    # Stage 2: Repeated-failure tracking
                    if not record.success:
                        all_tools_succeeded = False
                        err_str = str(record.result.get("error", ""))
                        call_key = f"{tool_call.tool_name}::{json.dumps(tool_call.arguments, sort_keys=True, default=str)}::{err_str}"
                        failure_tracker[call_key] = failure_tracker.get(call_key, 0) + 1

                        if failure_tracker[call_key] >= 3:
                            if not repeated_failure_intervened:
                                # First time reaching 3: inject intervention message
                                repeated_failure_intervened = True
                                logger.warning(
                                    "[Iter %d] Repeated failure detected for '%s' (3x). Injecting intervention.",
                                    current_iteration,
                                    tool_call.tool_name,
                                )
                                self.messages.append(
                                    {
                                        "role": "user",
                                        "content": (
                                            f"CRITICAL: The action '{tool_call.tool_name}' with arguments {tool_call.arguments} "
                                            f"has failed 3 times with error: '{err_str}'. "
                                            "Do NOT repeat this identical action. Try an alternative approach or different parameters."
                                        ),
                                    }
                                )
                            else:
                                # Still failing after intervention: terminate loop
                                logger.error(
                                    "[Iter %d] Action '%s' repeated failure threshold exceeded. Halting.",
                                    current_iteration,
                                    tool_call.tool_name,
                                )
                                abort_for_repeated_failure = True

                    # Maintain execution-specific history and correction counter
                    if tool_call.tool_name == "execute_python":
                        execution_history.append(
                            {
                                "iteration": current_iteration,
                                "filename": record.arguments.get("filename"),
                                "success": record.success,
                                "exit_code": record.result.get("exit_code"),
                                "stdout": record.result.get("stdout"),
                                "stderr": record.result.get("stderr"),
                                "diagnostics": record.result.get("diagnostics"),
                            }
                        )
                        if not record.success:
                            correction_attempts += 1

                    # Stage 2: Truncate large tool outputs before feeding back to LLM context
                    sanitized_result = truncate_tool_output(
                        record.result, self.config.max_tool_output_chars
                    )

                    # Provide tool output back to LLM context
                    tool_response_msg: dict[str, Any] = {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": tool_call.tool_name,
                        "content": json.dumps(sanitized_result),
                    }
                    self.messages.append(tool_response_msg)

                if abort_for_malformed_tool:
                    success = False
                    termination_reason = "malformed_tool_call"
                    final_response_text = malformed_halt_msg
                    break

                if abort_for_repeated_failure:
                    success = False
                    termination_reason = "repeated_failure"
                    final_response_text = (
                        f"Agent halted: Repeated failure threshold exceeded for tool call '{tool_call.tool_name}'. "
                        "Same action failed 3+ times without progress."
                    )
                    break

                if stop_on_file_write and file_write_tools_only and all_tools_succeeded:
                    success = True
                    termination_reason = "completed"
                    final_response_text = "Target file written successfully."
                    self.messages.append(
                        {
                            "role": "assistant",
                            "content": final_response_text,
                        }
                    )
                    break

                # Continue to next iteration so LLM can inspect tool output
                continue

            else:
                # Step D: No tool calls emitted -> Model completed its task
                logger.info(
                    "[Iter %d] Model completed task without additional tool calls.",
                    current_iteration,
                )
                final_response_text = llm_response.content or "Task completed."

                self.messages.append({"role": "assistant", "content": final_response_text})

                # Verify if any executions occurred and whether the last execution passed
                if execution_history:
                    last_exec = execution_history[-1]
                    success = bool(last_exec.get("success", False))
                    termination_reason = "completed" if success else "unresolved_execution_failure"
                else:
                    success = True
                    termination_reason = "completed"

                if self.state:
                    self.state.completed = True
                    self.state.success = success
                break

        if not success and termination_reason == "max_iterations_reached":
            logger.warning(
                "Agent stopped: Reached limit of %d iterations without full completion.", limit
            )
            final_response_text = (
                f"Agent reached the maximum iteration limit ({limit}) without concluding. "
                f"Correction attempts made: {correction_attempts}. "
                "Review the action history and tool execution logs for partial progress."
            )

        logger.info(
            "Task finished. Reason: %s. Iterations: %d. Correction Attempts: %d. Total tokens: %d",
            termination_reason,
            current_iteration,
            correction_attempts,
            total_tokens,
        )

        return AgentResult(
            task=task,
            success=success,
            final_response=final_response_text,
            iterations=current_iteration,
            max_iterations=limit,
            termination_reason=termination_reason,
            correction_attempts=correction_attempts,
            total_prompt_tokens=total_prompt_tokens,
            total_completion_tokens=total_completion_tokens,
            total_tokens=total_tokens,
            plan=self.state.get_plan() if self.state else [],
            execution_history=execution_history,
            action_history=action_history,
            messages=self.messages,
        )


def run_agent(
    task: str,
    config: Config | None = None,
    registry: ToolRegistry | None = None,
    llm_client: GroqClient | None = None,
    max_iterations: int | None = None,
    auto_approve: bool = True,
) -> AgentResult:
    """
    Convenience function to initialize and run the CodeMate AI agent.
    """
    agent = CodeMateAgent(
        config=config, registry=registry, llm_client=llm_client, auto_approve=auto_approve
    )
    return agent.run(task=task, max_iterations=max_iterations)
