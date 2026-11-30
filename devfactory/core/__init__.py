"""
devfactory/core - Vendored CodeMate AI Core.
Provides access to CodeMate's battle-tested ReAct loop, tool registry,
execution engine, file sandboxing, and LLM gateway without altering original logic.
"""

from agent.agent import AgentExecutionState, AgentResult, CodeMateAgent, ToolExecutionRecord
from agent.diagnostics import DiagnosticReport, parse_execution_error
from agent.llm_client import GroqClient, LLMClientError, LLMResponse, ToolCallRequest
from config import DEFAULT_MODEL, SUPPORTED_MODELS, Config, load_config
from tools.execution_tool import (
    build_sanitized_environment,
    check_python_script_safety,
    execute_python,
    run_shell,
    run_tests,
)
from tools.file_tools import (
    create_file,
    delete_file,
    edit_file,
    list_files,
    read_file,
    resolve_safe_path,
    search_files,
)
from tools.tool_registry import ToolDefinition, ToolRegistry, create_default_registry

__all__ = [
    "CodeMateAgent",
    "AgentResult",
    "AgentExecutionState",
    "ToolExecutionRecord",
    "GroqClient",
    "LLMResponse",
    "ToolCallRequest",
    "LLMClientError",
    "parse_execution_error",
    "DiagnosticReport",
    "ToolRegistry",
    "ToolDefinition",
    "create_default_registry",
    "create_file",
    "read_file",
    "edit_file",
    "delete_file",
    "list_files",
    "search_files",
    "resolve_safe_path",
    "execute_python",
    "run_shell",
    "run_tests",
    "check_python_script_safety",
    "build_sanitized_environment",
    "Config",
    "load_config",
    "DEFAULT_MODEL",
    "SUPPORTED_MODELS",
]
