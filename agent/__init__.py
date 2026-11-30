"""
Agent package for CodeMate AI.
Contains LLM client interface, prompt templates, diagnostics engine, and autonomous agent controller.
"""

from agent.agent import AgentResult, CodeMateAgent, ToolExecutionRecord, run_agent
from agent.diagnostics import DiagnosticReport, parse_execution_error
from agent.llm_client import (
    GroqClient,
    LLMAuthenticationError,
    LLMClientError,
    LLMConnectionError,
    LLMRateLimitError,
    LLMResponse,
    ToolCallRequest,
)
from agent.prompts import ERROR_CORRECTION_PROMPT, SYSTEM_PROMPT, TASK_PLANNING_TEMPLATE

__all__ = [
    "SYSTEM_PROMPT",
    "TASK_PLANNING_TEMPLATE",
    "ERROR_CORRECTION_PROMPT",
    "GroqClient",
    "LLMResponse",
    "ToolCallRequest",
    "LLMClientError",
    "LLMAuthenticationError",
    "LLMRateLimitError",
    "LLMConnectionError",
    "DiagnosticReport",
    "parse_execution_error",
    "CodeMateAgent",
    "run_agent",
    "AgentResult",
    "ToolExecutionRecord",
]
