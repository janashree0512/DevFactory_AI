"""
CodeMate AI - Groq LLM Gateway Client (agent/llm_client.py)
===========================================================

Robust client for Groq API using tool-calling models (defaults to DEFAULT_MODEL).
Supports multi-turn conversation history, robust error and rate limit handling,
structured tool-call schema formatting, and secure credential handling.

Key Features:
- Secure: Never logs or exposes GROQ_API_KEY.
- Resilient: Explicitly handles AuthenticationError, RateLimitError, APIConnectionError, model_not_found.
- Observable: Structured logging for token usage, latency, and tool calls.
- Flexible: Configurable model (defaults to DEFAULT_MODEL).
"""

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from groq import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    BadRequestError,
    Groq,
    GroqError,
    InternalServerError,
    RateLimitError,
)

from config import Config, ConfigurationError, load_config
from tools.tool_registry import ToolRegistry

# Configure module-level logger
logger = logging.getLogger("CodeMateAI.LLMClient")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [LLMClient]: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


class LLMClientError(Exception):
    """Base exception for LLM client failures."""
    pass


class LLMAuthenticationError(LLMClientError):
    """Raised when the Groq API key is invalid or unauthorized."""
    pass


class LLMRateLimitError(LLMClientError):
    """Raised when Groq API rate limits (TPM / RPM) are exceeded."""
    pass


class LLMConnectionError(LLMClientError):
    """Raised when network connectivity to Groq fails."""
    pass


@dataclass
class ToolCallRequest:
    """Represents a structured tool invocation requested by the model."""
    id: str
    tool_name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    """Normalized response container from Groq LLM completions."""
    content: str | None
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    finish_reason: str = "stop"
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    @property
    def has_tool_calls(self) -> bool:
        """True if the model chose to invoke one or more tools."""
        return len(self.tool_calls) > 0


class GroqClient:
    """
    Reusable Groq API Client for CodeMate AI.
    """

    def __init__(self, config: Config | None = None):
        self.config = config or load_config(strict_api_key=False)
        self.model_name = self.config.model_name
        self._client: Groq | None = None

    def get_client(self) -> Groq:
        """
        Lazily initializes the Groq client instance.
        Validates API key existence before connecting.
        """
        if self._client is None:
            # Check and validate API key
            try:
                self.config.validate_api_key()
            except ConfigurationError as exc:
                logger.error("Groq API key validation failed.")
                raise LLMAuthenticationError(str(exc)) from exc

            # Initialize Groq SDK client
            self._client = Groq(api_key=self.config.groq_api_key)
            logger.info("Groq client initialized with model: %s", self.model_name)

        return self._client

    def format_tool_schema(self, tool_registry: ToolRegistry) -> list[dict[str, Any]]:
        """
        Convert registered tools into standard JSON schemas for Groq tool-calling.
        Delegates directly to ToolRegistry.get_groq_schemas to avoid duplicate logic.
        """
        return tool_registry.get_groq_schemas()

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = 8192
    ) -> LLMResponse:
        """
        Send a conversation thread (with optional tools) to Groq.
        Retries up to 3 times with exponential back-off on rate-limit and
        network errors.  Malformed tool-call JSON is caught here and returned
        as a recoverable error message so the agent loop never crashes.
        """
        client = self.get_client()

        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
        }
        # Dynamic token budget guarding against on-demand 8,000 TPM limit:
        effective_max_tokens = max_tokens or 2048
        est_prompt_chars = sum(len(str(m.get("content") or "")) for m in messages)
        est_prompt_tokens = est_prompt_chars // 3
        if est_prompt_tokens + effective_max_tokens > 7200:
            effective_max_tokens = max(512, 7200 - est_prompt_tokens)
        payload["max_tokens"] = effective_max_tokens

        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        logger.info(
            "Sending chat request to Groq (%s) with %d message(s) and %d tool(s) (max_tokens=%d).",
            self.model_name,
            len(messages),
            len(tools) if tools else 0,
            effective_max_tokens
        )

        # ---- Retry loop (rate-limit / 5xx server / network errors) ----
        max_retries = 5
        for attempt in range(1, max_retries + 1):
            try:
                raw_response = client.chat.completions.create(**payload)
                break  # success
            except AuthenticationError as exc:
                logger.error("Groq Authentication Error: Invalid or expired API key.")
                raise LLMAuthenticationError(
                    "Invalid Groq API Key. Please verify GROQ_API_KEY in your .env file."
                ) from exc
            except (RateLimitError, InternalServerError) as exc:
                err_label = "Rate Limit" if isinstance(exc, RateLimitError) else "Internal Server Error (5xx)"
                logger.warning(
                    "Groq %s (attempt %d/%d): %s. Backing off…",
                    err_label, attempt, max_retries, exc
                )
                if attempt < max_retries:
                    time.sleep(2 ** attempt)   # 2 s, 4 s, then give up
                else:
                    if isinstance(exc, RateLimitError):
                        raise LLMRateLimitError(
                            "Groq API rate limit reached after 3 retries. Please wait before retrying."
                        ) from exc
                    else:
                        raise LLMClientError(
                            f"Groq API server error after 3 retries: {exc}"
                        ) from exc
            except APIConnectionError as exc:
                logger.warning(
                    "Groq API Connection Failed (attempt %d/%d): %s. Backing off…",
                    attempt, max_retries, exc
                )
                if attempt < max_retries:
                    time.sleep(2 ** attempt)
                else:
                    raise LLMConnectionError(
                        "Failed to connect to Groq API after 3 retries. Check your internet connection."
                    ) from exc
            except (BadRequestError, APIStatusError, GroqError) as exc:
                err_str = str(exc)
                # Handle rate_limit_exceeded (including HTTP 413 TPM quota spikes)
                if "rate_limit_exceeded" in err_str or getattr(exc, "status_code", None) == 429:
                    logger.warning("Groq Rate Limit TPM/RPM (attempt %d/%d): %s. Backing off…", attempt, max_retries, exc)
                    if attempt < max_retries:
                        import re
                        m = re.search(r"try again in ([\d\.]+)s", err_str, re.IGNORECASE)
                        wait_sec = float(m.group(1)) + 2.0 if m else max(45.0, 30.0 * attempt)
                        time.sleep(wait_sec)
                        continue
                    else:
                        raise LLMRateLimitError(f"Groq API rate limit exceeded after {max_retries} retries: {exc}") from exc

                # Retry other 5xx server errors with same backoff
                if getattr(exc, "status_code", None) and exc.status_code >= 500:
                    logger.warning(
                        "Groq API Server Error %d (attempt %d/%d): %s. Backing off…",
                        exc.status_code, attempt, max_retries, exc
                    )
                    if attempt < max_retries:
                        time.sleep(2 ** attempt)
                        continue
                    else:
                        raise LLMClientError(
                            f"Groq API server error {exc.status_code} after 3 retries: {exc}"
                        ) from exc

                err_str = str(exc)
                if getattr(exc, "status_code", None) == 404 or "model_not_found" in err_str:
                    available = []
                    try:
                        available = [
                            m.id for m in client.models.list().data
                            if not any(x in m.id for x in ["whisper", "guard", "orpheus"])
                        ]
                    except Exception:
                        pass
                    avail_str = ", ".join(available) if available else "none found"
                    msg = f"Model '{self.model_name}' is not available for your Groq key. Available: {avail_str}"
                    logger.error(msg)
                    raise LLMClientError(msg) from exc
                logger.error("Groq API Error: %s", exc)
                raise LLMClientError(f"Groq API error occurred: {exc}") from exc

        # Parse assistant choice
        choice = raw_response.choices[0]
        assistant_message = choice.message
        finish_reason = choice.finish_reason or "stop"

        # Parse tool calls if present
        parsed_tool_calls: list[ToolCallRequest] = []
        if assistant_message.tool_calls:
            for tc in assistant_message.tool_calls:
                call_id = tc.id
                func_name = tc.function.name
                raw_args = tc.function.arguments

                try:
                    arguments_dict = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except json.JSONDecodeError as err:
                    logger.warning("Failed to parse tool call arguments as JSON: %s (error: %s)", raw_args, err)
                    arguments_dict = {"__error__": "malformed_json", "raw": raw_args, "error_detail": str(err)}

                parsed_tool_calls.append(
                    ToolCallRequest(
                        id=call_id,
                        tool_name=func_name,
                        arguments=arguments_dict
                    )
                )

        # Extract token usage metrics
        usage = raw_response.usage
        prompt_tokens = usage.prompt_tokens if usage else 0
        completion_tokens = usage.completion_tokens if usage else 0
        total_tokens = usage.total_tokens if usage else 0

        logger.info(
            "Response received. Tokens: prompt=%d, completion=%d, total=%d. Finish: %s. Tool calls: %d",
            prompt_tokens,
            completion_tokens,
            total_tokens,
            finish_reason,
            len(parsed_tool_calls)
        )

        # Keep content as None or "" when model returns tool calls; do not replace with "(no response)"
        if parsed_tool_calls:
            final_content = assistant_message.content
        else:
            final_content = assistant_message.content if assistant_message.content else "(no response)"

        return LLMResponse(
            content=final_content,
            tool_calls=parsed_tool_calls,
            finish_reason=finish_reason,
            model=raw_response.model or self.model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens
        )

    def ask(self, prompt: str, system_prompt: str | None = None, temperature: float = 0.2) -> str:
        """
        Convenience method to query the LLM with a single prompt and return text.

        Args:
            prompt: User question or instruction.
            system_prompt: Optional system role instruction.
            temperature: Sampling temperature.

        Returns:
            str: Model response text.
        """
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = self.chat(messages=messages, tools=None, temperature=temperature)
        return response.content or ""
