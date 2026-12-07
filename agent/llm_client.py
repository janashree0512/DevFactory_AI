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
import re
import time
from collections.abc import Mapping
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
from devfactory.observability.cost_estimator import extract_rate_limit_info
from devfactory.observability.redaction import redact_secrets
from tools.tool_registry import ToolRegistry

# Configure module-level logger
logger = logging.getLogger("CodeMateAI.LLMClient")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [LLMClient]: %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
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


class LLMRateLimitTimeoutError(LLMRateLimitError):
    """Raised when cumulative rate-limit wait exceeds max_rate_limit_wait_seconds."""

    def __init__(self, message: str, *, retry_after: str | None = None) -> None:
        super().__init__(redact_secrets(message))
        self.retry_after = redact_secrets(retry_after) if retry_after else None


class DailyQuotaExceededError(LLMRateLimitError):
    """Raised when Groq daily token-per-day (TPD) quota is exhausted (non-retriable)."""

    def __init__(
        self,
        message: str,
        *,
        limit: int | None = None,
        used: int | None = None,
        requested: int | None = None,
        retry_after: str | None = None,
        model: str | None = None,
    ) -> None:
        super().__init__(redact_secrets(message))
        self.limit = limit
        self.used = used
        self.requested = requested
        self.retry_after = redact_secrets(retry_after) if retry_after else None
        self.model = model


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


def _parse_rate_limit_wait_seconds(err_str: str) -> float | None:
    """Parse 'Please try again in XmYs' or 'Xs' from a Groq rate-limit message."""
    m_min = re.search(r"try again in\s+(\d+)m([\d\.]+)s", err_str, re.IGNORECASE)
    if m_min:
        return int(m_min.group(1)) * 60.0 + float(m_min.group(2))
    m_sec = re.search(r"try again in\s+([\d\.]+)s", err_str, re.IGNORECASE)
    if m_sec:
        return float(m_sec.group(1))
    return None


def _parse_tpd_quota_error(err_str: str) -> dict[str, Any] | None:
    """Detect a Groq daily tokens-per-day (TPD) 429 error and parse quota fields."""
    lowered = err_str.lower()
    if "tokens per day" not in lowered and "(tpd)" not in lowered:
        return None
    limit_m = re.search(r"\bLimit\s+(\d+)", err_str, re.IGNORECASE)
    used_m = re.search(r"\bUsed\s+(\d+)", err_str, re.IGNORECASE)
    req_m = re.search(r"\bRequested\s+(\d+)", err_str, re.IGNORECASE)
    retry_m = re.search(
        r"try again in\s+((?:\d+(?:\.\d+)?\s*(?:h|hr|hrs|hour|hours|m|min|mins|minute|minutes|s|sec|secs|second|seconds))+)",
        err_str,
        re.IGNORECASE,
    )
    return {
        "limit": int(limit_m.group(1)) if limit_m else None,
        "used": int(used_m.group(1)) if used_m else None,
        "requested": int(req_m.group(1)) if req_m else None,
        "retry_after": retry_m.group(1).strip() if retry_m else None,
    }


class GroqClient:
    """
    Reusable Groq API Client for CodeMate AI.
    """

    def __init__(
        self,
        config: Config | None = None,
        *,
        on_wait: Any | None = None,
        max_wait_seconds: float | None = None,
    ):
        self.config = config or load_config(strict_api_key=False)
        self.model_name = self.config.model_name
        self._client: Groq | None = None
        self.last_rate_limit: dict[str, Any] = {}
        self._exhausted_tpd_models: dict[str, DailyQuotaExceededError] = {}
        self.on_wait = on_wait
        cfg_cap = getattr(self.config, "max_rate_limit_wait_seconds", 300)
        self.max_wait_seconds = float(
            max_wait_seconds if max_wait_seconds is not None else cfg_cap
        )

    def _sleep_with_cap(
        self,
        sleep_sec: float,
        total_waited: float,
        attempt: int,
        reason: str,
        model: str,
        retry_after_hint: str | None = None,
    ) -> float:
        """Invoke on_wait before sleeping; raise LLMRateLimitTimeoutError if cap exceeded."""
        if total_waited + sleep_sec > self.max_wait_seconds:
            hint = retry_after_hint or f"{int(round(sleep_sec))}s"
            raise LLMRateLimitTimeoutError(
                f"Rate limit wait cap ({self.max_wait_seconds:.0f}s) exceeded; retry after {hint}.",
                retry_after=hint,
            )
        if self.on_wait is not None:
            try:
                self.on_wait(sleep_sec, attempt, reason, model)
            except Exception:
                pass
        time.sleep(sleep_sec)
        return total_waited + sleep_sec

    def _capture_headers_from_obj(self, obj: Any, err_str: str = "") -> dict[str, Any]:
        """Extract and store Groq rate-limit headers or TPD remaining count if present."""
        headers: Mapping[str, Any] | None = None
        for candidate in (
            getattr(obj, "headers", None),
            getattr(getattr(obj, "response", None), "headers", None),
            getattr(getattr(obj, "http_response", None), "headers", None),
        ):
            if isinstance(candidate, Mapping):
                headers = candidate
                break

        info = extract_rate_limit_info(headers)
        if "remaining_tokens" not in info and err_str:
            tpd_info = _parse_tpd_quota_error(err_str)
            if tpd_info and tpd_info.get("limit") is not None and tpd_info.get("used") is not None:
                info["limit_tokens"] = int(tpd_info["limit"])
                info["remaining_tokens"] = max(0, int(tpd_info["limit"]) - int(tpd_info["used"]))
        if info:
            self.last_rate_limit = info
        return info

    def fetch_rate_limit_headers(self, model_name: str | None = None) -> dict[str, Any]:
        """
        Query Groq with a minimal 1-token request to inspect current rate-limit headers
        without throwing on quota errors. Returns normalized header metrics.
        """
        target_model = model_name or self.model_name
        try:
            client = self.get_client()
            raw_resp = client.chat.completions.with_raw_response.create(
                model=target_model,
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=1,
                temperature=0.0,
            )
            return self._capture_headers_from_obj(raw_resp)
        except (RateLimitError, APIStatusError) as exc:
            return self._capture_headers_from_obj(exc, redact_secrets(str(exc)))
        except Exception:
            return dict(self.last_rate_limit)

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
        max_tokens: int | None = 8192,
    ) -> LLMResponse:
        """
        Send a conversation thread (with optional tools) to Groq.
        Retries up to 3 times with exponential back-off on rate-limit and
        network errors.  Malformed tool-call JSON is caught here and returned
        as a recoverable error message so the agent loop never crashes.
        """
        if self.model_name in self._exhausted_tpd_models:
            raise self._exhausted_tpd_models[self.model_name]

        client = self.get_client()

        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
        }
        # Dynamic token budget guarding against on-demand 8,000 TPM / OTPM limits:
        # Cap per-turn completion budget so Groq admission checks don't reject normal tool turns.
        model_cap = 2048 if "qwen" in str(self.model_name).lower() else 3072
        effective_max_tokens = min(max_tokens or model_cap, model_cap)
        est_prompt_chars = len(json.dumps(messages, default=str)) + len(
            json.dumps(tools or [], default=str)
        )
        est_prompt_tokens = est_prompt_chars // 4
        if est_prompt_tokens + effective_max_tokens > 6800:
            effective_max_tokens = max(768, 6800 - est_prompt_tokens)
        payload["max_tokens"] = effective_max_tokens

        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        logger.info(
            "Sending chat request to Groq (%s) with %d message(s) and %d tool(s) (max_tokens=%d).",
            self.model_name,
            len(messages),
            len(tools) if tools else 0,
            effective_max_tokens,
        )

        # ---- Retry loop (rate-limit / 5xx server / network errors) ----
        max_retries = 5
        total_waited = 0.0
        target_model = str(payload.get("model", self.model_name))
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
                err_str = redact_secrets(str(exc))
                self._capture_headers_from_obj(exc, err_str)
                if isinstance(exc, RateLimitError):
                    tpd_info = _parse_tpd_quota_error(err_str)
                    if tpd_info is not None:
                        logger.error(
                            "Groq Daily Token Quota (TPD) exceeded for %s (limit=%s, used=%s, requested=%s, retry_after=%s). Not retrying.",
                            self.model_name,
                            tpd_info["limit"],
                            tpd_info["used"],
                            tpd_info["requested"],
                            tpd_info["retry_after"],
                        )
                        tpd_exc = DailyQuotaExceededError(
                            f"Groq daily token quota (TPD) reached for {self.model_name}: {err_str[:280]}",
                            limit=tpd_info["limit"],
                            used=tpd_info["used"],
                            requested=tpd_info["requested"],
                            retry_after=tpd_info["retry_after"],
                            model=self.model_name,
                        )
                        self._exhausted_tpd_models[self.model_name] = tpd_exc
                        raise tpd_exc from exc

                err_label = (
                    "Rate Limit (TPM/RPM)"
                    if isinstance(exc, RateLimitError)
                    else "Internal Server Error (5xx)"
                )
                logger.warning(
                    "Groq %s (attempt %d/%d): %s. Backing off…",
                    err_label,
                    attempt,
                    max_retries,
                    err_str,
                )
                if isinstance(exc, RateLimitError) and (
                    "output tokens per minute" in err_str.lower() or "(otpm)" in err_str.lower()
                ):
                    payload["max_tokens"] = max(512, int(payload.get("max_tokens", 1024)) // 2)
                wait_hint = _parse_rate_limit_wait_seconds(err_str)
                if attempt < max_retries:
                    sleep_sec = (
                        min(wait_hint + 2.0, 92.0)
                        if (isinstance(exc, RateLimitError) and wait_hint is not None)
                        else (2**attempt)
                    )
                    hint_str = f"{int(round(wait_hint))}s" if wait_hint is not None else None
                    total_waited = self._sleep_with_cap(
                        sleep_sec,
                        total_waited,
                        attempt,
                        err_label,
                        target_model,
                        retry_after_hint=hint_str,
                    )
                else:
                    if isinstance(exc, RateLimitError):
                        detail = f" ({err_str[:200]})" if err_str else ""
                        raise LLMRateLimitError(
                            f"Groq API rate limit reached after {max_retries} retries. Please wait before retrying.{detail}"
                        ) from exc
                    else:
                        raise LLMClientError(
                            f"Groq API server error after 3 retries: {err_str}"
                        ) from exc
            except APIConnectionError as exc:
                logger.warning(
                    "Groq API Connection Failed (attempt %d/%d): %s. Backing off…",
                    attempt,
                    max_retries,
                    redact_secrets(str(exc)),
                )
                if attempt < max_retries:
                    total_waited = self._sleep_with_cap(
                        float(2**attempt),
                        total_waited,
                        attempt,
                        "Connection Error",
                        target_model,
                    )
                else:
                    raise LLMConnectionError(
                        "Failed to connect to Groq API after 3 retries. Check your internet connection."
                    ) from exc
            except (BadRequestError, APIStatusError, GroqError) as exc:
                err_str = redact_secrets(str(exc))
                # Handle rate_limit_exceeded (including HTTP 429 TPD or HTTP 413 TPM quota spikes)
                if "rate_limit_exceeded" in err_str or getattr(exc, "status_code", None) == 429:
                    tpd_info = _parse_tpd_quota_error(err_str)
                    if tpd_info is not None:
                        tpd_exc = DailyQuotaExceededError(
                            f"Groq daily token quota (TPD) reached for {self.model_name}: {err_str[:280]}",
                            limit=tpd_info["limit"],
                            used=tpd_info["used"],
                            requested=tpd_info["requested"],
                            retry_after=tpd_info["retry_after"],
                            model=self.model_name,
                        )
                        self._exhausted_tpd_models[self.model_name] = tpd_exc
                        raise tpd_exc from exc
                    logger.warning(
                        "Groq Rate Limit TPM/RPM (attempt %d/%d): %s. Backing off…",
                        attempt,
                        max_retries,
                        err_str,
                    )
                    if "output tokens per minute" in err_str.lower() or "(otpm)" in err_str.lower():
                        payload["max_tokens"] = max(512, int(payload.get("max_tokens", 1024)) // 2)
                    if attempt < max_retries:
                        m = re.search(r"try again in ([\d\.]+)s", err_str, re.IGNORECASE)
                        wait_sec = float(m.group(1)) + 2.0 if m else max(45.0, 30.0 * attempt)
                        time.sleep(wait_sec)
                        continue
                    else:
                        raise LLMRateLimitError(
                            f"Groq API rate limit exceeded after {max_retries} retries: {err_str}"
                        ) from exc

                # Retry other 5xx server errors with same backoff
                if getattr(exc, "status_code", None) and exc.status_code >= 500:
                    logger.warning(
                        "Groq API Server Error %d (attempt %d/%d): %s. Backing off…",
                        exc.status_code,
                        attempt,
                        max_retries,
                        err_str,
                    )
                    if attempt < max_retries:
                        time.sleep(2**attempt)
                        continue
                    else:
                        raise LLMClientError(
                            f"Groq API server error {exc.status_code} after 3 retries: {err_str}"
                        ) from exc

                # Recover cleanly from Groq 400 tool_use_failed (malformed or schema-mismatched tool calls)
                if getattr(exc, "status_code", None) == 400 and (
                    "tool_use_failed" in err_str
                    or "Tool call validation failed" in err_str
                    or "Failed to parse tool call arguments" in err_str
                ):
                    logger.warning(
                        "Groq tool_use_failed (400); returning recoverable tool error to agent loop."
                    )
                    m_name = re.search(r'"name"\s*:\s*"([^"]+)"', err_str) or re.search(
                        r"<function=([A-Za-z0-9_]+)>", err_str
                    )
                    failed_tool = m_name.group(1) if m_name else "create_file"
                    return LLMResponse(
                        content=None,
                        tool_calls=[
                            ToolCallRequest(
                                id=f"call_recover_{attempt}",
                                tool_name=failed_tool,
                                arguments={
                                    "__error__": "malformed_json",
                                    "raw": err_str[:600],
                                    "error_detail": err_str[:300],
                                },
                            )
                        ],
                        finish_reason="tool_calls",
                        model=self.model_name,
                        prompt_tokens=0,
                        completion_tokens=0,
                        total_tokens=0,
                    )

                if getattr(exc, "status_code", None) == 404 or "model_not_found" in err_str:
                    available = []
                    try:
                        available = [
                            m.id
                            for m in client.models.list().data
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
        self._capture_headers_from_obj(raw_response)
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
                    if not isinstance(arguments_dict, dict):
                        arguments_dict = {
                            "__error__": "malformed_json",
                            "raw": str(raw_args)[:600],
                            "error_detail": f"Expected JSON object for tool arguments, got {type(arguments_dict).__name__}.",
                        }
                except json.JSONDecodeError as err:
                    logger.warning(
                        "Failed to parse tool call arguments as JSON: %s (error: %s)", raw_args, err
                    )
                    arguments_dict = {
                        "__error__": "malformed_json",
                        "raw": raw_args,
                        "error_detail": str(err),
                    }

                parsed_tool_calls.append(
                    ToolCallRequest(id=call_id, tool_name=func_name, arguments=arguments_dict)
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
            len(parsed_tool_calls),
        )

        # Keep content as None or "" when model returns tool calls; do not replace with "(no response)"
        if parsed_tool_calls:
            final_content = assistant_message.content
        else:
            final_content = (
                assistant_message.content if assistant_message.content else "(no response)"
            )

        return LLMResponse(
            content=final_content,
            tool_calls=parsed_tool_calls,
            finish_reason=finish_reason,
            model=raw_response.model or self.model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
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
