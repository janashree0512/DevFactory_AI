"""
devfactory/observability/redaction.py
=====================================

Secret and credential redaction utilities for DevFactory logs and reports.
Protects against accidental leakage of API keys, tokens, passwords, and private credentials.
"""

import re
from typing import Any

REDACTED_PLACEHOLDER = "[REDACTED_SECRET]"

# Sensitive key names (case-insensitive substring or match)
SENSITIVE_KEYS = {
    "api_key",
    "apikey",
    "groq_api_key",
    "openai_api_key",
    "anthropic_api_key",
    "secret",
    "client_secret",
    "password",
    "token",
    "access_token",
    "auth_token",
    "bearer",
    "private_key",
}

# Numeric LLM token-usage metric keys that must never be masked as secrets
TOKEN_METRIC_KEYS = {
    "tokens",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "total_prompt_tokens",
    "total_completion_tokens",
    "max_tokens",
    "global_max_tokens",
}

# Regex patterns for well-known key formats and assignment shapes
SECRET_PATTERNS = [
    # Groq API keys (gsk_...)
    (re.compile(r"gsk_[a-zA-Z0-9_\-]{16,}", re.IGNORECASE), REDACTED_PLACEHOLDER),
    # OpenAI API keys (sk-...)
    (re.compile(r"sk-[a-zA-Z0-9_\-]{20,}", re.IGNORECASE), REDACTED_PLACEHOLDER),
    # Anthropic API keys (sk-ant-...)
    (re.compile(r"sk-ant-[a-zA-Z0-9_\-]{20,}", re.IGNORECASE), REDACTED_PLACEHOLDER),
    # Bearer tokens: "Bearer <token>"
    (
        re.compile(r"(?i)\b(bearer\s+)[a-zA-Z0-9_\-\.]{8,}\b"),
        rf"\g<1>{REDACTED_PLACEHOLDER}"
    ),
    # Key-value assignments like api_key = "..." or "secret": "..." or password='...'
    (
        re.compile(
            r'(?i)([\'"]?\b(?:api[_-]?key|secret|password|token|auth[_-]?token|access[_-]?token)\b[\'"]?\s*[:=]\s*)([\'"][^\'"\r\n]{4,}[\'"]|[a-zA-Z0-9_\-]{8,})'
        ),
        rf'\g<1>"{REDACTED_PLACEHOLDER}"'
    ),
]


def redact_secrets(text: str) -> str:
    """
    Scan string text and replace any detected API keys, passwords, or tokens
    with [REDACTED_SECRET].
    """
    if not isinstance(text, str):
        text = str(text)

    result = text
    for pattern, replacement in SECRET_PATTERNS:
        result = pattern.sub(replacement, result)

    return result


def sanitize_data(data: Any) -> Any:
    """
    Recursively redact secrets in dicts, lists, and primitives.
    """
    if isinstance(data, dict):
        cleaned: dict[str, Any] = {}
        for k, v in data.items():
            key_lower = str(k).lower().strip()
            if key_lower in TOKEN_METRIC_KEYS:
                if isinstance(v, int) and not isinstance(v, bool):
                    cleaned[k] = v
                elif isinstance(v, (list, tuple, dict)):
                    cleaned[k] = sanitize_data(v)
                else:
                    cleaned[k] = REDACTED_PLACEHOLDER
            elif any(s in key_lower for s in SENSITIVE_KEYS):
                cleaned[k] = REDACTED_PLACEHOLDER
            else:
                cleaned[k] = sanitize_data(v)
        return cleaned

    if isinstance(data, list):
        return [sanitize_data(item) for item in data]

    if isinstance(data, tuple):
        return tuple(sanitize_data(item) for item in data)

    if isinstance(data, str):
        return redact_secrets(data)

    return data
