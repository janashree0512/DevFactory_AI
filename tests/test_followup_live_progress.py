"""Tests for rate-limit on_wait, bounded wait cap, measured token estimator, idea sanitising, and banners."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from agent.llm_client import GroqClient, LLMRateLimitTimeoutError
from config import load_config
from devfactory.observability.cost_estimator import estimate_runs_token_stats
from devfactory.ui.app import format_run_banner, sanitize_idea


def test_on_wait_called_before_sleep() -> None:
    cfg = load_config(strict_api_key=False)
    calls: list[tuple[str, float, int, str, str]] = []

    def _on_wait(secs: float, attempt: int, reason: str, model: str) -> None:
        calls.append(("on_wait", secs, attempt, reason, model))

    client = GroqClient(cfg, on_wait=_on_wait, max_wait_seconds=300.0)

    def _fake_sleep(secs: float) -> None:
        calls.append(("sleep", secs, 0, "", ""))

    with patch("agent.llm_client.time.sleep", side_effect=_fake_sleep):
        total = client._sleep_with_cap(12.0, 0.0, 1, "Rate Limit (TPM/RPM)", "openai/gpt-oss-120b")

    assert total == 12.0
    assert [c[0] for c in calls] == ["on_wait", "sleep"]
    assert calls[0][1:] == (12.0, 1, "Rate Limit (TPM/RPM)", "openai/gpt-oss-120b")


def test_wait_cap_raises_timeout_error_with_retry_after() -> None:
    cfg = load_config(strict_api_key=False)
    client = GroqClient(cfg, max_wait_seconds=30.0)

    with patch("agent.llm_client.time.sleep") as mock_sleep:
        with pytest.raises(LLMRateLimitTimeoutError) as exc_info:
            client._sleep_with_cap(
                45.0, 0.0, 1, "Rate Limit (TPM/RPM)", "openai/gpt-oss-120b", retry_after_hint="45s"
            )
    mock_sleep.assert_not_called()
    assert exc_info.value.retry_after == "45s"
    assert "45s" in str(exc_info.value)


def test_estimate_runs_token_stats_zero_and_multiple(tmp_path: Path) -> None:
    empty_stats = estimate_runs_token_stats(tmp_path)
    assert empty_stats["count"] == 0
    assert empty_stats["summary"] == "no measured runs yet"

    for idx, (status, invoked, toks) in enumerate(
        [
            ("completed", True, 10000),
            ("completed", True, 20000),
            ("completed", True, 60000),
            ("completed", False, 99999),  # ignored: no agent_invoked
            ("failed", True, 50000),  # ignored: not completed
        ]
    ):
        rdir = tmp_path / f"run_{idx}"
        rdir.mkdir()
        (rdir / "state.json").write_text(
            json.dumps(
                {
                    "status": status,
                    "total_tokens": toks,
                    "stages": {"requirements": {"agent_invoked": invoked}},
                }
            ),
            encoding="utf-8",
        )

    stats = estimate_runs_token_stats(tmp_path)
    assert stats["count"] == 3
    assert stats["min_tokens"] == 10000
    assert stats["median_tokens"] == 20000
    assert stats["max_tokens"] == 60000
    assert stats["summary"] == "based on 3 measured runs"


def test_sanitize_idea_strips_whitespace_and_stray_quotes() -> None:
    assert sanitize_idea('  "Build a habit tracker"  ') == "Build a habit tracker"
    assert sanitize_idea("  'Build a CLI' ") == "Build a CLI"
    assert sanitize_idea('Build a habit tracker" ') == "Build a habit tracker"


def test_format_run_banner_states_and_rate_limit_wait() -> None:
    lvl, msg = format_run_banner(
        {"status": "in_progress", "is_locked": True, "current_stage": "development"},
        events=[
            {
                "event_type": "rate_limit_wait",
                "details": {"seconds": 42, "attempt": 2, "max_attempts": 3},
            }
        ],
    )
    assert lvl == "info"
    assert "RUNNING (live)" in msg
    assert "Waiting for Groq rate limit: 42 s left (attempt 2/3)" in msg

    assert format_run_banner({"status": "interrupted", "is_locked": False, "current_stage": "design"})[0] == "warning"
    assert "INTERRUPTED" in format_run_banner({"status": "interrupted", "is_locked": False, "current_stage": "design"})[1]
    assert "PAUSED (quota)" in format_run_banner({"status": "paused_quota", "stop_reason": "retry_after=10m"})[1]
    assert "FAILED" in format_run_banner({"status": "failed", "stop_reason": "boom"})[1]
    assert "CANCELLED" in format_run_banner({"status": "cancelled", "stop_reason": "user"})[1]
