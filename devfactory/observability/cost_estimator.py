"""
devfactory/observability/cost_estimator.py
==========================================

Benchmark-backed token cost estimator and Groq rate-limit quota warning helper.
Reads completed DevFactory runs in benchmarks/eval_results.json so pre-launch
estimates are strictly grounded in observed benchmark telemetry.
"""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from config import PROJECT_ROOT, SMALL_MODEL, get_stage_model_map

DEFAULT_EVAL_RESULTS_PATH: Path = PROJECT_ROOT / "benchmarks" / "eval_results.json"


def _to_int(val: Any) -> int | None:
    """Safely convert header values (int/str) to non-negative int."""
    if val is None or isinstance(val, bool):
        return None
    try:
        parsed = int(float(str(val).strip()))
        return parsed if parsed >= 0 else None
    except (TypeError, ValueError):
        return None


def extract_rate_limit_info(headers_or_info: Mapping[str, Any] | None) -> dict[str, Any]:
    """Normalize Groq rate-limit headers or pre-parsed quota info into canonical keys."""
    if not headers_or_info or not isinstance(headers_or_info, Mapping):
        return {}

    lower_map = {str(k).lower(): v for k, v in headers_or_info.items()}

    # Accept either pre-parsed dict keys or raw HTTP x-ratelimit-* headers
    rem_tokens = (
        _to_int(lower_map.get("remaining_tokens"))
        or _to_int(lower_map.get("x-ratelimit-remaining-tokens-day"))
        or _to_int(lower_map.get("x-ratelimit-remaining-tpd"))
        or _to_int(lower_map.get("x-ratelimit-remaining-tokens"))
    )
    if (
        rem_tokens is None
        and "remaining_tokens" in lower_map
        and _to_int(lower_map.get("remaining_tokens")) == 0
    ):
        rem_tokens = 0
    for key in (
        "x-ratelimit-remaining-tokens-day",
        "x-ratelimit-remaining-tpd",
        "x-ratelimit-remaining-tokens",
    ):
        if key in lower_map and _to_int(lower_map.get(key)) == 0:
            rem_tokens = 0
            break

    lim_tokens = (
        _to_int(lower_map.get("limit_tokens"))
        or _to_int(lower_map.get("x-ratelimit-limit-tokens-day"))
        or _to_int(lower_map.get("x-ratelimit-limit-tokens"))
    )
    rem_reqs = _to_int(lower_map.get("remaining_requests")) or _to_int(
        lower_map.get("x-ratelimit-remaining-requests")
    )
    lim_reqs = _to_int(lower_map.get("limit_requests")) or _to_int(
        lower_map.get("x-ratelimit-limit-requests")
    )
    reset_tokens = lower_map.get("reset_tokens") or lower_map.get("x-ratelimit-reset-tokens")

    has_explicit_day_header = any(
        k in lower_map
        for k in (
            "x-ratelimit-remaining-tokens-day",
            "x-ratelimit-remaining-tpd",
            "x-ratelimit-limit-tokens-day",
        )
    )
    info: dict[str, Any] = {}
    if rem_tokens is not None:
        info["remaining_tokens"] = rem_tokens
    if lim_tokens is not None:
        info["limit_tokens"] = lim_tokens
    if has_explicit_day_header:
        info["is_daily_limit"] = True
    if rem_reqs is not None:
        info["remaining_requests"] = rem_reqs
    if lim_reqs is not None:
        info["limit_requests"] = lim_reqs
    if reset_tokens is not None:
        info["reset_tokens"] = str(reset_tokens)
    return info


def estimate_runs_token_stats(runs_dir: Path | str | None = None) -> dict[str, Any]:
    """
    Compute min/median/max token counts from runs/*/state.json where status == 'completed'
    and at least one stage has agent_invoked == True.
    """
    import statistics

    target_dir = Path(runs_dir) if runs_dir is not None else (PROJECT_ROOT / "runs")
    observed: list[int] = []
    if target_dir.is_dir():
        for state_file in sorted(target_dir.glob("*/state.json")):
            try:
                data = json.loads(state_file.read_text(encoding="utf-8"))
                if str(data.get("status", "")).lower() != "completed":
                    continue
                stages = data.get("stages", {})
                if not isinstance(stages, dict):
                    continue
                has_agent = any(
                    isinstance(stg, dict) and stg.get("agent_invoked") is True
                    for stg in stages.values()
                )
                if not has_agent:
                    continue
                toks = _to_int(data.get("total_tokens")) or 0
                if toks > 0:
                    observed.append(toks)
            except Exception:
                continue

    if not observed:
        return {
            "count": 0,
            "min_tokens": 0,
            "median_tokens": 0,
            "max_tokens": 0,
            "summary": "no measured runs yet",
        }

    return {
        "count": len(observed),
        "min_tokens": min(observed),
        "median_tokens": int(round(statistics.median(observed))),
        "max_tokens": max(observed),
        "summary": f"based on {len(observed)} measured runs",
    }


def estimate_run_token_range(
    eval_path: Path | str | None = None,
    *,
    stage_routing_enabled: bool = True,
    stage_models: dict[str, str] | None = None,
) -> dict[str, Any]:
    """
    Compute an estimated total (and per-model) token cost range directly from
    completed DevFactory runs in benchmarks/eval_results.json.
    """
    target_path = Path(eval_path) if eval_path is not None else DEFAULT_EVAL_RESULTS_PATH
    observed: list[int] = []
    benchmark_ideas: list[str] = []

    if target_path.exists():
        try:
            entries = json.loads(target_path.read_text(encoding="utf-8"))
            if isinstance(entries, list):
                for row in entries:
                    if not isinstance(row, dict):
                        continue
                    toks = _to_int(row.get("tokens")) or 0
                    sys_name = str(row.get("system", ""))
                    status = str(row.get("status", "")).lower()
                    if (
                        toks > 0
                        and ("devfactory" in sys_name.lower() or "system b" in sys_name.lower())
                        and status == "completed"
                    ):
                        observed.append(toks)
                        if row.get("idea_name"):
                            benchmark_ideas.append(str(row["idea_name"]))
        except Exception:
            pass

    effective_map = stage_models or get_stage_model_map(use_stage_routing=stage_routing_enabled)
    small_stages = sum(1 for mdl in effective_map.values() if mdl == SMALL_MODEL)
    total_stages = max(1, len(effective_map))
    small_share = round(small_stages / total_stages, 2)
    strong_share = round(1.0 - small_share, 2)

    if not observed:
        return {
            "has_benchmark": False,
            "benchmark_count": 0,
            "benchmark_tokens": None,
            "benchmark_ideas": [],
            "low": 0,
            "high": 0,
            "strong_model_low": 0,
            "strong_model_high": 0,
            "small_model_low": 0,
            "small_model_high": 0,
            "stage_routing_enabled": stage_routing_enabled,
            "source": str(target_path.name),
        }

    min_obs = min(observed)
    max_obs = max(observed)
    baseline = round(sum(observed) / len(observed))

    # Ground low-to-high band in the observed completed DevFactory benchmark baseline
    # (low accounts for smaller-scope ideas than the high-complexity reference; high adds 15% headroom)
    low = int(round(min_obs * 0.60))
    high = int(round(max_obs * 1.15))

    return {
        "has_benchmark": True,
        "benchmark_count": len(observed),
        "benchmark_tokens": baseline,
        "benchmark_ideas": benchmark_ideas,
        "low": low,
        "high": high,
        "strong_model_low": int(round(low * strong_share)),
        "strong_model_high": int(round(high * strong_share)),
        "small_model_low": int(round(low * small_share)),
        "small_model_high": int(round(high * small_share)),
        "stage_routing_enabled": stage_routing_enabled,
        "source": str(target_path),
    }


def evaluate_quota_warning(
    estimate: Mapping[str, Any],
    headers_or_info: Mapping[str, Any] | None,
) -> str | None:
    """
    Warn before launching when Groq's reported remaining token quota is lower
    than the benchmark-estimated token range.
    """
    if not estimate or not estimate.get("has_benchmark"):
        return None
    info = extract_rate_limit_info(headers_or_info)
    remaining = info.get("remaining_tokens")
    limit_tokens = info.get("limit_tokens")
    if remaining is None:
        return None

    low = int(estimate.get("low", 0) or 0)
    high = int(estimate.get("high", 0) or 0)
    if low <= 0 and high <= 0:
        return None

    # Groq's x-ratelimit-limit-tokens header is a per-minute TPM cap (e.g. 8,000),
    # not daily TPD. Do not treat a healthy TPM bucket smaller than the full run as exhausted daily quota.
    if limit_tokens is not None and not info.get("is_daily_limit") and limit_tokens < low:
        return None

    if remaining < low:
        return (
            f"Remaining Groq token quota ({remaining:,} tokens) is lower than the minimum "
            f"estimated run cost ({low:,}–{high:,} tokens). The run is likely to hit quota; "
            f"consider enabling stage routing or waiting for quota reset."
        )
    if remaining < high:
        return (
            f"Remaining Groq token quota ({remaining:,} tokens) is lower than the upper "
            f"estimated run cost ({low:,}–{high:,} tokens)."
        )
    return None
