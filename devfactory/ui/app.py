"""
devfactory/ui/app.py
====================

DevFactory AI - Agentic Software Factory Live Dashboard
Streamlit-based visual interface for monitoring multi-agent SDLC pipelines,
reviewing artifacts, inspecting real-time events, and managing quality gate approvals.
"""

import ast
import html
import inspect
import io
import json
import os
import signal
import subprocess
import sys
import time
import uuid
import warnings
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import Any, MutableMapping

import pandas as pd
import streamlit as st

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from agent.llm_client import GroqClient
from config import (
    DEFAULT_MODEL,
    SAFE_MODELS,
    STAGE_MODEL_ROUTING,
    ConfigurationError,
    load_config,
)
from devfactory.artifacts.store import ArtifactStore
from devfactory.artifacts.validators import (
    validate_design_manifest,
    validate_requirements_doc,
    validate_review_report,
    validate_test_report,
)
from devfactory.observability.cost_estimator import (
    estimate_runs_token_stats,
    evaluate_quota_warning,
)
from devfactory.observability.events import EventLogger
from devfactory.observability.metrics import RunMetrics, collect_run_metrics
from devfactory.observability.redaction import redact_secrets, sanitize_data
from devfactory.orchestrator.pipeline import (
    is_run_actively_locked,
    reconcile_interrupted_run,
)
from devfactory.orchestrator.state import STAGES, compute_validation_status
from devfactory.orchestrator.traceability import build_traceability_matrix

# ---------------------------------------------------------------------------
# Constants & Styling
# ---------------------------------------------------------------------------

# 7 canonical stage cards derived directly from STAGES constant (single source of truth)
_STAGE_UI_META = {
    "requirements": ("1. Requirements", "G1"),
    "design": ("2. Design", "G2"),
    "development": ("3. Development", "G3"),
    "testing": ("4. Testing", "G4"),
    "debugging": ("5. Debugging", "G4 loop"),
    "review": ("6. Review", "G5"),
    "documentation": ("7. Documentation", "G6"),
}
STAGES_ORDER = [(s, _STAGE_UI_META[s][0], _STAGE_UI_META[s][1]) for s in STAGES]

STATUS_COLORS = {
    "completed": "#28a745",
    "passed": "#28a745",
    "running": "#ffc107",
    "in_progress": "#ffc107",
    "failed": "#dc3545",
    "pending": "#6c757d",
    "skipped": "#17a2b8",
    "stopped_approval": "#fd7e14",
    "stopped_budget": "#e83e8c",
    "paused_quota": "#f59f00",
}


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------


def resolve_run_dir(base_dir: Path, run_id: str | None) -> Path | None:
    """Safely resolve base_dir / run_id inside base_dir, returning None if invalid or missing."""
    if not run_id or not str(run_id).strip():
        return None
    try:
        base_resolved = Path(base_dir).resolve()
        candidate = (base_resolved / str(run_id).strip()).resolve()
        candidate.relative_to(base_resolved)
    except Exception:
        return None
    return candidate if candidate.is_dir() else None


def get_runs_list(base_dir: Path) -> list[str]:
    """Scan base_dir for directories containing state.json, newest first."""
    if not base_dir.exists():
        return []

    entries: list[tuple[float, float, str]] = []
    for d in base_dir.iterdir():
        state_file = d / "state.json"
        if not d.is_dir() or not state_file.is_file():
            continue
        mtime = float(state_file.stat().st_mtime)
        ts = mtime
        try:
            st_data = json.loads(state_file.read_text(encoding="utf-8"))
            if isinstance(st_data, dict):
                ts = float(st_data.get("updated_at") or st_data.get("created_at") or mtime)
        except Exception:
            ts = mtime
        entries.append((mtime, ts, d.name))

    entries.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    return [item[2] for item in entries]


def pick_selected_run(
    runs: list[str],
    base_dir: Path,
    session_state: MutableMapping[str, Any],
) -> str | None:
    """
    Resolve active run ID without overwriting an explicit user selection with an older run.
    Only initializes a default when no valid selection exists yet or pending_selected_run is set.
    """
    if not runs:
        session_state.pop("selected_run_picker", None)
        return None

    pending_run = session_state.pop("pending_selected_run", None)
    if pending_run and pending_run in runs:
        session_state["selected_run_picker"] = pending_run
        return str(pending_run)

    existing = session_state.get("selected_run_picker")
    if isinstance(existing, str) and existing in runs:
        return existing

    # Prefer the newest non-offline-demo run on initial load only
    default_idx = next(
        (
            i
            for i, r in enumerate(runs)
            if not _is_offline_demo_run(load_run_state(base_dir / r))
        ),
        0,
    )
    chosen = runs[default_idx]
    session_state["selected_run_picker"] = chosen
    return chosen


def load_run_state(run_dir: Path | None) -> dict[str, Any]:
    if run_dir is None:
        return {}
    state_file = run_dir / "state.json"
    if not state_file.exists():
        return {}
    try:
        with open(state_file, encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def load_run_events(run_dir: Path | None) -> list[dict[str, Any]]:
    if run_dir is None:
        return []
    events_file = run_dir / "events.jsonl"
    if not events_file.exists():
        return []
    events: list[dict[str, Any]] = []
    try:
        with open(events_file, encoding="utf-8") as f:
            for line in f:
                line_str = line.strip()
                if line_str:
                    try:
                        ev = json.loads(line_str)
                        ev["details"] = sanitize_data(ev.get("details", {}))
                        events.append(ev)
                    except Exception:
                        continue
    except Exception:
        pass
    return events


_SKIP_TREE_DIRS = {".venv", "venv", "__pycache__", ".pytest_cache", ".ruff_cache", ".git", "htmlcov"}
_CODE_VIEW_EXTS = {
    ".py",
    ".sql",
    ".html",
    ".css",
    ".js",
    ".ts",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".cfg",
    ".txt",
}


def _list_project_source_files(proj_dir: Path) -> list[str]:
    """Return sorted relative paths of generated source/supporting files in proj_dir."""
    if not proj_dir.exists():
        return []
    files: list[str] = []
    seen: set[str] = set()
    src_dir = proj_dir / "src"
    if src_dir.exists():
        for p in sorted(src_dir.rglob("*")):
            if not p.is_file():
                continue
            if any(part in _SKIP_TREE_DIRS for part in p.parts) or p.suffix == ".pyc":
                continue
            rel = str(p.relative_to(proj_dir)).replace("\\", "/")
            if rel not in seen:
                seen.add(rel)
                files.append(rel)

    for candidate in sorted(proj_dir.iterdir()):
        if candidate.is_file():
            name = candidate.name
            if name in {"README.md", "ruff.toml", ".coverage"}:
                continue
            if name == "requirements.txt" or candidate.suffix.lower() in _CODE_VIEW_EXTS:
                rel = name
                if rel not in seen:
                    seen.add(rel)
                    files.append(rel)
        elif candidate.is_dir() and candidate.name not in _SKIP_TREE_DIRS | {"src", "tests", "docs"}:
            for p in sorted(candidate.rglob("*")):
                if not p.is_file() or any(part in _SKIP_TREE_DIRS for part in p.parts) or p.suffix == ".pyc":
                    continue
                if p.suffix.lower() in _CODE_VIEW_EXTS:
                    rel = str(p.relative_to(proj_dir)).replace("\\", "/")
                    if rel not in seen:
                        seen.add(rel)
                        files.append(rel)
    return files


def _build_project_source_tree(proj_dir: Path) -> str:
    """Build an indented ASCII representation of the generated project workspace tree."""
    if not proj_dir.exists():
        return ""

    lines: list[str] = ["project/"]

    def _walk(directory: Path, prefix: str) -> None:
        children = []
        for child in sorted(directory.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            if child.name in _SKIP_TREE_DIRS or child.name in {".coverage", "ruff.toml"} or child.suffix == ".pyc":
                continue
            children.append(child)
        for idx, child in enumerate(children):
            is_last = idx == len(children) - 1
            connector = "`-- " if is_last else "|-- "
            label = f"{child.name}/" if child.is_dir() else child.name
            lines.append(f"{prefix}{connector}{label}")
            if child.is_dir():
                extension = "    " if is_last else "|   "
                _walk(child, prefix + extension)

    _walk(proj_dir, "")
    return "\n".join(lines) if len(lines) > 1 else ""


def _list_project_test_files(proj_dir: Path) -> list[str]:
    """Return sorted relative paths of test files inside project/tests/."""
    tests_dir = proj_dir / "tests"
    if not tests_dir.is_dir():
        return []
    found: list[str] = []
    for p in sorted(tests_dir.rglob("*.py")):
        if any(part in _SKIP_TREE_DIRS for part in p.parts):
            continue
        found.append(str(p.relative_to(proj_dir)).replace("\\", "/"))
    return found


def _discover_doc_files(proj_dir: Path) -> list[str]:
    """Return sorted additional documentation files beyond README.md and docs/ARCHITECTURE.md."""
    if not proj_dir.is_dir():
        return []
    extras: list[str] = []
    docs_dir = proj_dir / "docs"
    if docs_dir.is_dir():
        for p in sorted(docs_dir.rglob("*")):
            if not p.is_file() or any(part in _SKIP_TREE_DIRS for part in p.parts):
                continue
            rel = str(p.relative_to(proj_dir)).replace("\\", "/")
            if rel != "docs/ARCHITECTURE.md" and p.suffix.lower() in {".md", ".rst", ".txt"}:
                extras.append(rel)
    for p in sorted(proj_dir.iterdir()):
        if p.is_file() and p.name != "README.md" and p.suffix.lower() in {".md", ".rst"}:
            extras.append(p.name)
    return extras


def _code_language_for_path(rel_path: str) -> str:
    """Map file extension to Streamlit st.code highlighting language."""
    ext = Path(rel_path).suffix.lower()
    return {
        ".py": "python",
        ".json": "json",
        ".html": "html",
        ".css": "css",
        ".js": "javascript",
        ".ts": "typescript",
        ".sql": "sql",
        ".md": "markdown",
        ".yaml": "yaml",
        ".yml": "yaml",
        ".toml": "toml",
    }.get(ext, "text")


def create_project_zip(project_dir: Path) -> bytes:
    """Pack project directory into an in-memory zip archive."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        if project_dir.exists():
            for root, _, files in os.walk(project_dir):
                root_parts = Path(root).parts
                if any(
                    skip in root_parts
                    for skip in (".ruff_cache", "__pycache__", ".pytest_cache", ".venv", "venv")
                ):
                    continue
                for f in files:
                    full_p = Path(root) / f
                    rel_p = full_p.relative_to(project_dir)
                    zf.write(full_p, arcname=str(rel_p))
    buf.seek(0)
    return buf.getvalue()


def _run_has_llm_usage(state_data: dict[str, Any]) -> bool:
    """Return True if the run recorded real LLM token usage (> 0) or invoked any agent."""
    if int(state_data.get("total_tokens", 0) or 0) > 0:
        return True
    stages = state_data.get("stages", {})
    if isinstance(stages, dict):
        return any(
            bool(s.get("agent_invoked")) or int(s.get("tokens", 0) or 0) > 0
            for s in stages.values()
            if isinstance(s, dict)
        )
    return False


def _is_offline_demo_run(state_data: dict[str, Any]) -> bool:
    """Return True only when a completed run had zero LLM token usage and no invoked agents."""
    return (
        bool(state_data)
        and str(state_data.get("status", "")).lower() == "completed"
        and not _run_has_llm_usage(state_data)
    )


def _format_run_option(base_dir: Path, run_id: str) -> str:
    """Format run ID with concise status and token/offline indicator for the sidebar selector."""
    st_data = load_run_state(base_dir / run_id)
    status = str(st_data.get("status", "unknown")).lower()
    toks = int(st_data.get("total_tokens", 0) or 0)
    if _is_offline_demo_run(st_data):
        return f"🧪 {run_id} (offline demo, 0 tokens)"
    icons = {
        "completed": "✅",
        "failed": "❌",
        "stopped_approval": "⏸️",
        "stopped_budget": "🛑",
        "paused_quota": "⏸️",
        "in_progress": "⏳",
    }
    icon = icons.get(status, "•")
    return f"{icon} {run_id} ({status}, {toks:,} tokens)"


def _stage_artifact_state(
    stages_data: dict[str, Any], *stage_names: str
) -> tuple[bool, bool, list[str]]:
    """Return (is_draft, gate_passed, draft_files) for the given stage names."""
    draft_files: list[str] = []
    any_draft = False
    any_passed = False
    for s_name in stage_names:
        s_info = stages_data.get(s_name, {})
        if not isinstance(s_info, dict) or not s_info:
            continue
        st_status = str(s_info.get("status", "pending")).lower()
        art_status = str(s_info.get("artifact_status", "none")).lower()
        d_files = list(s_info.get("draft_artifacts", []) or [])
        if (
            art_status == "draft"
            or d_files
            or (
                st_status in {"paused_quota", "failed", "in_progress", "stopped_approval", "stopped_budget"}
                and s_info.get("gate_passed") is not True
            )
        ):
            any_draft = True
            draft_files.extend(d_files)
        elif s_info.get("gate_passed") is True and st_status in {"completed", "skipped"}:
            any_passed = True
    return any_draft, (any_passed and not any_draft), draft_files


_SHORT_STAGE_LABELS = {
    "requirements": "1. Req",
    "design": "2. Design",
    "development": "3. Dev",
    "testing": "4. Test",
    "debugging": "5. Debug",
    "review": "6. Review",
    "documentation": "7. Docs",
}

_STAGE_TO_GATE = {
    "requirements": "G1",
    "design": "G2",
    "development": "G3",
    "testing": "G4",
    "debugging": "G4",
    "review": "G5",
    "documentation": "G6",
}


def inspect_text_artifact(
    file_path: Path,
    rel_path: str,
    stages_data: dict[str, Any],
    *stage_names: str,
) -> dict[str, Any]:
    """Inspect a Markdown/text artifact on disk and classify as completed, draft, invalid, or missing."""
    if not file_path.is_file():
        return {
            "path": rel_path,
            "exists": False,
            "status": "missing",
            "error": f"Missing file `{rel_path}`.",
            "content": "",
        }
    text = file_path.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        return {
            "path": rel_path,
            "exists": True,
            "status": "invalid",
            "error": f"Invalid artifact `{rel_path}`: file is empty.",
            "content": text,
        }
    is_draft, gate_passed, draft_files = _stage_artifact_state(stages_data, *stage_names)
    if gate_passed and not is_draft and rel_path not in draft_files:
        art_status = "completed"
    else:
        art_status = "draft"
    return {
        "path": rel_path,
        "exists": True,
        "status": art_status,
        "error": None,
        "content": text,
    }


def inspect_json_artifact(
    file_path: Path,
    rel_path: str,
    artifact_kind: str,
    stages_data: dict[str, Any],
    *stage_names: str,
) -> dict[str, Any]:
    """Inspect and validate a JSON artifact on disk without trusting gate flags alone."""
    if not file_path.is_file():
        return {
            "path": rel_path,
            "exists": False,
            "status": "missing",
            "error": f"Missing file `{rel_path}`.",
            "raw": "",
            "data": None,
        }
    raw = file_path.read_text(encoding="utf-8", errors="replace")
    if not raw.strip():
        return {
            "path": rel_path,
            "exists": True,
            "status": "invalid",
            "error": f"Invalid artifact `{rel_path}`: file is empty.",
            "raw": raw,
            "data": None,
        }
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        return {
            "path": rel_path,
            "exists": True,
            "status": "invalid",
            "error": f"Invalid JSON in `{rel_path}`: {exc.msg} (line {exc.lineno}).",
            "raw": raw,
            "data": None,
        }

    is_draft, gate_passed, draft_files = _stage_artifact_state(stages_data, *stage_names)
    schema_err: str | None = None

    if artifact_kind == "requirements":
        if isinstance(data, list):
            if not data:
                schema_err = f"Invalid `{rel_path}`: requirements list is empty."
        elif isinstance(data, dict):
            reqs = data.get("requirements")
            if not isinstance(reqs, list) or len(reqs) == 0:
                schema_err = f"Invalid `{rel_path}`: missing non-empty 'requirements' list."
            elif not gate_passed:
                ok, err = validate_requirements_doc(data)
                if not ok:
                    schema_err = err
        else:
            schema_err = f"Invalid `{rel_path}`: expected JSON object or list."
    elif artifact_kind == "manifest":
        if not isinstance(data, dict):
            schema_err = f"Invalid `{rel_path}`: expected JSON dictionary."
        elif not isinstance(data.get("files"), list) or len(data.get("files", [])) == 0:
            schema_err = f"Invalid `{rel_path}`: missing non-empty 'files' list."
        elif not gate_passed:
            ok, err = validate_design_manifest(data)
            if not ok:
                schema_err = err
    elif artifact_kind == "test_report":
        ok, err = validate_test_report(data)
        if not ok:
            schema_err = err
    elif artifact_kind == "review":
        if not isinstance(data, dict):
            schema_err = f"Invalid `{rel_path}`: expected JSON dictionary."
        elif not isinstance(data.get("findings"), list):
            schema_err = f"Invalid `{rel_path}`: missing 'findings' list."
        elif "verdict" in data or not gate_passed:
            ok, err = validate_review_report(data)
            if not ok:
                schema_err = err
    elif artifact_kind == "traceability":
        if not isinstance(data, list):
            schema_err = f"Invalid `{rel_path}`: expected a JSON array of requirement mappings."
        elif len(data) == 0:
            schema_err = f"Invalid `{rel_path}`: traceability mapping list is empty."

    if schema_err:
        return {
            "path": rel_path,
            "exists": True,
            "status": "invalid",
            "error": schema_err,
            "raw": raw,
            "data": data,
        }

    art_status = (
        "completed"
        if (gate_passed and not is_draft and rel_path not in draft_files)
        else "draft"
    )
    return {
        "path": rel_path,
        "exists": True,
        "status": art_status,
        "error": None,
        "raw": raw,
        "data": data,
    }


def _is_genuine_quota_pause(
    state_data: dict[str, Any],
    pending_stages: list[str] | tuple[str, ...] | None = None,
) -> bool:
    """Return True only when a paused_quota run actually paused due to quota or has unfinished stages."""
    status = str(state_data.get("status") or "").lower()
    if status != "paused_quota":
        return False
    stages_data = state_data.get("stages", {}) if isinstance(state_data.get("stages"), dict) else {}
    if any(
        isinstance(s_info, dict) and str(s_info.get("status", "")).lower() == "paused_quota"
        for s_info in stages_data.values()
    ):
        return True
    reason_l = str(state_data.get("stop_reason") or "").lower()
    quota_markers = ("quota", "tpd", "rate limit", "rate_limit", "429", "tokens per day")
    if any(marker in reason_l for marker in quota_markers):
        return True
    return bool(pending_stages)


def summarize_live_run_status(
    run_id: str | None,
    run_dir: Path | None,
    state_data: dict[str, Any],
    metrics: RunMetrics,
) -> dict[str, Any]:
    """Build honest live run status, stage/gate progress, pause reason, and resumability."""
    status = str(state_data.get("status") or ("pending" if not run_id else "unknown")).lower()
    stages_data = state_data.get("stages", {}) if isinstance(state_data.get("stages"), dict) else {}
    current_stage = str(state_data.get("current_stage") or ("requirements" if run_id else "none"))

    completed_stages: list[str] = []
    pending_stages: list[str] = []
    passed_gates_list: list[str] = []
    failed_gates_list: list[str] = []

    for stg in STAGES:
        s_info = stages_data.get(stg, {}) if isinstance(stages_data.get(stg), dict) else {}
        st_status = str(s_info.get("status", "pending")).lower()
        gate_passed = s_info.get("gate_passed")
        gate_label = _STAGE_TO_GATE[stg]

        if st_status in {"completed", "skipped"} and gate_passed is not False:
            completed_stages.append(stg)
            if gate_passed is True and gate_label not in passed_gates_list:
                passed_gates_list.append(gate_label)
        else:
            pending_stages.append(stg)
            if gate_passed is False or st_status == "failed":
                if gate_label not in failed_gates_list:
                    failed_gates_list.append(gate_label)

    # Do not report G4 passed if failed
    passed_gates = [g for g in passed_gates_list if g not in failed_gates_list]
    failed_gates = failed_gates_list

    raw_reason = str(state_data.get("stop_reason") or "").strip()
    actively_locked, active_pid = is_run_actively_locked(run_dir)
    is_stale_in_progress = bool(status == "in_progress" and not actively_locked)
    if not raw_reason and status in {"paused_quota", "failed", "stopped_approval", "stopped_budget"}:
        raw_reason = f"Run stopped ({status}) at stage '{current_stage}'."
    elif not raw_reason and is_stale_in_progress:
        raw_reason = (
            f"Run remained in 'in_progress' at stage '{current_stage}' with no active process "
            "(interrupted execution)."
        )
    pause_reason = redact_secrets(raw_reason) if raw_reason else ""

    has_state_file = bool(run_id and run_dir is not None and (run_dir / "state.json").is_file() and state_data)
    has_idea = bool(str(state_data.get("idea") or "").strip())
    next_stage = pending_stages[0] if pending_stages else current_stage

    if not has_state_file:
        can_resume = False
        resume_reason = "No — run state (`state.json`) not found."
    elif not has_idea:
        can_resume = False
        resume_reason = "No — original project idea is missing from `state.json`."
    elif actively_locked:
        can_resume = False
        resume_reason = f"No — run is currently executing (PID {active_pid}); duplicate execution blocked."
    elif status == "completed" and not pending_stages:
        can_resume = False
        resume_reason = "No — all stages completed."
    elif status == "paused_quota" and not _is_genuine_quota_pause(state_data, pending_stages):
        can_resume = False
        resume_reason = (
            "No pending stage — all pipeline stages (G1–G6) completed; run is held pending acceptance review."
        )
    elif is_stale_in_progress:
        can_resume = True
        preserved = ", ".join(completed_stages) if completed_stages else "none"
        resume_reason = (
            f"Yes — interrupted run (`in_progress` with no active PID); safe to resume from `{next_stage}` "
            f"(completed stages preserved: {preserved})."
        )
    elif status in {"paused_quota", "failed", "stopped_approval", "stopped_budget", "interrupted", "cancelled"}:
        can_resume = True
        preserved = ", ".join(completed_stages) if completed_stages else "none"
        resume_reason = (
            f"Yes — safe to resume from `{next_stage}` (completed stages preserved: {preserved})."
        )
    else:
        can_resume = False
        resume_reason = f"No — run status `{status}` is not resumable."

    is_genuine_quota_pause = _is_genuine_quota_pause(state_data, pending_stages)

    return {
        "run_id": run_id or "None",
        "idea": str(state_data.get("idea") or ""),
        "status": status,
        "current_stage": current_stage,
        "completed_stages": completed_stages,
        "pending_stages": pending_stages,
        "passed_gates": passed_gates,
        "failed_gates": failed_gates,
        "pause_reason": pause_reason,
        "total_tokens": metrics.total_tokens,
        "total_duration": metrics.total_duration,
        "can_resume": can_resume,
        "resume_reason": resume_reason,
        "next_stage": next_stage,
        "actively_locked": actively_locked,
        "active_pid": active_pid,
        "is_stale_in_progress": is_stale_in_progress,
        "is_genuine_quota_pause": is_genuine_quota_pause,
    }


def _context_empty_message(
    artifact_label: str,
    active_state: dict[str, Any],
    target_stages: tuple[str, ...],
) -> str:
    """Return a context-aware message identifying the missing file and stage reason."""
    if not active_state:
        return f"Missing `{artifact_label}` — Not generated yet: `{target_stages[0]}` stage pending."
    run_status = str(active_state.get("status", "pending")).lower()
    curr_stage = str(active_state.get("current_stage", "") or "unknown").lower()
    stages_data = active_state.get("stages", {}) or {}

    for s_name in target_stages:
        s_info = stages_data.get(s_name, {})
        if isinstance(s_info, dict) and str(s_info.get("status", "")).lower() == "skipped":
            reason = s_info.get("gate_message") or "0 defects"
            return f"Missing `{artifact_label}` — Not generated: `{s_name}` stage skipped ({reason})."

    if run_status == "paused_quota":
        if curr_stage in target_stages:
            return (
                f"Missing `{artifact_label}` — Not generated: the run paused in the "
                f"{curr_stage} stage (Groq daily quota reached)."
            )
        return (
            f"Missing `{artifact_label}` — Not generated yet: `{target_stages[0]}` stage is pending "
            f"because the run paused in the `{curr_stage}` stage (Groq daily quota reached)."
        )
    if run_status == "failed":
        if curr_stage in target_stages:
            return (
                f"Not generated: the run failed in the {curr_stage} stage. "
                f"Missing file: `{artifact_label}`."
            )
        return (
            f"Missing `{artifact_label}` — Not generated yet: `{target_stages[0]}` stage did not run "
            f"because the run failed in `{curr_stage}`."
        )
    if run_status == "stopped_approval":
        return (
            f"Missing `{artifact_label}` — Not generated: the run is paused awaiting approval "
            f"at the {curr_stage} stage."
        )
    if run_status == "stopped_budget":
        return (
            f"Missing `{artifact_label}` — Not generated: the run stopped in the "
            f"{curr_stage} stage (token budget reached)."
        )
    if run_status == "completed":
        return f"Missing `{artifact_label}` — `{artifact_label}` was not created during this run."
    if curr_stage in target_stages and run_status == "in_progress":
        return f"Missing `{artifact_label}` — Not generated yet: `{curr_stage}` stage in progress."
    return f"Missing `{artifact_label}` — Not generated yet: stage `{target_stages[0]}` pending."


def _stage_gate_label(
    stages_data: dict[str, Any], gate_name: str, *stage_names: str
) -> tuple[str, str]:
    """Return (status_label, gate_detail_message) for a tab's target stages without false pass claims."""
    infos = [
        (s, stages_data.get(s, {}))
        for s in stage_names
        if isinstance(stages_data.get(s), dict) and stages_data.get(s)
    ]
    if not infos:
        return f"Gate {gate_name}: PENDING", f"Stage `{stage_names[0]}` has not run yet."
    for s_name, s_info in infos:
        st_status = str(s_info.get("status", "pending")).lower()
        gp = s_info.get("gate_passed")
        gmsg = str(s_info.get("gate_message") or s_info.get("error") or "").strip()
        if gp is True and st_status in {"completed", "skipped"}:
            return f"Gate {gate_name}: PASSED", gmsg or f"`{s_name}` completed and passed {gate_name}."
        if st_status == "paused_quota":
            return f"Gate {gate_name}: PAUSED", gmsg or f"`{s_name}` paused due to daily quota; {gate_name} has not passed yet."
        if gp is False or st_status == "failed":
            return f"Gate {gate_name}: FAILED", gmsg or f"`{s_name}` failed {gate_name}."
        if st_status in {"in_progress", "stopped_approval", "stopped_budget"}:
            return f"Gate {gate_name}: {st_status.upper()}", gmsg or f"`{s_name}` stopped at `{st_status}` before {gate_name} passed."
    return f"Gate {gate_name}: PENDING", f"Stage `{stage_names[0]}` has not passed {gate_name} yet."


def _sync_resume_model_from_choice() -> None:
    """Update the Resume Model text input when a Safe Model Choices item is picked."""
    chosen = st.session_state.get("ui_resume_safe_model")
    if chosen:
        st.session_state["ui_resume_model_input"] = chosen


def sanitize_idea(raw: str) -> str:
    """Strip surrounding whitespace and wrapping single/double quotes from a project idea."""
    cleaned = str(raw or "").strip()
    while len(cleaned) >= 2 and (
        (cleaned[0] == '"' and cleaned[-1] == '"') or (cleaned[0] == "'" and cleaned[-1] == "'")
    ):
        cleaned = cleaned[1:-1].strip()
    if cleaned.endswith('"') and cleaned.count('"') % 2 == 1:
        cleaned = cleaned[:-1].strip()
    if cleaned.endswith("'") and cleaned.count("'") % 2 == 1:
        cleaned = cleaned[:-1].strip()
    return cleaned


def format_run_banner(
    live_status: dict[str, Any],
    events: list[dict[str, Any]] | None = None,
) -> tuple[str, str]:
    """Return (level, banner_text) for RUNNING, INTERRUPTED, PAUSED, FAILED, CANCELLED."""
    status = str(live_status.get("status", "")).lower()
    is_locked = bool(live_status.get("is_locked"))
    cur_stage = live_status.get("current_stage") or "unknown"
    stop_reason = str(live_status.get("stop_reason") or "").strip()

    rate_wait_msg = ""
    if events:
        for ev in reversed(events):
            if ev.get("event_type") == "rate_limit_wait":
                det = ev.get("details") or {}
                secs = int(round(float(det.get("seconds", 0))))
                att = int(det.get("attempt", 1))
                max_att = int(det.get("max_attempts", 3))
                rate_wait_msg = f" — Waiting for Groq rate limit: {secs} s left (attempt {att}/{max_att})"
                break

    if status == "in_progress" and is_locked:
        return ("info", f"RUNNING (live) — stage `{cur_stage}`{rate_wait_msg}")
    if status == "interrupted" or (status == "in_progress" and not is_locked):
        return ("warning", f"INTERRUPTED (resume available) — stopped at `{cur_stage}`")
    if status == "paused_quota":
        detail = f" ({stop_reason})" if stop_reason else ""
        return ("warning", f"PAUSED (quota){detail}")
    if status == "cancelled":
        return ("warning", f"CANCELLED — {stop_reason or 'Cancelled by user'}")
    if status == "failed":
        return ("error", f"FAILED — {stop_reason or f'Failed at {cur_stage}'}")
    if status == "completed":
        return ("success", "COMPLETED — all stages passed")
    return ("info", f"{status.upper()} — stage `{cur_stage}`")


def cancel_run_process(run_dir: Path) -> bool:
    """Terminate an active run process cleanly and mark state as 'cancelled'."""
    is_locked, active_pid = is_run_actively_locked(run_dir)
    if is_locked and active_pid:
        try:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/PID", str(active_pid), "/T", "/F"],
                    capture_output=True,
                    check=False,
                )
            else:
                os.kill(active_pid, signal.SIGTERM)
        except Exception:
            pass
    (run_dir / ".run.lock").unlink(missing_ok=True)
    state_file = run_dir / "state.json"
    if state_file.is_file():
        try:
            data = json.loads(state_file.read_text(encoding="utf-8"))
            now = time.time()
            data["status"] = "cancelled"
            data["stop_reason"] = "Cancelled by user from dashboard"
            data["updated_at"] = now
            tmp_file = run_dir / "state.json.tmp"
            tmp_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
            tmp_file.replace(state_file)
            ev_file = run_dir / "events.jsonl"
            with ev_file.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "timestamp": now,
                            "stage": data.get("current_stage") or "unknown",
                            "agent": "orchestrator",
                            "event_type": "run_cancelled",
                            "details": {"pid": active_pid},
                        }
                    )
                    + "\n"
                )
            return True
        except Exception:
            return False
    return False


def _execute_pipeline_from_ui(
    *,
    idea: str,
    run_id: str,
    base_dir: Path,
    model_name: str,
    approve_stages: bool,
    global_max_tokens: int,
    resume: bool = False,
    auto_fallback: bool = True,
    use_stage_routing: bool = True,
    stage_models: dict[str, str] | None = None,
) -> subprocess.Popen[Any] | None:
    """Validate .env credentials and launch factory.py as a detached background process."""
    app_cfg = load_config(strict_api_key=False)
    try:
        app_cfg.validate_api_key()
    except ConfigurationError as exc:
        st.error(f"Cannot start live pipeline: {redact_secrets(str(exc))}")
        return None

    idea = sanitize_idea(idea)
    run_dir = base_dir / run_id
    reconcile_interrupted_run(run_dir)
    is_locked, active_pid = is_run_actively_locked(run_dir)
    if is_locked:
        st.error(
            f"Run `{run_id}` is already executing in active process PID {active_pid}; "
            "duplicate launch blocked."
        )
        return None

    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "pipeline.log"
    factory_script = Path(_PROJECT_ROOT) / "factory.py"

    cmd: list[str] = [
        sys.executable,
        str(factory_script),
        "run",
        idea,
        "--run-id",
        run_id,
        "--model",
        model_name or app_cfg.model_name,
        "--max-tokens",
        str(int(global_max_tokens)),
    ]
    if resume:
        cmd.extend(["--resume", run_id])
    if approve_stages:
        cmd.append("--approve-stages")
    if not auto_fallback:
        cmd.append("--no-auto-fallback")
    if not use_stage_routing:
        cmd.append("--no-stage-routing")

    popen_kwargs: dict[str, Any] = {
        "cwd": _PROJECT_ROOT,
        "stderr": subprocess.STDOUT,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = (
            subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
        )
    else:
        popen_kwargs["start_new_session"] = True

    with log_path.open("a", encoding="utf-8") as log_fh:
        popen_kwargs["stdout"] = log_fh
        proc = subprocess.Popen(cmd, **popen_kwargs)

    st.session_state["ui_flash"] = (
        "success",
        f"Started detached pipeline process (PID {proc.pid}) for `{run_id}`. "
        f"Logs: `runs/{run_id}/pipeline.log`.",
    )
    st.session_state["pending_selected_run"] = run_id
    return proc


def build_dashboard_snapshot(base_dir: Path, run_id: str | None) -> dict[str, Any]:
    """
    Build a strictly run-scoped snapshot of state, metrics, events, live status,
    and all 7 tabs' artifacts without reading or reusing data from any other run.
    """
    base_resolved = Path(base_dir).resolve()
    run_dir = resolve_run_dir(base_resolved, run_id)
    if run_dir is not None:
        reconcile_interrupted_run(run_dir)
    state_data = load_run_state(run_dir)
    stages_data = state_data.get("stages", {}) if isinstance(state_data.get("stages"), dict) else {}

    if run_id and run_dir is not None:
        store = ArtifactStore(run_id=run_id, base_dir=base_resolved)
        metrics = collect_run_metrics(run_id=run_id, store=store)
        events = load_run_events(run_dir)
        art_dir = run_dir / "artifacts"
        proj_dir = run_dir / "project"
    else:
        metrics = RunMetrics(run_id="none")
        events = []
        art_dir = base_resolved / "_none" / "artifacts"
        proj_dir = base_resolved / "_none" / "project"

    live_status = summarize_live_run_status(run_id, run_dir, state_data, metrics)
    val_status = compute_validation_status(state_data)

    req_md = inspect_text_artifact(
        art_dir / "requirements.md", "artifacts/requirements.md", stages_data, "requirements"
    )
    req_json = inspect_json_artifact(
        art_dir / "requirements.json",
        "artifacts/requirements.json",
        "requirements",
        stages_data,
        "requirements",
    )

    des_md = inspect_text_artifact(
        art_dir / "design.md", "artifacts/design.md", stages_data, "design"
    )
    man_json = inspect_json_artifact(
        art_dir / "manifest.json", "artifacts/manifest.json", "manifest", stages_data, "design"
    )

    code_files = _list_project_source_files(proj_dir)
    code_tree = _build_project_source_tree(proj_dir)
    code_syntax_errors: list[str] = []
    for rel_src in code_files:
        if rel_src.endswith(".py"):
            try:
                ast.parse(
                    (proj_dir / rel_src).read_text(encoding="utf-8", errors="replace"),
                    filename=rel_src,
                )
            except SyntaxError as exc:
                code_syntax_errors.append(f"{rel_src}: {exc.msg} (line {exc.lineno})")
    code_draft, code_g3_passed, _ = _stage_artifact_state(stages_data, "development", "debugging")
    if not code_files:
        code_status = "missing"
    elif code_syntax_errors:
        code_status = "invalid"
    elif code_g3_passed and not code_draft:
        code_status = "completed"
    else:
        code_status = "draft"

    tr_json = inspect_json_artifact(
        art_dir / "test_report.json",
        "artifacts/test_report.json",
        "test_report",
        stages_data,
        "testing",
        "debugging",
    )
    test_files = _list_project_test_files(proj_dir)

    rev_json = inspect_json_artifact(
        art_dir / "review.json", "artifacts/review.json", "review", stages_data, "review"
    )
    rev_md = inspect_text_artifact(
        art_dir / "review.md", "artifacts/review.md", stages_data, "review"
    )

    readme_doc = inspect_text_artifact(
        proj_dir / "README.md", "project/README.md", stages_data, "documentation"
    )
    arch_doc = inspect_text_artifact(
        proj_dir / "docs" / "ARCHITECTURE.md",
        "project/docs/ARCHITECTURE.md",
        stages_data,
        "documentation",
    )
    extra_doc_paths = _discover_doc_files(proj_dir)
    extra_docs = [
        inspect_text_artifact(
            proj_dir / rel_doc, f"project/{rel_doc}", stages_data, "documentation"
        )
        for rel_doc in extra_doc_paths
    ]

    trace_json_file = art_dir / "traceability.json"
    trace_md_file = art_dir / "traceability.md"
    if (
        not trace_json_file.exists()
        and not trace_md_file.exists()
        and run_id
        and run_dir is not None
        and req_json["exists"]
        and req_json["status"] != "invalid"
    ):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                build_traceability_matrix(ArtifactStore(run_id=run_id, base_dir=base_resolved))
        except Exception:
            pass

    trace_json = inspect_json_artifact(
        trace_json_file,
        "artifacts/traceability.json",
        "traceability",
        stages_data,
        "documentation",
        "review",
        "testing",
    )
    trace_md = inspect_text_artifact(
        trace_md_file,
        "artifacts/traceability.md",
        stages_data,
        "documentation",
        "review",
        "testing",
    )

    validation_summary = _summarize_artifact_validation(
        tr_json=tr_json,
        rev_json=rev_json,
        trace_json=trace_json,
        val_status=val_status,
        live_status=live_status,
    )

    return {
        "run_id": run_id,
        "run_dir": run_dir,
        "art_dir": art_dir,
        "proj_dir": proj_dir,
        "state": state_data,
        "stages": stages_data,
        "metrics": metrics,
        "events": events,
        "live_status": live_status,
        "validation_status": val_status,
        "validation_summary": validation_summary,
        "requirements": {
            "md": req_md,
            "json": req_json,
            "gate": _stage_gate_label(stages_data, "G1", "requirements"),
        },
        "design": {
            "md": des_md,
            "json": man_json,
            "gate": _stage_gate_label(stages_data, "G2", "design"),
        },
        "code": {
            "files": code_files,
            "tree": code_tree,
            "syntax_errors": code_syntax_errors,
            "status": code_status,
            "gate": _stage_gate_label(stages_data, "G3", "development", "debugging"),
        },
        "tests": {
            "report": tr_json,
            "files": test_files,
            "gate": _stage_gate_label(stages_data, "G4", "testing", "debugging"),
        },
        "review": {
            "json": rev_json,
            "md": rev_md,
            "gate": _stage_gate_label(stages_data, "G5", "review"),
        },
        "docs": {
            "readme": readme_doc,
            "architecture": arch_doc,
            "extras": extra_docs,
            "gate": _stage_gate_label(stages_data, "G6", "documentation"),
        },
        "traceability": {
            "json": trace_json,
            "md": trace_md,
        },
    }


def _derive_finding_status_fields(finding: dict[str, Any]) -> tuple[str, str]:
    """Derive clean (Status, Severity) display values without mutating source findings."""
    sev_raw = str(finding.get("severity") or "").strip().lower()
    sev_display = (
        "informational" if sev_raw in {"info", "informational"} else (sev_raw or "unknown")
    )
    explicit_status = str(finding.get("status") or "").strip().upper()
    if explicit_status:
        status_only = explicit_status
    else:
        desc_upper = str(finding.get("description") or "").strip().upper()
        status_only = "RESOLVED" if desc_upper.startswith("RESOLVED") else "OPEN"

    if status_only == "RESOLVED":
        return "RESOLVED", sev_display
    return f"{status_only}, {sev_display}", sev_display


def _summarize_artifact_validation(
    tr_json: dict[str, Any],
    rev_json: dict[str, Any],
    trace_json: dict[str, Any],
    val_status: dict[str, Any],
    live_status: dict[str, Any],
) -> dict[str, Any]:
    """Summarize test metrics, gate status, traceability failures, and review verdict."""
    tr_data = (
        tr_json.get("data")
        if tr_json.get("status") not in {"missing", "invalid"}
        and isinstance(tr_json.get("data"), dict)
        else {}
    )
    has_test_report = bool(tr_data)
    tests_total = int(tr_data.get("total", 0) or 0) if has_test_report else 0
    tests_passed_count = int(tr_data.get("passed", 0) or 0) if has_test_report else 0
    tests_failed_count = int(tr_data.get("failed", 0) or 0) if has_test_report else 0
    tests_skipped_count = int(tr_data.get("skipped", 0) or 0) if has_test_report else 0
    coverage_pct = float(tr_data.get("coverage", 0.0) or 0.0) if has_test_report else 0.0
    tests_summary_text = str(tr_data.get("summary") or "") if has_test_report else ""

    passed_gates = list(live_status.get("passed_gates") or [])
    failed_gates = list(live_status.get("failed_gates") or [])
    if passed_gates == ["G1", "G2", "G3", "G4", "G5", "G6"] and not failed_gates:
        gates_summary = "G1–G6 PASSED"
    elif failed_gates:
        gates_summary = f"Failed: {', '.join(failed_gates)}"
    elif passed_gates:
        gates_summary = f"{', '.join(passed_gates)} PASSED"
    else:
        gates_summary = "None"

    trace_entries = (
        [
            e
            for e in (trace_json.get("data") or [])
            if isinstance(e, dict)
        ]
        if trace_json.get("status") not in {"missing", "invalid"}
        and isinstance(trace_json.get("data"), list)
        else []
    )
    passed_reqs = [e for e in trace_entries if str(e.get("status", "")).upper() == "PASSED"]
    unsatisfied_reqs = [
        e
        for e in trace_entries
        if str(e.get("status", "")).upper()
        in {"UNSATISFIED", "FAILED", "FAILED_BENCHMARK", "UNVERIFIED"}
    ]
    unsatisfied_req_labels = [
        f"{e.get('requirement_id', 'REQ')} {str(e.get('status', '')).upper()}".strip()
        for e in unsatisfied_reqs
    ]

    rev_data = (
        rev_json.get("data")
        if rev_json.get("status") not in {"missing", "invalid"}
        and isinstance(rev_json.get("data"), dict)
        else {}
    )
    review_verdict = str(rev_data.get("verdict") or "").strip()
    review_summary_text = str(rev_data.get("summary") or "")

    has_unsatisfied_req = len(unsatisfied_reqs) > 0
    has_needs_revision = review_verdict.lower() == "needs_revision"
    return {
        "has_test_report": has_test_report,
        "tests_total": tests_total,
        "tests_passed_count": tests_passed_count,
        "tests_failed_count": tests_failed_count,
        "tests_skipped_count": tests_skipped_count,
        "coverage_pct": coverage_pct,
        "tests_summary_text": tests_summary_text,
        "gates_summary": gates_summary,
        "total_reqs": len(trace_entries),
        "passed_req_count": len(passed_reqs),
        "unsatisfied_req_count": len(unsatisfied_reqs),
        "unsatisfied_reqs": unsatisfied_reqs,
        "unsatisfied_req_labels": unsatisfied_req_labels,
        "review_verdict": review_verdict,
        "review_summary_text": review_summary_text,
        "has_unsatisfied_req": has_unsatisfied_req,
        "has_needs_revision": has_needs_revision,
        "has_validation_warning": has_unsatisfied_req or has_needs_revision,
        "fully_validated_label": "YES" if val_status.get("fully_validated") else "NO",
    }


def _stage_pause_guidance(
    active_state: dict[str, Any], target_stages: tuple[str, ...], artifacts: list[dict[str, Any]]
) -> str | None:
    """When any target stage is paused/stopped/failed and partial artifacts exist, explain what remains."""
    run_status = str(active_state.get("status", "")).lower()
    curr_stage = str(active_state.get("current_stage", "")).lower()
    stages_data = active_state.get("stages", {}) or {}

    curr_stg_info = stages_data.get(curr_stage) if isinstance(stages_data.get(curr_stage), dict) else {}
    curr_stg_done = (
        str(curr_stg_info.get("status", "")).lower() in {"completed", "skipped"}
        and curr_stg_info.get("gate_passed") is True
    )
    target_paused = any(
        str((stages_data.get(s) or {}).get("status", "")).lower()
        in {"paused_quota", "failed", "stopped_approval", "stopped_budget", "in_progress"}
        for s in target_stages
    ) or (
        curr_stage in target_stages
        and not curr_stg_done
        and run_status in {"paused_quota", "failed", "stopped_approval", "stopped_budget", "in_progress"}
    )
    if not target_paused:
        return None

    missing_or_invalid = [
        f"`{a['path']}` ({a['status']})"
        for a in artifacts
        if a.get("status") in {"missing", "invalid"}
    ]
    incomplete_note = (
        f"Incomplete/missing items: {', '.join(missing_or_invalid)}."
        if missing_or_invalid
        else "Quality gate verification for this stage has not completed yet."
    )
    return f"Stage `{curr_stage or target_stages[0]}` is `{run_status or 'incomplete'}`. Existing artifacts are shown below. {incomplete_note}"


# ---------------------------------------------------------------------------
# Streamlit Application
# ---------------------------------------------------------------------------


def main():
    st.set_page_config(
        page_title="DevFactory AI — Agentic Software Factory",
        page_icon="🏭",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    base_dir = Path("runs").resolve()
    base_dir.mkdir(parents=True, exist_ok=True)

    # Load fresh configuration from .env cleanly (never exposing secrets)
    app_cfg = load_config(strict_api_key=False)
    key_error: str | None = None
    try:
        app_cfg.validate_api_key()
        has_valid_key = True
    except ConfigurationError as exc:
        has_valid_key = False
        key_error = redact_secrets(str(exc))

    # 1. Mandatory LIVE RUN Banner (No Mock Mode)
    # Read configured model consistently from config.py (MODEL_NAME -> DEFAULT_MODEL),
    # never prioritizing GROQ_MODEL over MODEL_NAME.
    model_name = app_cfg.model_name or DEFAULT_MODEL
    st.markdown(
        f"""
        <div style="background: linear-gradient(90deg, #0d1b2a 0%, #1b263b 100%);
                    border: 1px solid #00b4d8; border-radius: 8px; padding: 12px 18px;
                    margin-bottom: 20px; display: flex; align-items: center; justify-content: space-between;">
            <div style="color: #ffffff; font-size: 17px; font-weight: bold; letter-spacing: 0.5px;">
                🏭 DevFactory AI — <span style="color: #00f5d4;">LIVE RUN</span>
            </div>
            <div style="color: #90e0ef; font-size: 14px; font-weight: 500;">
                Active Model: <code style="color: #caf0f8; background-color: #415a77; padding: 2px 6px; border-radius: 4px;">{model_name}</code>
                &nbsp;|&nbsp;
                Execution Mode: <span style="color: #52b788; font-weight: bold;">LIVE AGENTS (NO MOCK MODE)</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    flash = st.session_state.pop("ui_flash", None)
    if isinstance(flash, tuple) and len(flash) == 2:
        lvl, msg = flash
        getattr(st, lvl, st.info)(msg)

    # 2. Sidebar: Controls, History, Download, and New Run
    with st.sidebar:
        st.header("🏭 Factory Controls")
        if has_valid_key:
            st.success("🔑 Groq API Key: Configured (.env)")
        else:
            st.error(f"⚠️ {key_error or 'GROQ_API_KEY missing or invalid in .env'}")

        runs = get_runs_list(base_dir)

        st.subheader("Run History")
        if runs:
            pick_selected_run(runs, base_dir, st.session_state)
            selected_run = st.selectbox(
                "Select Active Run",
                options=runs,
                format_func=lambda r: _format_run_option(base_dir, r),
                key="selected_run_picker",
            )
        else:
            st.session_state.pop("selected_run_picker", None)
            selected_run = None
            st.info("No runs found in `runs/`. Launch a run below.")

        active_run_dir = resolve_run_dir(base_dir, selected_run)
        active_state = load_run_state(active_run_dir)
        active_status = str(active_state.get("status", "")).lower()
        safe_model_choices = list(
            dict.fromkeys([*SAFE_MODELS, *([model_name] if model_name else [])])
        )

        # Download project button
        if active_run_dir is not None and active_run_dir.exists():
            proj_dir = active_run_dir / "project"
            if proj_dir.exists():
                zip_data = create_project_zip(proj_dir)
                st.download_button(
                    label="📦 Download project (.zip)",
                    data=zip_data,
                    file_name=f"{selected_run}_project.zip",
                    mime="application/zip",
                    key=f"download_zip_btn_{selected_run or 'none'}",
                    use_container_width=True,
                    help="Download full generated codebase, tests, and documentation archive",
                )

        st.markdown("---")
        st.subheader("🚀 Launch New Factory Run")

        use_stage_routing = st.checkbox(
            "Use per-stage model routing (20b for req/design/docs)",
            value=True,
            key="ui_use_stage_routing",
            help="Routes requirements, design & documentation to openai/gpt-oss-20b while keeping stronger model for coding & debugging",
        )
        stage_override_inputs: dict[str, str] = {}
        with st.expander("⚙️ Customize Per-Stage Models", expanded=False):
            for stg in STAGES:
                default_stg_mdl = STAGE_MODEL_ROUTING.get(stg, DEFAULT_MODEL)
                stg_opts = list(dict.fromkeys([default_stg_mdl, *safe_model_choices]))
                stage_override_inputs[stg] = st.selectbox(
                    f"{stg.title()} Model",
                    options=stg_opts,
                    index=stg_opts.index(default_stg_mdl),
                    key=f"ui_stage_override_{stg}",
                    disabled=not use_stage_routing,
                )

        measured_stats = estimate_runs_token_stats(base_dir)
        run_estimate = {
            "has_benchmark": measured_stats["count"] > 0,
            "benchmark_count": measured_stats["count"],
            "low": measured_stats["min_tokens"],
            "high": measured_stats["max_tokens"],
            "median": measured_stats["median_tokens"],
        }
        if measured_stats["count"] == 0:
            st.caption("📊 Est. tokens: **no measured runs yet**")
        else:
            st.caption(
                f"📊 Measured tokens (min / median / max): "
                f"**{measured_stats['min_tokens']:,} / {measured_stats['median_tokens']:,} / {measured_stats['max_tokens']:,}** "
                f"({measured_stats['summary']})"
            )

        if has_valid_key and st.button(
            "🔍 Check Remaining Quota", key="ui_check_quota_btn", use_container_width=True
        ):
            try:
                probe_client = GroqClient(replace(app_cfg, model_name=model_name))
                st.session_state["groq_rate_limit_headers"] = probe_client.fetch_rate_limit_headers(
                    model_name
                )
            except Exception:
                st.session_state["groq_rate_limit_headers"] = {}

        quota_warn_msg = evaluate_quota_warning(
            run_estimate,
            st.session_state.get("groq_rate_limit_headers"),
        )
        if quota_warn_msg:
            st.warning(f"⚠️ {quota_warn_msg}")

        with st.form("new_run_form"):
            new_idea = st.text_area(
                "Product Idea",
                placeholder="e.g. Build an asynchronous URL shortener REST API with SQLite and analytics",
                height=90,
            )
            form_model = st.selectbox(
                "Strong / Default Model",
                options=safe_model_choices,
                index=safe_model_choices.index(model_name)
                if model_name in safe_model_choices
                else 0,
                help="Strong model used for development/debugging (or all stages if routing disabled)",
            )
            require_approvals = st.checkbox(
                "Enable Stage Gate Approvals (--approve-stages)", value=False
            )
            auto_fallback = st.checkbox("Auto-switch fallback model on quota", value=True)
            max_tokens = st.number_input(
                "Max Token Budget", min_value=50000, max_value=2000000, value=500000, step=50000
            )
            submitted = st.form_submit_button(
                "Launch DevFactory AI Run",
                use_container_width=True,
            )
        if active_status == "paused_quota":
            if _is_genuine_quota_pause(active_state):
                st.caption(
                    f"⏸️ Selected run `{selected_run}` is paused for daily quota (use Resume in the main view to continue it, "
                    "or enter a new Product Idea above to launch a fresh run)."
                )
            else:
                st.caption(
                    f"Selected run `{selected_run}` completed all pipeline stages (G1–G6) and is held pending acceptance review."
                )

        if submitted:
            if not new_idea.strip():
                st.warning("Please enter a Product Idea before launching.")
            else:
                raw_slug = "".join(c if c.isalnum() else "_" for c in new_idea.lower()[:28])
                slug = "_".join(part for part in raw_slug.split("_") if part) or "project"
                new_run_id = f"run_{slug}_{int(time.time())}"
                if (base_dir / new_run_id).exists():
                    new_run_id = f"{new_run_id}_{uuid.uuid4().hex[:6]}"
                res = _execute_pipeline_from_ui(
                    idea=new_idea.strip(),
                    run_id=new_run_id,
                    base_dir=base_dir,
                    model_name=form_model,
                    approve_stages=require_approvals,
                    global_max_tokens=int(max_tokens),
                    resume=False,
                    auto_fallback=auto_fallback,
                    use_stage_routing=use_stage_routing,
                    stage_models=stage_override_inputs if use_stage_routing else None,
                )
                if res is not None:
                    st.rerun()

    # 3. Main Stage Pipeline View & Live Status / Quota Summary Header
    st.subheader(f"Pipeline Stage Overview — `{selected_run or 'No Active Run'}`")
    snapshot = build_dashboard_snapshot(base_dir, selected_run)
    active_state = snapshot["state"]
    stages_data = snapshot["stages"]
    metrics = snapshot["metrics"]
    live_status = snapshot["live_status"]
    val_status = snapshot["validation_status"]
    val_summary = snapshot["validation_summary"]

    idea_text = (
        live_status["idea"]
        or "No run selected — enter a Product Idea in the sidebar to launch."
    )
    run_status_raw = live_status["status"].upper()
    stages_passed = len(live_status["completed_stages"])
    total_dur_disp = (
        f"{metrics.total_duration:.4f}s"
        if 0.0 < metrics.total_duration < 0.01
        else f"{metrics.total_duration:.2f}s"
    )
    summary_badge_color = STATUS_COLORS.get(active_status, "#6c757d")

    def _ms_badge(label: str, ok: bool) -> str:
        bg = "#1e4620" if ok else "#2d333b"
        fg = "#56d364" if ok else "#8b949e"
        mark = "✓" if ok else "○"
        return (
            f"<span style='background-color:{bg}; color:{fg}; padding:2px 8px; "
            f"border-radius:4px; font-size:12px; font-weight:600;'>{mark} {label}</span>"
        )

    milestones_list = [
        _ms_badge("Artifacts Generated", bool(val_status["artifacts_generated"])),
        _ms_badge("Startup Verified (G3)", bool(val_status["startup_verified"])),
        _ms_badge("Tests Passed (G4)", bool(val_status["tests_passed"])),
        _ms_badge("Fully Validated (G1–G6)", bool(val_status["fully_validated"])),
    ]
    if val_summary["unsatisfied_req_labels"]:
        req_warn_pill = html.escape(", ".join(val_summary["unsatisfied_req_labels"]))
        milestones_list.append(
            f"<span style='background-color:#3b2f0b; color:#f0b429; border:1px solid #d29922; "
            f"padding:2px 8px; border-radius:4px; font-size:12px; font-weight:600;'>"
            f"Requirement Warning: {req_warn_pill}</span>"
        )
    if val_summary["has_needs_revision"]:
        milestones_list.append(
            "<span style='background-color:#3b2f0b; color:#f0b429; border:1px solid #d29922; "
            "padding:2px 8px; border-radius:4px; font-size:12px; font-weight:600;'>"
            "Review: needs_revision</span>"
        )
    milestones_html = " ".join(milestones_list)

    completed_disp = ", ".join(live_status["completed_stages"]) or "None"
    pending_disp = ", ".join(live_status["pending_stages"]) or "None"
    passed_gates_disp = ", ".join(live_status["passed_gates"]) or "None"
    failed_gates_disp = ", ".join(live_status["failed_gates"]) or "None"

    overview_facts: list[str] = []
    if val_summary["has_test_report"]:
        if val_summary["tests_failed_count"] == 0 and val_summary["tests_total"] > 0:
            overview_facts.append(
                f"<strong>Tests:</strong> {val_summary['tests_passed_count']} PASSED"
            )
        else:
            overview_facts.append(
                f"<strong>Tests:</strong> {val_summary['tests_passed_count']}/{val_summary['tests_total']} PASSED ({val_summary['tests_failed_count']} FAILED)"
            )
        overview_facts.append(f"<strong>Coverage:</strong> {val_summary['coverage_pct']:.2f}%")
    overview_facts.append(f"<strong>Gates:</strong> {html.escape(val_summary['gates_summary'])}")
    if val_summary["unsatisfied_req_labels"]:
        overview_facts.append(
            f"<strong>Requirement Warning:</strong> {html.escape(', '.join(val_summary['unsatisfied_req_labels']))}"
        )
    if val_summary["review_verdict"]:
        overview_facts.append(
            f"<strong>Review:</strong> {html.escape(val_summary['review_verdict'])}"
        )
    overview_facts.append(
        f"<strong>Fully Validated:</strong> {html.escape(val_summary['fully_validated_label'])}"
    )
    overview_facts_html = " &nbsp;|&nbsp; ".join(overview_facts)

    st.markdown(
        f"""
        <div style="background-color: #161b22; border: 1px solid #30363d; border-radius: 8px;
                    padding: 12px 16px; margin-bottom: 14px;">
            <div style="display: flex; flex-wrap: wrap; gap: 16px; align-items: center; justify-content: space-between;">
                <div style="flex: 2 1 320px;">
                    <div style="font-size: 12px; color: #8b949e;">Run ID: <code>{selected_run or "None"}</code> | Current Stage: <code>{live_status["current_stage"]}</code> | Validation: <strong>{val_status["verdict_label"]}</strong></div>
                    <div style="font-size: 14px; color: #f0f6fc; margin-top: 2px;"><strong>Idea:</strong> {idea_text}</div>
                </div>
                <div style="display: flex; gap: 18px; flex-wrap: wrap; align-items: center; font-size: 13px; color: #c9d1d9;">
                    <div>Status: <span style="background-color: {summary_badge_color}; color: #ffffff;
                        padding: 2px 8px; border-radius: 4px; font-weight: 600;">{run_status_raw}</span></div>
                    <div>Stages Passed: <strong>{stages_passed}/{len(STAGES)}</strong></div>
                    <div>Total Tokens: <strong>{metrics.total_tokens:,}</strong></div>
                    <div>Duration: <strong>{total_dur_disp}</strong></div>
                </div>
            </div>
            <div style="margin-top: 8px; font-size: 12px; color: #c9d1d9; line-height: 1.6;">
                <strong>Completed Stages:</strong> {completed_disp} &nbsp;|&nbsp;
                <strong>Pending Stages:</strong> {pending_disp}<br/>
                <strong>Passed Gates:</strong> {passed_gates_disp} &nbsp;|&nbsp;
                <strong>Failed Gates:</strong> {failed_gates_disp} &nbsp;|&nbsp;
                <strong>Safe Resume:</strong> {live_status["resume_reason"]}<br/>
                {overview_facts_html}
            </div>
            <div style="margin-top: 10px; display: flex; flex-wrap: wrap; gap: 8px; align-items: center;">
                {milestones_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if val_summary["has_validation_warning"]:
        warning_parts: list[str] = []
        if val_summary["unsatisfied_req_labels"]:
            warning_parts.append(
                f"Requirement warning: {', '.join(val_summary['unsatisfied_req_labels'])}"
            )
        if val_summary["has_needs_revision"]:
            warning_parts.append(f"Review verdict: {val_summary['review_verdict']}")
        warning_parts.append(f"Fully Validated: {val_summary['fully_validated_label']}")
        st.warning(
            "Validation caveat: Structural gate completion does not imply all requirements are satisfied. "
            + " | ".join(warning_parts)
        )

    if _is_offline_demo_run(active_state):
        st.markdown(
            """
            <div style="background-color: #1c2541; border: 1px solid #17a2b8; border-radius: 6px;
                        padding: 8px 14px; margin-bottom: 12px; color: #e0fbfc; font-size: 13px;">
                <span style="background-color: #17a2b8; color: #ffffff; font-weight: bold;
                             padding: 2px 8px; border-radius: 4px; margin-right: 8px;">
                    Offline demo run (no LLM calls)
                </span>
                Agents were not invoked for this run (0 tokens recorded; deterministic/offline artifacts).
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Render Seven Stage Cards
    stage_cols = st.columns(7)

    for idx, (s_key, s_title, s_gate) in enumerate(STAGES_ORDER):
        with stage_cols[idx]:
            s_info = stages_data.get(s_key, {})
            st_status = s_info.get("status", "pending")
            dur = float(s_info.get("duration", 0.0))
            toks = int(s_info.get("tokens", 0))

            # Honest status badge driven directly by reused / agent_invoked / draft flags
            is_stage_draft = bool(
                s_info.get("artifact_status") == "draft" or s_info.get("draft_artifacts")
            )
            if s_info.get("reused"):
                badge_label = "REUSED"
                badge_color = "#6610f2"
            elif not s_info.get("agent_invoked", False) and st_status == "completed":
                badge_label = "DETERMINISTIC"
                badge_color = "#17a2b8"
            elif not s_info.get("agent_invoked", False) and st_status == "skipped":
                badge_label = "SKIPPED (0 defects)"
                badge_color = "#17a2b8"
            elif is_stage_draft:
                badge_label = f"{st_status.upper()} (DRAFT)"
                badge_color = STATUS_COLORS.get(st_status.lower(), "#6c757d")
            else:
                badge_label = st_status.upper()
                badge_color = STATUS_COLORS.get(st_status.lower(), "#6c757d")

            color = STATUS_COLORS.get(st_status.lower(), "#6c757d")
            dur_disp = f"{dur:.4f}s" if 0.0 < dur < 0.01 else f"{dur:.1f}s"
            stg_model = str(s_info.get("model", "") or "")
            model_line = (
                f"<div style='font-size: 10px; color: #adb5bd; margin-top: 4px;'>{stg_model}</div>"
                if stg_model
                else "<div style='font-size: 10px; color: #6c757d; margin-top: 4px;'>—</div>"
            )

            st.markdown(
                f"""
                <div style="border: 2px solid {color}; border-radius: 8px; padding: 10px;
                            background-color: #1e1e24; text-align: center; min-height: 128px;">
                    <div style="font-weight: bold; font-size: 13px; color: #ffffff;">{s_title}</div>
                    <div style="font-size: 11px; color: #adb5bd; margin-bottom: 6px;">{s_gate}</div>
                    <div style="background-color: {badge_color}; color: #ffffff; font-size: 11px;
                                font-weight: bold; padding: 3px 6px; border-radius: 4px; display: inline-block;">
                        {badge_label}
                    </div>
                    <div style="font-size: 11px; color: #e9ecef; margin-top: 8px;">
                        ⏱ {dur_disp} | 🪙 {toks:,}
                    </div>
                    {model_line}
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # Surface stop reason + Resume control ONCE only (when paused for quota, failed, budget-stopped, or interrupted)
    if active_status in {"paused_quota", "failed", "in_progress", "stopped_budget"}:
        stop_reason = redact_secrets(
            str(
                active_state.get("stop_reason")
                or f"Run stopped at stage `{active_state.get('current_stage', 'unknown')}`."
            )
        )
        show_resume_controls = True
        if active_status == "paused_quota":
            if live_status.get("is_genuine_quota_pause"):
                st.warning(
                    "Groq daily token quota reached. Completed stages are saved. Resume later, or resume with another model."
                )
            else:
                st.info(
                    f"All pipeline stages completed (G1–G6); run is held pending acceptance review (`{active_status.upper()}`)."
                )
                show_resume_controls = False
            if stop_reason:
                st.caption(stop_reason)
        elif active_status == "stopped_budget":
            st.warning(f"**Run {active_status.upper()}**: {stop_reason}")
        else:
            st.error(f"**Run {active_status.upper()}**: {stop_reason}")

        if show_resume_controls:
            curr_stg_model = str(
                stages_data.get(active_state.get("current_stage", ""), {}).get("model", "") or ""
            )
            default_resume_model = curr_stg_model or model_name
            if st.session_state.get("_ui_resume_active_run") != selected_run:
                st.session_state["_ui_resume_active_run"] = selected_run
                st.session_state["ui_resume_model_input"] = default_resume_model
                st.session_state["ui_resume_safe_model"] = (
                    default_resume_model if default_resume_model in SAFE_MODELS else SAFE_MODELS[0]
                )
            elif "ui_resume_model_input" not in st.session_state:
                st.session_state["ui_resume_model_input"] = default_resume_model

            res_col1, res_col2, res_col3 = st.columns([1.6, 1.4, 1.2])
            with res_col3:
                st.selectbox(
                    "Safe Model Choices",
                    options=list(SAFE_MODELS),
                    key="ui_resume_safe_model",
                    on_change=_sync_resume_model_from_choice,
                    help="Select a safe Groq model from config to update Resume Model",
                )
            with res_col2:
                resume_model = st.text_input(
                    "Resume Model",
                    key="ui_resume_model_input",
                    help="Prefilled with current model; selecting Safe Model Choices updates this value",
                )
            chosen_resume_model = resume_model.strip() or default_resume_model
            with res_col1:
                if st.button(
                    "🔄 Resume Run (--resume)",
                    key="ui_resume_failed_btn",
                    disabled=not live_status["can_resume"],
                ):
                    res = _execute_pipeline_from_ui(
                        idea=idea_text,
                        run_id=selected_run,
                        base_dir=base_dir,
                        model_name=chosen_resume_model,
                        approve_stages=False,
                        global_max_tokens=500000,
                        resume=True,
                        use_stage_routing=False,
                    )
                    if res is not None:
                        st.rerun()
                if live_status.get("is_locked") and run_dir is not None:
                    if st.button("🛑 Cancel Run", key="ui_cancel_run_btn"):
                        cancel_run_process(run_dir)
                        st.rerun()

    # 4. Human Stage Approval Gate Controls (Real Approve / Reject)
    # Check if run stopped at human approval or has pending approval state
    is_paused_approval = (
        active_state.get("status") == "stopped_approval"
        or "stopped at human approval" in str(active_state.get("stop_reason", "")).lower()
    )

    if is_paused_approval and selected_run and active_run_dir is not None:
        st.warning(
            "⚠️ **Human Approval Gate Action Required**: Pipeline is paused awaiting your review."
        )
        current_stage = active_state.get("current_stage", "requirements")
        summary_filename = "requirements.md" if current_stage == "requirements" else "design.md"
        summary_path = active_run_dir / "artifacts" / summary_filename
        summary_content = (
            summary_path.read_text(encoding="utf-8")
            if summary_path.exists()
            else "No artifact preview found."
        )

        st.text_area(
            f"Artifact Preview ({summary_filename})",
            value=summary_content[:2000],
            height=160,
            disabled=True,
            key=f"approval_preview_{selected_run or 'none'}_{current_stage}",
        )

        appr_col1, appr_col2, _ = st.columns([1, 1, 3])
        with appr_col1:
            if st.button("✅ Approve Gate", key="ui_approve_btn", use_container_width=True):
                # Real approval: Resume pipeline with approve_stages=False to proceed past gate
                logger = EventLogger(run_id=selected_run, base_dir=base_dir)
                logger.log(
                    stage=current_stage,
                    agent="HumanReviewer",
                    event_type="approval_human_accepted",
                    details={"stage": current_stage, "action": "approved_by_dashboard"},
                )
                res = _execute_pipeline_from_ui(
                    idea=idea_text,
                    run_id=selected_run,
                    base_dir=base_dir,
                    model_name=model_name,
                    approve_stages=False,
                    global_max_tokens=500000,
                    resume=True,
                )
                if res is not None:
                    st.rerun()

        with appr_col2:
            if st.button("❌ Reject Gate", key="ui_reject_btn", use_container_width=True):
                logger = EventLogger(run_id=selected_run, base_dir=base_dir)
                logger.log(
                    stage=current_stage,
                    agent="HumanReviewer",
                    event_type="approval_human_rejected",
                    details={"stage": current_stage, "action": "rejected_by_dashboard"},
                )
                active_state["status"] = "stopped_approval"
                active_state["stop_reason"] = (
                    f"Stage '{current_stage}' explicitly rejected by user in dashboard."
                )
                with open(active_run_dir / "state.json", "w", encoding="utf-8") as f:
                    json.dump(active_state, f, indent=2)
                st.error(f"Stage {current_stage} rejected.")
                st.rerun()

    # 5. Performance & Resource Metrics Panel (rendered once above artifact tabs)
    st.subheader("📊 Performance & Resource Metrics")

    m_col1, m_col2, m_col3, m_col4, m_col5 = st.columns(5)
    m_col1.metric("Total Tokens", f"{metrics.total_tokens:,}")
    m_col2.metric("Total Duration", total_dur_disp)
    m_col3.metric("Iterations", metrics.total_iterations)
    m_col4.metric("Correction Attempts", metrics.total_correction_attempts)
    m_col5.metric("Tool Calls", metrics.total_tool_calls)

    def _render_stage_bar_chart(df: pd.DataFrame) -> None:
        """Pass horizontal/sort options only when supported by the active Streamlit version."""
        chart_kwargs: dict[str, Any] = {}
        try:
            params = inspect.signature(st.bar_chart).parameters
            if "horizontal" in params:
                chart_kwargs["horizontal"] = True
            if "sort" in params:
                chart_kwargs["sort"] = False
        except Exception:
            pass
        st.bar_chart(df, **chart_kwargs)

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("##### Tokens per Stage")
        token_rows = [
            {
                "Stage": _SHORT_STAGE_LABELS.get(s_name, s_name),
                "Tokens": sm.total_tokens,
            }
            for s_name, sm in metrics.stages.items()
            if sm.total_tokens > 0
        ]
        if token_rows:
            df_tokens = pd.DataFrame(token_rows).set_index("Stage")
            _render_stage_bar_chart(df_tokens)
        else:
            st.info("No token consumption recorded for stages.")

    with chart_col2:
        st.markdown("##### Execution Duration (s) per Stage")
        time_rows = [
            {
                "Stage": _SHORT_STAGE_LABELS.get(s_name, s_name),
                "Duration (s)": round(sm.duration, 4),
            }
            for s_name, sm in metrics.stages.items()
            if sm.duration > 0.0
        ]
        if time_rows:
            df_time = pd.DataFrame(time_rows).set_index("Stage")
            _render_stage_bar_chart(df_time)
        else:
            st.info("No duration recorded for stages.")

    stage_model_rows = [
        {
            "Stage": _SHORT_STAGE_LABELS.get(s_name, s_name),
            "Agent": sm.agent,
            "Model": sm.model or "—",
            "Status": sm.status,
            "Tokens": sm.total_tokens,
            "Duration (s)": round(sm.duration, 4),
        }
        for s_name, sm in metrics.stages.items()
        if sm.agent_invoked
        or sm.total_tokens > 0
        or sm.duration > 0.0
        or sm.status != "pending"
        or sm.model
    ]
    if stage_model_rows:
        with st.expander("🤖 Model & Resource Usage per Stage", expanded=True):
            st.dataframe(pd.DataFrame(stage_model_rows), use_container_width=True, hide_index=True)

    st.markdown("---")

    # 6. Seven Artifact Tabs (strictly scoped to active snapshot)
    tab_req, tab_des, tab_code, tab_tests, tab_rev, tab_docs, tab_trace = st.tabs(
        [
            "📋 Requirements",
            "📐 Design",
            "💻 Code",
            "🧪 Tests & Coverage",
            "🔍 Review",
            "📚 Docs",
            "🔗 Traceability",
        ]
    )

    proj_dir = snapshot["proj_dir"]

    def _render_text_art(art: dict[str, Any], target_stages: tuple[str, ...]) -> None:
        if art["status"] == "missing":
            st.info(_context_empty_message(art["path"], active_state, target_stages))
        elif art["status"] == "invalid":
            st.warning(f"⚠️ Invalid artifact: {art['error']}")
            if art.get("content"):
                st.text(art["content"])
        else:
            st.markdown(art["content"])

    def _render_json_art(art: dict[str, Any], target_stages: tuple[str, ...]) -> None:
        if art["status"] == "missing":
            st.info(_context_empty_message(art["path"], active_state, target_stages))
        elif art["status"] == "invalid":
            st.warning(f"⚠️ Invalid artifact: {art['error']}")
            if art.get("raw"):
                st.text(art["raw"])
        else:
            try:
                st.json(art["data"])
            except Exception:
                st.text(art.get("raw", ""))

    # Tab 1: Requirements
    with tab_req:
        st.subheader("Requirements Specification (Gate G1)")
        req_snap = snapshot["requirements"]
        req_md_art = req_snap["md"]
        req_json_art = req_snap["json"]
        g1_label, g1_detail = req_snap["gate"]
        st.caption(f"**{g1_label}** — {g1_detail}")

        req_draft, req_g1_passed, _ = _stage_artifact_state(stages_data, "requirements")
        if (req_draft or not req_g1_passed) and (req_md_art["exists"] or req_json_art["exists"]):
            st.warning("⚠️ Draft (Gate G1 not passed) — `requirements` did not pass Gate G1 yet.")
        req_pause_msg = _stage_pause_guidance(
            active_state, ("requirements",), [req_md_art, req_json_art]
        )
        if req_pause_msg and (req_md_art["exists"] or req_json_art["exists"]):
            st.info(req_pause_msg)

        col_req1, col_req2 = st.columns([1, 1])
        with col_req1:
            req_md_heading = (
                "#### Document (`requirements.md`) — Draft (Gate G1 not passed)"
                if (req_md_art["exists"] and not req_g1_passed)
                else "#### Document (`requirements.md`)"
            )
            st.markdown(req_md_heading)
            _render_text_art(req_md_art, ("requirements",))

        with col_req2:
            req_json_heading = (
                "#### Schema (`requirements.json`) — Draft (Gate G1 not passed)"
                if (req_json_art["exists"] and not req_g1_passed)
                else "#### Schema (`requirements.json`)"
            )
            st.markdown(req_json_heading)
            _render_json_art(req_json_art, ("requirements",))

    # Tab 2: Design
    with tab_des:
        st.subheader("Architecture Design & Manifest (Gate G2)")
        des_snap = snapshot["design"]
        des_md_art = des_snap["md"]
        man_json_art = des_snap["json"]
        g2_label, g2_detail = des_snap["gate"]
        st.caption(f"**{g2_label}** — {g2_detail}")

        des_draft, des_g2_passed, _ = _stage_artifact_state(stages_data, "design")
        if (des_draft or not des_g2_passed) and (des_md_art["exists"] or man_json_art["exists"]):
            st.warning("⚠️ Draft (Gate G2 not passed) — `design` did not pass Gate G2 yet.")
        des_pause_msg = _stage_pause_guidance(active_state, ("design",), [des_md_art, man_json_art])
        if des_pause_msg and (des_md_art["exists"] or man_json_art["exists"]):
            st.info(des_pause_msg)

        col_des1, col_des2 = st.columns([1, 1])
        with col_des1:
            st.markdown(
                "#### Design Architecture (`design.md`) — Draft (Gate G2 not passed)"
                if (des_md_art["exists"] and not des_g2_passed)
                else "#### Design Architecture (`design.md`)"
            )
            _render_text_art(des_md_art, ("design",))

        with col_des2:
            st.markdown(
                "#### Design Manifest (`manifest.json`) — Draft (Gate G2 not passed)"
                if (man_json_art["exists"] and not des_g2_passed)
                else "#### Design Manifest (`manifest.json`)"
            )
            _render_json_art(man_json_art, ("design",))

    # Tab 3: Code
    with tab_code:
        st.subheader("Generated Project Source Tree & Viewer (Gate G3)")
        code_snap = snapshot["code"]
        g3_label, g3_detail = code_snap["gate"]
        st.caption(f"**{g3_label}** — {g3_detail}")
        code_draft, code_g3_passed, _ = _stage_artifact_state(
            stages_data, "development", "debugging"
        )

        file_options = code_snap["files"]
        if file_options:
            if code_snap["status"] == "invalid":
                st.warning(
                    "⚠️ Invalid source file(s): " + "; ".join(code_snap["syntax_errors"])
                )
            elif code_draft or not code_g3_passed:
                st.warning(
                    "⚠️ Draft (Gate G3 not passed) — generated source code has not passed Gate G3 yet."
                )
            code_pause_msg = _stage_pause_guidance(
                active_state,
                ("development",),
                [{"path": "project/src/", "status": code_snap["status"]}],
            )
            if code_pause_msg:
                st.info(code_pause_msg)

            if code_snap["tree"]:
                st.markdown("##### Project Source Tree")
                st.code(code_snap["tree"], language="text")

            selected_file_rel = st.selectbox(
                "Select Source File to Inspect",
                options=file_options,
                key=f"code_viewer_select_{selected_run or 'none'}",
            )
            target_file_path = proj_dir / selected_file_rel

            col_c1, col_c2 = st.columns([3, 1])
            with col_c1:
                code_text = target_file_path.read_text(encoding="utf-8", errors="replace")
                st.code(
                    code_text,
                    language=_code_language_for_path(selected_file_rel),
                    line_numbers=True,
                )
            with col_c2:
                st.markdown("##### File Details")
                st.write(f"**Path**: `project/{selected_file_rel}`")
                st.write(f"**Lines**: {len(code_text.splitlines())}")
                st.write(f"**Size**: {target_file_path.stat().st_size} bytes")
        else:
            st.info(_context_empty_message("project/src/", active_state, ("development",)))

    # Tab 4: Tests and Coverage
    with tab_tests:
        st.subheader("Test Execution & Coverage Analysis (Gate G4)")
        tests_snap = snapshot["tests"]
        tr_art = tests_snap["report"]
        test_opts = tests_snap["files"]
        g4_label, g4_detail = tests_snap["gate"]
        st.caption(f"**{g4_label}** — {g4_detail}")
        tests_draft, tests_passed_gate, _ = _stage_artifact_state(
            stages_data, "testing", "debugging"
        )
        tests_pause_msg = _stage_pause_guidance(
            active_state,
            ("testing", "debugging"),
            [
                tr_art,
                {
                    "path": "project/tests/",
                    "status": "completed" if (test_opts and tests_passed_gate) else ("draft" if test_opts else "missing"),
                },
            ],
        )
        if tests_pause_msg and (tr_art["exists"] or test_opts):
            st.info(tests_pause_msg)

        if tr_art["status"] == "missing":
            st.info(
                _context_empty_message("artifacts/test_report.json", active_state, ("testing", "debugging"))
            )
        elif tr_art["status"] == "invalid":
            st.warning(f"⚠️ Invalid artifact: {tr_art['error']}")
            if tr_art.get("raw"):
                st.text(tr_art["raw"])
        else:
            if tests_draft or not tests_passed_gate:
                st.warning(
                    "⚠️ Draft (Gate G4 not passed) — test artifacts have not passed Gate G4 yet."
                )
            tr_data = tr_art["data"] or {}
            col_t1, col_t2, col_t3, col_t4, col_t5 = st.columns(5)
            col_t1.metric("Total Tests", tr_data.get("total", 0))
            col_t2.metric("Passed Tests", tr_data.get("passed", 0))
            col_t3.metric("Failed Tests", tr_data.get("failed", 0))
            col_t4.metric("Skipped Tests", tr_data.get("skipped", 0))
            col_t5.metric("Coverage %", f"{float(tr_data.get('coverage', 0.0)):.2f}%")

            st.markdown(f"**Summary**: {tr_data.get('summary', 'No summary')}")
            htmlcov_index = proj_dir / "htmlcov" / "index.html"
            if htmlcov_index.is_file():
                st.caption("HTML Coverage Report: `project/htmlcov/index.html`")

            failures = tr_data.get("failures", [])
            if failures:
                st.warning(f"❌ Detected {len(failures)} Failing Test(s):")
                for fl in failures:
                    st.markdown(f"- **`{fl.get('test')}`**")
                    st.code(
                        fl.get("traceback_summary") or fl.get("traceback", ""), language="text"
                    )
            elif tests_draft or not tests_passed_gate or int(tr_data.get("total", 0) or 0) <= 0:
                st.warning("⚠️ Draft test report — Gate G4 not passed yet.")
            else:
                st.success("All pytest tests passed successfully.")
                if val_summary["unsatisfied_reqs"]:
                    has_r006 = any(
                        str(r.get("requirement_id", "")).upper() == "R-006"
                        for r in val_summary["unsatisfied_reqs"]
                    )
                    summary_blob = (
                        f"{tr_data.get('summary', '')} {val_summary.get('review_summary_text', '')}"
                    )
                    if has_r006 and (
                        "187.53" in summary_blob
                        or selected_run == "run_build_an_asynchronous_url_s_1796143548"
                    ):
                        st.warning(
                            "R-006 remains UNSATISFIED. The 187.53 ms warm-connection result was not independently verified and does not establish full acceptance."
                        )
                    else:
                        st.warning(
                            f"Requirement acceptance warning: {', '.join(val_summary['unsatisfied_req_labels'])}. Pytest passes alone do not establish full acceptance."
                        )

        if test_opts:
            st.markdown("#### Test Suite Source Code")
            selected_test_file = st.selectbox(
                "Select Test File",
                options=test_opts,
                key=f"test_suite_viewer_{selected_run or 'none'}",
            )
            st.caption(f"Path: `project/{selected_test_file}`")
            st.code(
                (proj_dir / selected_test_file).read_text(encoding="utf-8", errors="replace"),
                language="python",
                line_numbers=True,
            )
        elif tr_art["status"] == "missing":
            st.caption("Missing test files under `project/tests/`.")

    # Tab 5: Review
    with tab_rev:
        st.subheader("Static Security & Maintainability Review (Gate G5)")
        rev_snap = snapshot["review"]
        rev_json_art = rev_snap["json"]
        rev_md_art = rev_snap["md"]
        g5_label, g5_detail = rev_snap["gate"]
        st.caption(f"**{g5_label}** — {g5_detail}")
        rev_draft, rev_passed_gate, _ = _stage_artifact_state(stages_data, "review")

        if (rev_draft or not rev_passed_gate) and (rev_json_art["exists"] or rev_md_art["exists"]):
            st.warning(
                "⚠️ Draft (Gate G5 not passed) — review artifacts have not passed Gate G5 yet."
            )
        rev_pause_msg = _stage_pause_guidance(
            active_state, ("review",), [rev_json_art, rev_md_art]
        )
        if rev_pause_msg and (rev_json_art["exists"] or rev_md_art["exists"]):
            st.info(rev_pause_msg)

        if rev_json_art["status"] == "missing":
            st.info(_context_empty_message("artifacts/review.json", active_state, ("review",)))
        elif rev_json_art["status"] == "invalid":
            st.warning(f"⚠️ Invalid artifact: {rev_json_art['error']}")
            if rev_json_art.get("raw"):
                st.text(rev_json_art["raw"])
        else:
            rdata = rev_json_art["data"] or {}
            review_verdict = str(rdata.get("verdict") or "unknown").strip()
            findings = rdata.get("findings", [])
            crit = sum(1 for f in findings if str(f.get("severity")).lower() == "critical")
            maj = sum(1 for f in findings if str(f.get("severity")).lower() == "major")
            mnr = sum(1 for f in findings if str(f.get("severity")).lower() == "minor")
            info_cnt = sum(
                1 for f in findings if str(f.get("severity")).lower() in {"info", "informational"}
            )

            col_r0, col_r1, col_r2, col_r3, col_r4 = st.columns(5)
            col_r0.metric("Review Verdict", review_verdict)
            col_r1.metric("Critical", crit)
            col_r2.metric("Major", maj)
            col_r3.metric("Minor", mnr)
            col_r4.metric("Informational", info_cnt)

            if review_verdict.lower() == "needs_revision":
                st.warning(
                    "Review verdict is needs_revision: open findings remain unresolved for full acceptance."
                )

            if findings:
                st.markdown("#### Detailed Findings")
                finding_rows = []
                for f in findings:
                    if not isinstance(f, dict):
                        continue
                    status_display, sev_display = _derive_finding_status_fields(f)
                    finding_rows.append(
                        {
                            "ID": f.get("id", ""),
                            "Status": status_display,
                            "Severity": sev_display,
                            "Category": f.get("category", ""),
                            "File": f.get("file", ""),
                            "Line": f.get("line", ""),
                            "Description": f.get("description", ""),
                            "Recommendation": f.get("recommendation", ""),
                        }
                    )
                st.dataframe(pd.DataFrame(finding_rows), use_container_width=True, hide_index=True)
            elif rev_draft or not rev_passed_gate or str(rdata.get("verdict", "")).lower() == "fail":
                st.warning("⚠️ Draft review artifact — Gate G5 not passed yet.")
            else:
                st.success("Zero security or maintainability issues detected (Clean scan).")

            st.markdown("#### Structured Review (`review.json`)")
            st.json(rdata)

        st.markdown("#### Readable Review Report (`review.md`)")
        if rev_md_art["status"] == "missing":
            st.info(_context_empty_message("artifacts/review.md", active_state, ("review",)))
        elif rev_md_art["status"] == "invalid":
            st.warning(f"⚠️ Invalid artifact: {rev_md_art['error']}")
        else:
            st.markdown(rev_md_art["content"])

    # Tab 6: Docs
    with tab_docs:
        st.subheader("Project Documentation (Gate G6)")
        docs_snap = snapshot["docs"]
        readme_art = docs_snap["readme"]
        arch_art = docs_snap["architecture"]
        extra_docs = docs_snap["extras"]
        g6_label, g6_detail = docs_snap["gate"]
        st.caption(f"**{g6_label}** — {g6_detail}")
        docs_draft, docs_g6_passed, _ = _stage_artifact_state(stages_data, "documentation")
        if (docs_draft or not docs_g6_passed) and (
            readme_art["exists"] or arch_art["exists"] or extra_docs
        ):
            st.warning("⚠️ Draft (Gate G6 not passed) — documentation has not passed Gate G6 yet.")
        docs_pause_msg = _stage_pause_guidance(
            active_state, ("documentation",), [readme_art, arch_art]
        )
        if docs_pause_msg and (readme_art["exists"] or arch_art["exists"]):
            st.info(docs_pause_msg)

        doc_tabs_labels = ["README.md", "docs/ARCHITECTURE.md"]
        if extra_docs:
            doc_tabs_labels.append(f"Other Docs ({len(extra_docs)})")
        doc_subtabs = st.tabs(doc_tabs_labels)

        with doc_subtabs[0]:
            _render_text_art(readme_art, ("documentation",))
        with doc_subtabs[1]:
            _render_text_art(arch_art, ("documentation",))
        if extra_docs:
            with doc_subtabs[2]:
                extra_map = {a["path"]: a for a in extra_docs}
                chosen_doc = st.selectbox(
                    "Select Documentation File",
                    options=list(extra_map.keys()),
                    key=f"docs_extra_viewer_{selected_run or 'none'}",
                )
                chosen_art = extra_map[chosen_doc]
                if chosen_art["status"] == "invalid":
                    st.warning(f"⚠️ Invalid artifact: {chosen_art['error']}")
                else:
                    st.markdown(chosen_art["content"])

    # Tab 7: Traceability
    with tab_trace:
        st.subheader("End-to-End Requirement Traceability Matrix")
        trace_snap = snapshot["traceability"]
        trace_json_art = trace_snap["json"]
        trace_md_art = trace_snap["md"]

        if trace_json_art["status"] == "missing" and trace_md_art["status"] == "missing":
            st.info(
                _context_empty_message(
                    "artifacts/traceability.json & artifacts/traceability.md",
                    active_state,
                    ("documentation", "review", "testing"),
                )
            )
        else:
            st.markdown("#### Requirement-to-Code-to-Test Matrix (`traceability.json`)")
            if trace_json_art["status"] == "missing":
                st.info(
                    _context_empty_message(
                        "artifacts/traceability.json",
                        active_state,
                        ("documentation", "review", "testing"),
                    )
                )
            elif trace_json_art["status"] == "invalid":
                st.warning(f"⚠️ Invalid artifact: {trace_json_art['error']}")
                if trace_json_art.get("raw"):
                    st.text(trace_json_art["raw"])
            else:
                t_entries = trace_json_art["data"] or []
                total_reqs = len([e for e in t_entries if isinstance(e, dict)])
                passed_req_count = sum(
                    1
                    for e in t_entries
                    if isinstance(e, dict) and str(e.get("status", "")).upper() == "PASSED"
                )
                unsat_entries = [
                    e
                    for e in t_entries
                    if isinstance(e, dict)
                    and str(e.get("status", "")).upper()
                    in {"UNSATISFIED", "FAILED", "FAILED_BENCHMARK", "UNVERIFIED"}
                ]
                unsat_req_count = len(unsat_entries)

                col_tr1, col_tr2, col_tr3 = st.columns(3)
                col_tr1.metric("Total Requirements", total_reqs)
                col_tr2.metric("Passed Requirements", passed_req_count)
                col_tr3.metric("Unsatisfied Requirements", unsat_req_count)

                if unsat_entries:
                    unsat_labels = [
                        f"{e.get('requirement_id', 'REQ')}: {str(e.get('status', '')).upper()}"
                        for e in unsat_entries
                    ]
                    st.warning(f"Requirement status alert — {', '.join(unsat_labels)}")

                rows = []
                for entry in t_entries:
                    if not isinstance(entry, dict):
                        continue
                    tests_str = ", ".join(entry.get("tests", [])) or "None"
                    tfiles_val = entry.get("test_files") or []
                    tfiles_str = (
                        ", ".join(tfiles_val) if isinstance(tfiles_val, list) else str(tfiles_val)
                    ) or "None"
                    mods_val = entry.get("design_modules") or entry.get("design_module")
                    srcs_val = entry.get("source_files") or entry.get("source_file")
                    mods_str = (
                        ", ".join(mods_val) if isinstance(mods_val, list) else (mods_val or "-")
                    )
                    srcs_str = (
                        ", ".join(srcs_val) if isinstance(srcs_val, list) else (srcs_val or "-")
                    )
                    rows.append(
                        {
                            "Requirement ID": entry.get("requirement_id"),
                            "Title": entry.get("title"),
                            "Priority": entry.get("priority"),
                            "Design Modules": mods_str,
                            "Source Files": srcs_str,
                            "Test Files": tfiles_str,
                            "Test Cases": tests_str,
                            "Status": entry.get("status"),
                        }
                    )
                if rows:
                    trace_df = pd.DataFrame(rows)

                    def _highlight_unsatisfied_row(row: pd.Series) -> list[str]:
                        st_val = str(row.get("Status", "")).upper()
                        if st_val in {"UNSATISFIED", "FAILED", "FAILED_BENCHMARK", "UNVERIFIED"}:
                            return [
                                "background-color: rgba(210, 153, 34, 0.22); "
                                "color: #ffd166; font-weight: 600;"
                                for _ in row
                            ]
                        return ["" for _ in row]

                    try:
                        trace_display: Any = trace_df.style.apply(
                            _highlight_unsatisfied_row, axis=1
                        )
                    except Exception:
                        trace_display = trace_df
                    st.dataframe(trace_display, use_container_width=True, hide_index=True)
                st.json(t_entries)

            st.markdown("#### Traceability Report (`traceability.md`)")
            _render_text_art(trace_md_art, ("documentation", "review", "testing"))

    st.markdown("---")

    # 7. Collapsible Live Event Log below tabs
    with st.expander("📜 Live Event Log (`events.jsonl`)", expanded=False):
        col_ev_head, col_ev_btn = st.columns([5, 1])
        with col_ev_btn:
            if st.button(
                "🔄 Refresh Events",
                key=f"refresh_events_btn_{selected_run or 'none'}",
                use_container_width=True,
            ):
                st.rerun()

        events = snapshot["events"]
        if events:
            event_rows = []
            for ev in reversed(events):
                event_rows.append(
                    {
                        "Timestamp": ev.get("timestamp", ""),
                        "Stage": ev.get("stage", ""),
                        "Agent": ev.get("agent", ""),
                        "Event Type": ev.get("event_type", ""),
                        "Details": redact_secrets(json.dumps(ev.get("details", {}))),
                    }
                )
            events_df = pd.DataFrame(event_rows)
            st.dataframe(events_df, use_container_width=True, height=320)
        else:
            st.info("No events logged in `events.jsonl` yet.")


if __name__ == "__main__":
    main()
