"""
devfactory/ui/app.py
====================

DevFactory AI - Agentic Software Factory Live Dashboard
Streamlit-based visual interface for monitoring multi-agent SDLC pipelines,
reviewing artifacts, inspecting real-time events, and managing quality gate approvals.
"""

import io
import json
import os
import sys
import time
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from agent.llm_client import GroqClient
from config import (
    DEFAULT_MODEL,
    PLACEHOLDER_KEY,
    SAFE_MODELS,
    STAGE_MODEL_ROUTING,
    ConfigurationError,
    get_stage_model_map,
    load_config,
)
from devfactory.artifacts.store import ArtifactStore
from devfactory.observability.cost_estimator import estimate_run_token_range, evaluate_quota_warning
from devfactory.observability.events import EventLogger
from devfactory.observability.metrics import RunMetrics, collect_run_metrics
from devfactory.observability.redaction import redact_secrets, sanitize_data
from devfactory.orchestrator.pipeline import FactoryPipeline, PipelineConfig
from devfactory.orchestrator.state import STAGES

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

def get_runs_list(base_dir: Path) -> list[str]:
    """Scan base_dir for directories containing state.json."""
    if not base_dir.exists():
        return []
    runs = [
        d.name
        for d in base_dir.iterdir()
        if d.is_dir() and (d / "state.json").exists()
    ]
    runs.sort(
        key=lambda name: (base_dir / name / "state.json").stat().st_mtime,
        reverse=True
    )
    return runs


def load_run_state(run_dir: Path) -> dict[str, Any]:
    state_file = run_dir / "state.json"
    if not state_file.exists():
        return {}
    try:
        with open(state_file, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def load_run_events(run_dir: Path) -> list[dict[str, Any]]:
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


def create_project_zip(project_dir: Path) -> bytes:
    """Pack project directory into an in-memory zip archive."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        if project_dir.exists():
            for root, _, files in os.walk(project_dir):
                root_parts = Path(root).parts
                if any(skip in root_parts for skip in (".ruff_cache", "__pycache__", ".pytest_cache", ".venv", "venv")):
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
    return bool(state_data) and str(state_data.get("status", "")).lower() == "completed" and not _run_has_llm_usage(state_data)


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
        if art_status == "draft" or d_files or (st_status in {"paused_quota", "failed", "in_progress"} and s_info.get("gate_passed") is not True):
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


def _context_empty_message(
    artifact_label: str,
    active_state: dict[str, Any],
    target_stages: tuple[str, ...],
) -> str:
    """Return a context-aware message explaining why an artifact has not been generated yet."""
    if not active_state:
        return f"Not generated yet: `{artifact_label}` stage pending."
    run_status = str(active_state.get("status", "pending")).lower()
    curr_stage = str(active_state.get("current_stage", "") or "unknown").lower()
    stages_data = active_state.get("stages", {}) or {}

    for s_name in target_stages:
        s_info = stages_data.get(s_name, {})
        if isinstance(s_info, dict) and str(s_info.get("status", "")).lower() == "skipped":
            reason = s_info.get("gate_message") or "0 defects"
            return f"Not generated: `{s_name}` stage skipped ({reason})."

    if run_status == "paused_quota":
        return f"Not generated: the run paused in the {curr_stage} stage (Groq daily quota reached)."
    if run_status == "failed":
        return f"Not generated: the run failed in the {curr_stage} stage."
    if run_status == "stopped_approval":
        return f"Not generated: the run is paused awaiting approval at the {curr_stage} stage."
    if run_status == "stopped_budget":
        return f"Not generated: the run stopped in the {curr_stage} stage (token budget reached)."
    if run_status == "completed":
        return f"Not generated: `{artifact_label}` was not created during this run."
    if curr_stage in target_stages and run_status == "in_progress":
        return f"Not generated yet: `{curr_stage}` stage in progress."
    return "Not generated yet: stage pending."


def _sync_resume_model_from_choice() -> None:
    """Update the Resume Model text input when a Safe Model Choices item is picked."""
    chosen = st.session_state.get("ui_resume_safe_model")
    if chosen:
        st.session_state["ui_resume_model_input"] = chosen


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
) -> Any | None:
    """Validate .env credentials, run FactoryPipeline with live progress, and record outcome."""
    app_cfg = load_config(strict_api_key=False)
    try:
        app_cfg.validate_api_key()
    except ConfigurationError as exc:
        st.error(f"Cannot start live pipeline: {exc}")
        return None

    active_model = model_name or app_cfg.model_name
    store = ArtifactStore(run_id=run_id, base_dir=base_dir)
    status_box = st.status(f"Running DevFactory pipeline for `{run_id}`...", expanded=True)

    def _ui_stage_cb(stage_name: str, action: str, details: dict[str, Any]) -> None:
        if action in ("start", "started"):
            status_box.write(f"⏳ Running `{stage_name}`...")
        elif action == "completed":
            toks = int(details.get("tokens", 0))
            dur = float(details.get("duration", 0.0))
            status_box.write(f"✅ `{stage_name}` passed ({toks:,} tokens, {dur:.1f}s)")
        elif action == "reused":
            status_box.write(f"↻ `{stage_name}` reused (--resume)")
        elif action == "fallback_model_attempt":
            fm = details.get("from_model", "")
            tm = details.get("to_model", "")
            status_box.write(f"🔄 Daily quota hit on `{fm}` in `{stage_name}`; retrying with fallback `{tm}`...")
        elif action == "paused_quota":
            err = redact_secrets(str(details.get("error", "Groq daily token quota exceeded")))
            status_box.write(f"⏸️ `{stage_name}` paused (daily quota): {err}")
        elif action == "failed":
            err = redact_secrets(str(details.get("error", "Failed")))
            status_box.write(f"❌ `{stage_name}` failed: {err}")

    run_cfg = replace(app_cfg, model_name=active_model)
    llm_client = GroqClient(run_cfg)
    ui_approval_cb = (lambda _stg, _sum: "pause") if approve_stages else None
    cfg = PipelineConfig(
        idea=idea,
        run_id=run_id,
        resume=resume,
        approve_stages=approve_stages,
        approval_callback=ui_approval_cb,
        global_max_tokens=int(global_max_tokens),
        reuse_existing=False,
        model_name=run_cfg.model_name,
        auto_fallback=auto_fallback,
        use_stage_routing=use_stage_routing,
        stage_models=dict(stage_models or {}),
        stage_callback=_ui_stage_cb,
    )
    pipeline = FactoryPipeline(config=cfg, store=store, app_config=run_cfg, llm_client=llm_client)
    res_state = pipeline.run()
    if getattr(llm_client, "last_rate_limit", None):
        st.session_state["groq_rate_limit_headers"] = dict(llm_client.last_rate_limit)

    final_status = str(res_state.status).lower()
    if final_status == "completed":
        status_box.update(label=f"✅ `{run_id}` completed ({res_state.total_tokens:,} tokens)", state="complete")
        st.session_state["ui_flash"] = ("success", f"Pipeline completed for `{run_id}` ({res_state.total_tokens:,} tokens, {res_state.total_duration:.1f}s).")
    elif final_status == "paused_quota":
        status_box.update(label=f"⏸️ `{run_id}` paused (Groq daily token quota reached)", state="complete")
    elif final_status == "stopped_approval":
        status_box.update(label=f"⏸️ `{run_id}` awaiting human gate approval", state="complete")
    else:
        status_box.update(label=f"❌ `{run_id}` {final_status}", state="error")

    st.session_state["pending_selected_run"] = run_id
    return res_state


# ---------------------------------------------------------------------------
# Streamlit Application
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(
        page_title="DevFactory AI — Agentic Software Factory",
        page_icon="🏭",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    base_dir = Path("runs").resolve()
    base_dir.mkdir(parents=True, exist_ok=True)

    # Load fresh configuration from .env cleanly (never exposing secrets)
    app_cfg = load_config(strict_api_key=False)
    has_valid_key = bool(
        app_cfg.groq_api_key
        and app_cfg.groq_api_key != PLACEHOLDER_KEY
        and (app_cfg.groq_api_key.startswith("gsk_") or app_cfg.groq_api_key.startswith("mock"))
    )

    # 1. Mandatory LIVE RUN Banner (No Mock Mode)
    model_name = os.getenv("GROQ_MODEL", app_cfg.model_name or DEFAULT_MODEL)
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
        unsafe_allow_html=True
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
            st.error("⚠️ GROQ_API_KEY missing or placeholder in .env")

        runs = get_runs_list(base_dir)
        pending_run = st.session_state.pop("pending_selected_run", None)

        st.subheader("Run History")
        if runs:
            if pending_run and pending_run in runs:
                st.session_state["selected_run_picker"] = pending_run
            elif (
                "selected_run_picker" not in st.session_state
                or st.session_state["selected_run_picker"] not in runs
            ):
                default_idx = next(
                    (
                        i for i, r in enumerate(runs)
                        if int(load_run_state(base_dir / r).get("total_tokens", 0) or 0) > 0
                    ),
                    0,
                )
                st.session_state["selected_run_picker"] = runs[default_idx]
            selected_run = st.selectbox(
                "Select Active Run",
                options=runs,
                format_func=lambda r: _format_run_option(base_dir, r),
                key="selected_run_picker",
            )
        else:
            selected_run = "run_library_api"
            st.info("No runs found in `runs/`. Launch a run below.")

        active_run_dir = base_dir / selected_run
        active_state = load_run_state(active_run_dir)
        active_status = str(active_state.get("status", "")).lower()
        safe_model_choices = list(dict.fromkeys([*SAFE_MODELS, *([model_name] if model_name else [])]))

        # Download project button
        if active_run_dir.exists():
            proj_dir = active_run_dir / "project"
            if proj_dir.exists():
                zip_data = create_project_zip(proj_dir)
                st.download_button(
                    label="📦 Download project (.zip)",
                    data=zip_data,
                    file_name=f"{selected_run}_project.zip",
                    mime="application/zip",
                    use_container_width=True,
                    help="Download full generated codebase, tests, and documentation archive"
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

        preview_stage_map = get_stage_model_map(
            default_model=model_name,
            stage_overrides=stage_override_inputs if use_stage_routing else None,
            use_stage_routing=use_stage_routing,
        )
        run_estimate = estimate_run_token_range(
            stage_routing_enabled=use_stage_routing,
            stage_models=preview_stage_map,
        )
        if run_estimate.get("has_benchmark"):
            st.caption(
                f"📊 Est. tokens: **~{run_estimate['low']:,}–{run_estimate['high']:,}** "
                f"(benchmark: {run_estimate['benchmark_tokens']:,}; "
                f"strong ~{run_estimate['strong_model_low']:,}–{run_estimate['strong_model_high']:,} | "
                f"20b ~{run_estimate['small_model_low']:,}–{run_estimate['small_model_high']:,})"
            )

        if has_valid_key and st.button("🔍 Check Remaining Quota", key="ui_check_quota_btn", use_container_width=True):
            try:
                probe_client = GroqClient(replace(app_cfg, model_name=model_name))
                st.session_state["groq_rate_limit_headers"] = probe_client.fetch_rate_limit_headers(model_name)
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
                height=90
            )
            form_model = st.selectbox(
                "Strong / Default Model",
                options=safe_model_choices,
                index=safe_model_choices.index(model_name) if model_name in safe_model_choices else 0,
                help="Strong model used for development/debugging (or all stages if routing disabled)",
            )
            require_approvals = st.checkbox("Enable Stage Gate Approvals (--approve-stages)", value=False)
            auto_fallback = st.checkbox("Auto-switch fallback model on quota", value=True)
            max_tokens = st.number_input("Max Token Budget", min_value=50000, max_value=2000000, value=500000, step=50000)
            submitted = st.form_submit_button(
                "Launch DevFactory AI Run",
                use_container_width=True,
                disabled=(active_status == "paused_quota"),
            )
        if active_status == "paused_quota":
            st.caption("⏸️ Launch is disabled while the selected run is paused for daily quota. Use Resume instead.")

        if submitted:
            if not new_idea.strip():
                st.warning("Please enter a Product Idea before launching.")
            else:
                raw_slug = "".join(c if c.isalnum() else "_" for c in new_idea.lower()[:28])
                slug = "_".join(part for part in raw_slug.split("_") if part) or "project"
                new_run_id = f"run_{slug}_{int(time.time())}"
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

    # 3. Main Stage Pipeline View & Compact Run Summary Header
    st.subheader(f"Pipeline Stage Overview — `{selected_run}`")
    idea_text = active_state.get("idea", "DevFactory AI Generated Software Project")
    run_status_raw = active_state.get("status", "unknown").upper()
    stages_data = active_state.get("stages", {})
    metrics: RunMetrics = collect_run_metrics(
        run_id=selected_run,
        store=ArtifactStore(run_id=selected_run, base_dir=base_dir),
    )
    stages_passed = sum(
        1
        for s_key in STAGES
        if stages_data.get(s_key, {}).get("status") in {"completed", "skipped"}
        and stages_data.get(s_key, {}).get("gate_passed") is not False
    )
    total_dur_disp = (
        f"{metrics.total_duration:.4f}s"
        if 0.0 < metrics.total_duration < 0.01
        else f"{metrics.total_duration:.2f}s"
    )
    summary_badge_color = STATUS_COLORS.get(active_status, "#6c757d")

    st.markdown(
        f"""
        <div style="background-color: #161b22; border: 1px solid #30363d; border-radius: 8px;
                    padding: 12px 16px; margin-bottom: 14px; display: flex; flex-wrap: wrap;
                    gap: 16px; align-items: center; justify-content: space-between;">
            <div style="flex: 2 1 320px;">
                <div style="font-size: 12px; color: #8b949e;">Run ID: <code>{selected_run}</code></div>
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
        """,
        unsafe_allow_html=True,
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
            is_stage_draft = bool(s_info.get("artifact_status") == "draft" or s_info.get("draft_artifacts"))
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
            str(active_state.get("stop_reason") or f"Run stopped at stage `{active_state.get('current_stage', 'unknown')}`.")
        )
        if active_status == "paused_quota":
            st.warning(
                "Groq daily token quota reached. Completed stages are saved. Resume later, or resume with another model."
            )
            if stop_reason:
                st.caption(stop_reason)
        elif active_status == "stopped_budget":
            st.warning(f"**Run {active_status.upper()}**: {stop_reason}")
        else:
            st.error(f"**Run {active_status.upper()}**: {stop_reason}")

        curr_stg_model = str(stages_data.get(active_state.get("current_stage", ""), {}).get("model", "") or "")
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
            if st.button("🔄 Resume Run (--resume)", key="ui_resume_failed_btn"):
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

    # 4. Human Stage Approval Gate Controls (Real Approve / Reject)
    # Check if run stopped at human approval or has pending approval state
    is_paused_approval = (
        active_state.get("status") == "stopped_approval"
        or "stopped at human approval" in str(active_state.get("stop_reason", "")).lower()
    )

    if is_paused_approval:
        st.warning("⚠️ **Human Approval Gate Action Required**: Pipeline is paused awaiting your review.")
        current_stage = active_state.get("current_stage", "requirements")
        summary_filename = "requirements.md" if current_stage == "requirements" else "design.md"
        summary_path = active_run_dir / "artifacts" / summary_filename
        summary_content = summary_path.read_text(encoding="utf-8") if summary_path.exists() else "No artifact preview found."

        st.text_area(f"Artifact Preview ({summary_filename})", value=summary_content[:2000], height=160, disabled=True)

        appr_col1, appr_col2, _ = st.columns([1, 1, 3])
        with appr_col1:
            if st.button("✅ Approve Gate", key="ui_approve_btn", use_container_width=True):
                # Real approval: Resume pipeline with approve_stages=False to proceed past gate
                logger = EventLogger(run_id=selected_run, base_dir=base_dir)
                logger.log(
                    stage=current_stage,
                    agent="HumanReviewer",
                    event_type="approval_human_accepted",
                    details={"stage": current_stage, "action": "approved_by_dashboard"}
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
                    details={"stage": current_stage, "action": "rejected_by_dashboard"}
                )
                active_state["status"] = "stopped_approval"
                active_state["stop_reason"] = f"Stage '{current_stage}' explicitly rejected by user in dashboard."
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
            st.bar_chart(df_tokens, horizontal=True, sort=False)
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
            st.bar_chart(df_time, horizontal=True, sort=False)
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
        if sm.agent_invoked or sm.total_tokens > 0 or sm.duration > 0.0 or sm.status != "pending" or sm.model
    ]
    if stage_model_rows:
        with st.expander("🤖 Model & Resource Usage per Stage", expanded=True):
            st.dataframe(pd.DataFrame(stage_model_rows), use_container_width=True, hide_index=True)

    st.markdown("---")

    # 6. Seven Artifact Tabs
    tab_req, tab_des, tab_code, tab_tests, tab_rev, tab_docs, tab_trace = st.tabs([
        "📋 Requirements",
        "📐 Design",
        "💻 Code",
        "🧪 Tests & Coverage",
        "🔍 Review",
        "📚 Docs",
        "🔗 Traceability"
    ])

    art_dir = active_run_dir / "artifacts"
    proj_dir = active_run_dir / "project"

    # Tab 1: Requirements
    with tab_req:
        st.subheader("Requirements Specification (Gate G1)")
        req_md_file = art_dir / "requirements.md"
        req_json_file = art_dir / "requirements.json"
        req_draft, req_g1_passed, _ = _stage_artifact_state(stages_data, "requirements")
        if (req_draft or not req_g1_passed) and (req_md_file.exists() or req_json_file.exists()):
            st.warning("⚠️ Draft (Gate G1 not passed) — `requirements` did not pass Gate G1 yet.")

        col_req1, col_req2 = st.columns([1, 1])
        with col_req1:
            req_md_heading = (
                "#### Document (`requirements.md`) — Draft (Gate G1 not passed)"
                if (req_md_file.exists() and not req_g1_passed)
                else "#### Document (`requirements.md`)"
            )
            st.markdown(req_md_heading)
            if req_md_file.exists():
                st.markdown(req_md_file.read_text(encoding="utf-8"))
            else:
                st.info(_context_empty_message("requirements.md", active_state, ("requirements",)))

        with col_req2:
            req_json_heading = (
                "#### Schema (`requirements.json`) — Draft (Gate G1 not passed)"
                if (req_json_file.exists() and not req_g1_passed)
                else "#### Schema (`requirements.json`)"
            )
            st.markdown(req_json_heading)
            if req_json_file.exists():
                try:
                    st.json(json.loads(req_json_file.read_text(encoding="utf-8")))
                except Exception:
                    st.text(req_json_file.read_text(encoding="utf-8"))
            else:
                st.info(_context_empty_message("requirements.json", active_state, ("requirements",)))

    # Tab 2: Design
    with tab_des:
        st.subheader("Architecture Design & Manifest (Gate G2)")
        des_md_file = art_dir / "design.md"
        man_json_file = art_dir / "manifest.json"
        des_draft, des_g2_passed, _ = _stage_artifact_state(stages_data, "design")
        if (des_draft or not des_g2_passed) and (des_md_file.exists() or man_json_file.exists()):
            st.warning("⚠️ Draft (Gate G2 not passed) — `design` did not pass Gate G2 yet.")

        col_des1, col_des2 = st.columns([1, 1])
        with col_des1:
            st.markdown(
                "#### Design Architecture (`design.md`) — Draft (Gate G2 not passed)"
                if (des_md_file.exists() and not des_g2_passed)
                else "#### Design Architecture (`design.md`)"
            )
            if des_md_file.exists():
                st.markdown(des_md_file.read_text(encoding="utf-8"))
            else:
                st.info(_context_empty_message("design.md", active_state, ("design",)))

        with col_des2:
            st.markdown(
                "#### Design Manifest (`manifest.json`) — Draft (Gate G2 not passed)"
                if (man_json_file.exists() and not des_g2_passed)
                else "#### Design Manifest (`manifest.json`)"
            )
            if man_json_file.exists():
                try:
                    st.json(json.loads(man_json_file.read_text(encoding="utf-8")))
                except Exception:
                    st.text(man_json_file.read_text(encoding="utf-8"))
            else:
                st.info(_context_empty_message("manifest.json", active_state, ("design",)))

    # Tab 3: Code
    with tab_code:
        st.subheader("Generated Project Source Tree & Viewer (Gate G3)")
        src_dir = proj_dir / "src"
        code_draft, code_g3_passed, _ = _stage_artifact_state(stages_data, "development", "debugging")

        if src_dir.exists():
            src_files = sorted(list(src_dir.rglob("*.py")))
            if src_files:
                if code_draft or not code_g3_passed:
                    st.warning("⚠️ Draft (Gate G3 not passed) — generated source code has not passed Gate G3 yet.")
                file_options = [str(f.relative_to(proj_dir)).replace("\\", "/") for f in src_files]
                selected_file_rel = st.selectbox("Select Source File to Inspect", options=file_options, key="code_viewer_select")
                target_file_path = proj_dir / selected_file_rel

                col_c1, col_c2 = st.columns([3, 1])
                with col_c1:
                    code_text = target_file_path.read_text(encoding="utf-8")
                    st.code(code_text, language="python", line_numbers=True)
                with col_c2:
                    st.markdown("##### File Details")
                    st.write(f"**Path**: `{selected_file_rel}`")
                    st.write(f"**Lines**: {len(code_text.splitlines())}")
                    st.write(f"**Size**: {target_file_path.stat().st_size} bytes")
            else:
                st.info(_context_empty_message("project/src/*.py", active_state, ("development",)))
        else:
            st.info(_context_empty_message("project/src/", active_state, ("development",)))

    # Tab 4: Tests and Coverage
    with tab_tests:
        st.subheader("Test Execution & Coverage Analysis (Gate G4)")
        tr_file = art_dir / "test_report.json"
        tests_draft, tests_passed_gate, _ = _stage_artifact_state(stages_data, "testing", "debugging")

        if tr_file.exists():
            try:
                if tests_draft or not tests_passed_gate:
                    st.warning("⚠️ Draft (Gate G4 not passed) — test artifacts have not passed Gate G4 yet.")
                tr_data = json.loads(tr_file.read_text(encoding="utf-8"))
                col_t1, col_t2, col_t3, col_t4 = st.columns(4)
                col_t1.metric("Total Tests", tr_data.get("total", 0))
                col_t2.metric("Passed Tests", tr_data.get("passed", 0))
                col_t3.metric("Failed Tests", tr_data.get("failed", 0))
                col_t4.metric("Coverage %", f"{tr_data.get('coverage', 0.0):.1f}%")

                st.markdown(f"**Summary**: {tr_data.get('summary', 'No summary')}")

                failures = tr_data.get("failures", [])
                if failures:
                    st.error(f"Detected {len(failures)} Failing Test(s):")
                    for fl in failures:
                        st.markdown(f"- **`{fl.get('test')}`**")
                        st.code(fl.get("traceback_summary") or fl.get("traceback", ""), language="text")
                elif tests_draft or not tests_passed_gate:
                    st.warning("⚠️ Draft test report — Gate G4 not passed yet.")
                else:
                    st.success("All pytest tests passed successfully.")

                # Test file viewer
                tests_dir = proj_dir / "tests"
                if tests_dir.exists():
                    test_files = sorted(list(tests_dir.glob("test_*.py")))
                    if test_files:
                        st.markdown("#### Test Suite Source Code")
                        selected_test_file = st.selectbox(
                            "Select Test File",
                            options=[t.name for t in test_files],
                            key="test_suite_viewer"
                        )
                        st.code((tests_dir / selected_test_file).read_text(encoding="utf-8"), language="python", line_numbers=True)
            except Exception as exc:
                st.error(f"Error loading test_report.json: {exc}")
        else:
            st.info(_context_empty_message("test_report.json", active_state, ("testing", "debugging")))

    # Tab 5: Review
    with tab_rev:
        st.subheader("Static Security & Maintainability Review (Gate G5)")
        rev_json_file = art_dir / "review.json"
        rev_md_file = art_dir / "review.md"
        rev_draft, rev_passed_gate, _ = _stage_artifact_state(stages_data, "review")

        if rev_json_file.exists():
            try:
                if rev_draft or not rev_passed_gate:
                    st.warning("⚠️ Draft (Gate G5 not passed) — review artifacts have not passed Gate G5 yet.")
                rdata = json.loads(rev_json_file.read_text(encoding="utf-8"))
                findings = rdata.get("findings", [])
                crit = sum(1 for f in findings if str(f.get("severity")).lower() == "critical")
                maj = sum(1 for f in findings if str(f.get("severity")).lower() == "major")
                mnr = sum(1 for f in findings if str(f.get("severity")).lower() == "minor")

                col_r1, col_r2, col_r3 = st.columns(3)
                col_r1.metric("Critical Findings", crit)
                col_r2.metric("Major Findings", maj)
                col_r3.metric("Minor Findings", mnr)

                if findings:
                    st.markdown("#### Detailed Findings")
                    f_df = pd.DataFrame(findings)
                    st.dataframe(f_df, use_container_width=True)
                elif rev_draft or not rev_passed_gate:
                    st.warning("⚠️ Draft review artifact — Gate G5 not passed yet.")
                else:
                    st.success("Zero security or maintainability issues detected (Clean scan).")

                if rev_md_file.exists():
                    st.markdown("---")
                    st.markdown(rev_md_file.read_text(encoding="utf-8"))
            except Exception as exc:
                st.error(f"Error parsing review artifact: {exc}")
        else:
            st.info(_context_empty_message("review.json", active_state, ("review",)))

    # Tab 6: Docs
    with tab_docs:
        st.subheader("Project Documentation (Gate G6)")
        readme_file = proj_dir / "README.md"
        arch_file = proj_dir / "docs" / "ARCHITECTURE.md"
        docs_draft, docs_g6_passed, _ = _stage_artifact_state(stages_data, "documentation")
        if (docs_draft or not docs_g6_passed) and (readme_file.exists() or arch_file.exists()):
            st.warning("⚠️ Draft (Gate G6 not passed) — documentation has not passed Gate G6 yet.")

        doc_subtab1, doc_subtab2 = st.tabs(["README.md", "docs/ARCHITECTURE.md"])
        with doc_subtab1:
            if readme_file.exists():
                st.markdown(readme_file.read_text(encoding="utf-8"))
            else:
                st.info(_context_empty_message("README.md", active_state, ("documentation",)))

        with doc_subtab2:
            if arch_file.exists():
                st.markdown(arch_file.read_text(encoding="utf-8"))
            else:
                st.info(_context_empty_message("docs/ARCHITECTURE.md", active_state, ("documentation",)))

    # Tab 7: Traceability
    with tab_trace:
        st.subheader("End-to-End Requirement Traceability Matrix")
        trace_json_file = art_dir / "traceability.json"
        trace_md_file = art_dir / "traceability.md"

        if trace_json_file.exists():
            try:
                t_entries = json.loads(trace_json_file.read_text(encoding="utf-8"))
                rows = []
                for entry in t_entries:
                    tests_str = ", ".join(entry.get("tests", [])) or "None"
                    mods_val = entry.get("design_modules") or entry.get("design_module")
                    srcs_val = entry.get("source_files") or entry.get("source_file")
                    mods_str = ", ".join(mods_val) if isinstance(mods_val, list) else (mods_val or "-")
                    srcs_str = ", ".join(srcs_val) if isinstance(srcs_val, list) else (srcs_val or "-")
                    rows.append({
                        "Requirement ID": entry.get("requirement_id"),
                        "Title": entry.get("title"),
                        "Priority": entry.get("priority"),
                        "Design Modules": mods_str,
                        "Source Files": srcs_str,
                        "Test Cases": tests_str,
                        "Status": entry.get("status")
                    })
                st.dataframe(pd.DataFrame(rows), use_container_width=True)
            except Exception:
                if trace_md_file.exists():
                    st.markdown(trace_md_file.read_text(encoding="utf-8"))
        elif trace_md_file.exists():
            st.markdown(trace_md_file.read_text(encoding="utf-8"))
        else:
            st.info(_context_empty_message("traceability matrix", active_state, ("documentation", "review", "testing")))

    st.markdown("---")

    # 7. Collapsible Live Event Log below tabs
    with st.expander("📜 Live Event Log (`events.jsonl`)", expanded=False):
        col_ev_head, col_ev_btn = st.columns([5, 1])
        with col_ev_btn:
            if st.button("🔄 Refresh Events", use_container_width=True):
                st.rerun()

        events = load_run_events(active_run_dir)
        if events:
            event_rows = []
            for ev in reversed(events):
                event_rows.append({
                    "Timestamp": ev.get("timestamp", ""),
                    "Stage": ev.get("stage", ""),
                    "Agent": ev.get("agent", ""),
                    "Event Type": ev.get("event_type", ""),
                    "Details": redact_secrets(json.dumps(ev.get("details", {})))
                })
            events_df = pd.DataFrame(event_rows)
            st.dataframe(events_df, use_container_width=True, height=320)
        else:
            st.info("No events logged in `events.jsonl` yet.")


if __name__ == "__main__":
    main()
