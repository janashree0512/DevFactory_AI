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
import time
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from config import DEFAULT_MODEL
from devfactory.artifacts.store import ArtifactStore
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

    # 1. Mandatory LIVE RUN Banner (No Mock Mode)
    model_name = os.getenv("GROQ_MODEL", DEFAULT_MODEL)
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

    # 2. Sidebar: Controls, History, Download, and New Run
    with st.sidebar:
        st.header("🏭 Factory Controls")

        runs = get_runs_list(base_dir)

        st.subheader("Run History")
        if runs:
            selected_run = st.selectbox(
                "Select Active Run",
                options=runs,
                index=0,
                key="selected_run_picker"
            )
        else:
            selected_run = "run_library_api"
            st.info("No runs found in `runs/`. Launch a run below.")

        active_run_dir = base_dir / selected_run
        active_state = load_run_state(active_run_dir)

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

        with st.form("new_run_form"):
            new_idea = st.text_area(
                "Product Idea",
                placeholder="e.g. Build an asynchronous URL shortener REST API with SQLite and analytics",
                height=90
            )
            form_model = st.text_input("Model Name", value=model_name)
            require_approvals = st.checkbox("Enable Stage Gate Approvals (--approve-stages)", value=False)
            max_tokens = st.number_input("Max Token Budget", min_value=50000, max_value=2000000, value=500000, step=50000)
            submitted = st.form_submit_button("Launch DevFactory AI Run", use_container_width=True)

            if submitted and new_idea.strip():
                slug = "".join(c if c.isalnum() else "_" for c in new_idea.lower()[:24]).strip("_")
                new_run_id = f"run_{slug}_{int(time.time())}"
                st.info(f"Starting pipeline for `{new_run_id}`...")

                cfg = PipelineConfig(
                    idea=new_idea.strip(),
                    run_id=new_run_id,
                    approve_stages=require_approvals,
                    global_max_tokens=int(max_tokens),
                    model_name=form_model,
                )
                pipeline = FactoryPipeline(config=cfg)
                res_state = pipeline.run()
                st.success(f"Pipeline finished: {res_state.status.upper()}")
                st.rerun()

    # 3. Main Stage Pipeline View (Seven Stage Cards)
    st.subheader(f"Pipeline Stage Overview — `{selected_run}`")
    idea_text = active_state.get("idea", "DevFactory AI Generated Software Project")
    run_status_raw = active_state.get("status", "unknown").upper()

    col_meta1, col_meta2 = st.columns([3, 1])
    with col_meta1:
        st.markdown(f"**Product Idea**: *{idea_text}*")
    with col_meta2:
        st.markdown(f"**Run Status**: `{run_status_raw}`")

    # Render Seven Stage Cards
    stage_cols = st.columns(7)
    stages_data = active_state.get("stages", {})

    for idx, (s_key, s_title, s_gate) in enumerate(STAGES_ORDER):
        with stage_cols[idx]:
            s_info = stages_data.get(s_key, {})
            st_status = s_info.get("status", "pending")
            dur = float(s_info.get("duration", 0.0))
            toks = int(s_info.get("tokens", 0))

            # Honest status badge driven directly by reused / agent_invoked flags
            if s_info.get("reused"):
                badge_label = "REUSED"
                badge_color = "#6610f2"
            elif not s_info.get("agent_invoked", False) and st_status == "completed":
                badge_label = "DETERMINISTIC"
                badge_color = "#17a2b8"
            elif not s_info.get("agent_invoked", False) and st_status == "skipped":
                badge_label = "SKIPPED (0 defects)"
                badge_color = "#17a2b8"
            else:
                badge_label = st_status.upper()
                badge_color = STATUS_COLORS.get(st_status.lower(), "#6c757d")

            color = STATUS_COLORS.get(st_status.lower(), "#6c757d")

            st.markdown(
                f"""
                <div style="border: 2px solid {color}; border-radius: 8px; padding: 10px;
                            background-color: #1e1e24; text-align: center; min-height: 120px;">
                    <div style="font-weight: bold; font-size: 13px; color: #ffffff;">{s_title}</div>
                    <div style="font-size: 11px; color: #adb5bd; margin-bottom: 6px;">{s_gate}</div>
                    <div style="background-color: {badge_color}; color: #ffffff; font-size: 11px;
                                font-weight: bold; padding: 3px 6px; border-radius: 4px; display: inline-block;">
                        {badge_label}
                    </div>
                    <div style="font-size: 11px; color: #e9ecef; margin-top: 8px;">
                        ⏱ {dur:.1f}s | 🪙 {toks:,}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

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
                logger = EventLogger(run_id=selected_run)
                logger.log(
                    stage=current_stage,
                    agent="HumanReviewer",
                    event_type="approval_human_accepted",
                    details={"stage": current_stage, "action": "approved_by_dashboard"}
                )
                p_cfg = PipelineConfig(
                    idea=idea_text,
                    run_id=selected_run,
                    resume=True,
                    approve_stages=False
                )
                pipeline = FactoryPipeline(config=p_cfg)
                pipeline.run()
                st.success(f"Approved {current_stage}! Pipeline resumed.")
                st.rerun()

        with appr_col2:
            if st.button("❌ Reject Gate", key="ui_reject_btn", use_container_width=True):
                logger = EventLogger(run_id=selected_run)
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

    # 5. Seven Artifact Tabs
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

        col_req1, col_req2 = st.columns([1, 1])
        with col_req1:
            st.markdown("#### Document (`requirements.md`)")
            if req_md_file.exists():
                st.markdown(req_md_file.read_text(encoding="utf-8"))
            else:
                st.info("No `requirements.md` artifact available.")

        with col_req2:
            st.markdown("#### Schema (`requirements.json`)")
            if req_json_file.exists():
                try:
                    st.json(json.loads(req_json_file.read_text(encoding="utf-8")))
                except Exception:
                    st.text(req_json_file.read_text(encoding="utf-8"))
            else:
                st.info("No `requirements.json` artifact available.")

    # Tab 2: Design
    with tab_des:
        st.subheader("Architecture Design & Manifest (Gate G2)")
        des_md_file = art_dir / "design.md"
        man_json_file = art_dir / "manifest.json"

        col_des1, col_des2 = st.columns([1, 1])
        with col_des1:
            st.markdown("#### Design Architecture (`design.md`)")
            if des_md_file.exists():
                st.markdown(des_md_file.read_text(encoding="utf-8"))
            else:
                st.info("No `design.md` artifact available.")

        with col_des2:
            st.markdown("#### Design Manifest (`manifest.json`)")
            if man_json_file.exists():
                try:
                    st.json(json.loads(man_json_file.read_text(encoding="utf-8")))
                except Exception:
                    st.text(man_json_file.read_text(encoding="utf-8"))
            else:
                st.info("No `manifest.json` artifact available.")

    # Tab 3: Code
    with tab_code:
        st.subheader("Generated Project Source Tree & Viewer (Gate G3)")
        src_dir = proj_dir / "src"

        if src_dir.exists():
            src_files = sorted(list(src_dir.rglob("*.py")))
            if src_files:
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
                st.info("No Python source files found in `src/`.")
        else:
            st.info("Project `src/` directory not found for this run.")

    # Tab 4: Tests and Coverage
    with tab_tests:
        st.subheader("Test Execution & Coverage Analysis (Gate G4)")
        tr_file = art_dir / "test_report.json"

        if tr_file.exists():
            try:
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
                        st.code(fl.get("traceback_summary", ""), language="text")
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
            st.info("No `test_report.json` artifact available.")

    # Tab 5: Review
    with tab_rev:
        st.subheader("Static Security & Maintainability Review (Gate G5)")
        rev_json_file = art_dir / "review.json"
        rev_md_file = art_dir / "review.md"

        if rev_json_file.exists():
            try:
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
                else:
                    st.success("Zero security or maintainability issues detected (Clean scan).")

                if rev_md_file.exists():
                    st.markdown("---")
                    st.markdown(rev_md_file.read_text(encoding="utf-8"))
            except Exception as exc:
                st.error(f"Error parsing review artifact: {exc}")
        else:
            st.info("No `review.json` artifact available.")

    # Tab 6: Docs
    with tab_docs:
        st.subheader("Project Documentation (Gate G6)")
        readme_file = proj_dir / "README.md"
        arch_file = proj_dir / "docs" / "ARCHITECTURE.md"

        doc_subtab1, doc_subtab2 = st.tabs(["README.md", "docs/ARCHITECTURE.md"])
        with doc_subtab1:
            if readme_file.exists():
                st.markdown(readme_file.read_text(encoding="utf-8"))
            else:
                st.info("No `README.md` found.")

        with doc_subtab2:
            if arch_file.exists():
                st.markdown(arch_file.read_text(encoding="utf-8"))
            else:
                st.info("No `docs/ARCHITECTURE.md` found.")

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
                    rows.append({
                        "Requirement ID": entry.get("requirement_id"),
                        "Title": entry.get("title"),
                        "Priority": entry.get("priority"),
                        "Design Module": entry.get("design_module"),
                        "Source File": entry.get("source_file"),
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
            st.info("Traceability matrix not generated yet.")

    st.markdown("---")

    # 6. Metrics Panel & Visual Charts (Tokens and Time per Agent)
    st.subheader("📊 Performance & Resource Metrics")
    metrics: RunMetrics = collect_run_metrics(run_id=selected_run, store=ArtifactStore(run_id=selected_run))

    m_col1, m_col2, m_col3, m_col4, m_col5 = st.columns(5)
    m_col1.metric("Total Tokens", f"{metrics.total_tokens:,}")
    m_col2.metric("Total Duration", f"{metrics.total_duration:.2f}s")
    m_col3.metric("Iterations", metrics.total_iterations)
    m_col4.metric("Correction Attempts", metrics.total_correction_attempts)
    m_col5.metric("Tool Calls", metrics.total_tool_calls)

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("##### Tokens per Stage / Agent")
        token_data = {}
        for s_name, sm in metrics.stages.items():
            if sm.total_tokens > 0:
                token_data[f"{s_name} ({sm.agent})"] = sm.total_tokens
        if token_data:
            df_tokens = pd.DataFrame(list(token_data.items()), columns=["Stage / Agent", "Tokens"]).set_index("Stage / Agent")
            st.bar_chart(df_tokens)
        else:
            st.info("No token consumption recorded for stages.")

    with chart_col2:
        st.markdown("##### Execution Duration (Seconds) per Stage / Agent")
        time_data = {}
        for s_name, sm in metrics.stages.items():
            if sm.duration > 0.0:
                time_data[f"{s_name} ({sm.agent})"] = round(sm.duration, 2)
        if time_data:
            df_time = pd.DataFrame(list(time_data.items()), columns=["Stage / Agent", "Duration (s)"]).set_index("Stage / Agent")
            st.bar_chart(df_time)
        else:
            st.info("No duration recorded for stages.")

    st.markdown("---")

    # 7. Live Event Log from events.jsonl
    st.subheader("📜 Live Event Log (`events.jsonl`)")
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
