"""
devfactory/observability/report.py
==================================

Comprehensive Markdown run report generator for DevFactory AI.
Compiles product idea, stage summaries, execution metrics, quality gate results,
test & coverage summaries, traceability matrices, review findings, Mermaid diagrams,
and known issues. Redacts all sensitive credentials and secrets.
"""

import json
from pathlib import Path
from typing import Union

from devfactory.artifacts.store import ArtifactStore
from devfactory.observability.metrics import RunMetrics, collect_run_metrics
from devfactory.observability.redaction import redact_secrets
from devfactory.orchestrator.state import STAGES, compute_validation_status


def _fmt_dur(dur: float) -> str:
    """Format duration cleanly without truncating sub-10ms non-zero durations to 0.00s."""
    if 0.0 < dur < 0.01:
        return f"{dur:.4f}s"
    return f"{dur:.2f}s"


def generate_run_report(
    run_id: str,
    store: ArtifactStore | None = None,
    base_dir: Union[str, Path] | None = None,
) -> str:
    """
    Generate runs/<run_id>/RUN_REPORT.md and return the redacted markdown report text.
    """
    if store is not None:
        run_dir = store.base_dir / run_id
    elif base_dir is not None:
        run_dir = Path(base_dir).resolve() / run_id
    else:
        run_dir = Path("runs").resolve() / run_id

    artifacts_dir = run_dir / "artifacts"
    run_dir / "project"

    # Collect metrics and metadata
    metrics: RunMetrics = collect_run_metrics(run_id, store=store, base_dir=base_dir)

    # 1. Product idea & overview
    idea = metrics.idea or "DevFactory AI Generated Software Project"
    status_str = metrics.status.upper()
    dur_str = _fmt_dur(metrics.total_duration)

    lines: list[str] = []
    lines.append(f"# DevFactory AI - Run Report: `{run_id}`")
    lines.append("")
    lines.append(f"**Product Idea**: {idea}")
    lines.append(
        f"**Run Status**: `{status_str}` | **Total Duration**: {dur_str} | **Total Tokens**: {metrics.total_tokens} | **Iterations**: {metrics.total_iterations}"
    )
    val_status = compute_validation_status(
        {
            "status": metrics.status,
            "stages": {
                k: {
                    "status": sm.status,
                    "gate_passed": sm.gate_passed,
                    "draft_artifacts": sm.draft_artifacts,
                }
                for k, sm in metrics.stages.items()
            },
        }
    )
    lines.append(
        f"**Validation Status**: `{val_status['verdict_label']}` — "
        f"Artifacts Generated: {'Yes' if val_status['artifacts_generated'] else 'No'} | "
        f"Startup Verified (G3): {'Yes' if val_status['startup_verified'] else 'No'} | "
        f"Tests Passed (G4): {'Yes' if val_status['tests_passed'] else 'No'} | "
        f"Fully Validated (G1-G6): {'Yes' if val_status['fully_validated'] else 'No'}"
    )
    lines.append("")

    # 1b. Model Routing Summary
    if metrics.model_routing or any(sm.model for sm in metrics.stages.values()):
        lines.append("## Model Routing")
        lines.append("")
        lines.append("| Stage | Configured Model | Actual Model Used | Notes |")
        lines.append("| :--- | :--- | :--- | :--- |")
        for stg_name in STAGES:
            sm = metrics.stages.get(stg_name)
            routed_mdl = metrics.model_routing.get(stg_name, "-")
            actual_mdl = sm.model if sm and sm.model else "-"
            note = (
                "Fallback switched"
                if (routed_mdl != "-" and actual_mdl != "-" and routed_mdl != actual_mdl)
                else ("Skipped" if sm and sm.status == "skipped" else "Routed")
            )
            lines.append(f"| `{stg_name}` | {routed_mdl} | {actual_mdl} | {note} |")
        lines.append("")

    # 2. Mermaid Stage Timeline Diagram
    lines.append("## SDLC Stage Workflow")
    lines.append("")
    lines.append("```mermaid")
    lines.append("flowchart LR")
    lines.append('    R["1. Requirements (G1)"] --> D["2. Design (G2)"]')
    lines.append('    D --> C["3. Development (G3)"]')
    lines.append('    C --> T["4. Testing (G4 initial)"]')
    lines.append('    T --> DB["5. Debugging (G4 loop)"]')
    lines.append('    DB --> V["6. Review (G5)"]')
    lines.append('    V --> O["7. Documentation (G6)"]')
    lines.append("```")
    lines.append("")

    # 3. Stage Summary Table
    lines.append("## Stage Execution Summary")
    lines.append("")
    lines.append("| Stage | Agent | Status | Invoked | Duration | Gate Result | Attempts | Model |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for stg_name in STAGES:
        sm = metrics.stages.get(stg_name)
        if sm is None:
            continue
        is_draft = bool(sm.artifact_status == "draft" or sm.draft_artifacts)
        if is_draft:
            gate_icon = "Draft (Not Passed)"
        elif sm.gate_passed is True:
            gate_icon = "Passed"
        elif sm.gate_passed is False:
            gate_icon = "Failed"
        else:
            gate_icon = "N/A"
        gate_display = f"{sm.gate_name} ({gate_icon})" if sm.gate_name else gate_icon

        # Honest status label from code-path flags (never inferred from token counts)
        if sm.reused:
            status_label = "reused"
        elif not sm.agent_invoked and sm.status == "completed":
            status_label = "deterministic"
        elif not sm.agent_invoked and sm.status == "skipped":
            status_label = "skipped (0 defects)"
        else:
            status_label = sm.status

        invoked_label = "yes" if sm.agent_invoked else ("reused" if sm.reused else "no")
        model_label = sm.model or "-"
        lines.append(
            f"| `{stg_name}` | {sm.agent} | {status_label} | {invoked_label} | {_fmt_dur(sm.duration)} | {gate_display} | {sm.attempts} | {model_label} |"
        )
    lines.append("")

    # 4. Metrics Table
    lines.append("## Resource & Performance Metrics")
    lines.append("")
    lines.append(
        "| Stage / Agent | Model | Prompt Tokens | Completion Tokens | Total Tokens | Duration | Iterations | Correction Attempts | Tool Calls |"
    )
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for stg_name in STAGES:
        sm = metrics.stages.get(stg_name)
        if sm is None:
            continue
        model_label = sm.model or "-"
        lines.append(
            f"| `{stg_name}` ({sm.agent}) | {model_label} | {sm.prompt_tokens} | {sm.completion_tokens} | {sm.total_tokens} | {_fmt_dur(sm.duration)} | {sm.iterations} | {sm.correction_attempts} | {sm.tool_calls} |"
        )
    lines.append(
        f"| **TOTAL** | - | **{metrics.total_prompt_tokens}** | **{metrics.total_completion_tokens}** | **{metrics.total_tokens}** | **{_fmt_dur(metrics.total_duration)}** | **{metrics.total_iterations}** | **{metrics.total_correction_attempts}** | **{metrics.total_tool_calls}** |"
    )
    lines.append("")

    # 5. Quality Gate Evaluation (G1 - G6)
    lines.append("## Quality Gates Evaluation")
    lines.append("")
    lines.append("| Gate | Name | Target Stage | Status | Evaluation Message |")
    lines.append("| :--- | :--- | :--- | :--- | :--- |")

    gate_definitions = [
        ("G1", "Requirements Completeness", "requirements"),
        ("G2", "Architecture Design & Manifest", "design"),
        ("G3", "Code Compilation & Ruff Lint", "development"),
        ("G4", "Pytest Suite & Coverage (>=80%)", "debugging"),
        ("G5", "Static Security & Review", "review"),
        ("G6", "Project Documentation", "documentation"),
    ]

    for gid, gname, gstage in gate_definitions:
        sm = metrics.stages.get(gstage)
        # G4: also check testing stage if debugging was skipped
        if gid == "G4" and (sm is None or sm.gate_passed is None):
            sm = metrics.stages.get("testing")
        is_draft = bool(sm and (sm.artifact_status == "draft" or sm.draft_artifacts))
        if sm and sm.gate_passed is True and not is_draft:
            status_disp = "Passed"
        elif sm and is_draft:
            status_disp = "Draft (Not Passed)"
        elif sm and sm.gate_passed is False:
            status_disp = "Failed"
        else:
            status_disp = "Not Evaluated"
        msg = (
            sm.gate_message
            if sm and sm.gate_message
            else (sm.error if sm and sm.error else "No gate execution recorded.")
        )
        msg_clean = msg.replace("\n", " ").replace("|", "\\|")
        lines.append(f"| `{gid}` | {gname} | `{gstage}` | {status_disp} | {msg_clean} |")
    lines.append("")

    # 6. Test & Coverage Summary
    lines.append("## Test Execution & Coverage Summary")
    lines.append("")
    test_sm = metrics.stages.get("testing")
    dbg_sm = metrics.stages.get("debugging")
    g4_passed = bool(
        (dbg_sm and dbg_sm.gate_passed is True and dbg_sm.artifact_status != "draft")
        or (test_sm and test_sm.gate_passed is True and test_sm.artifact_status != "draft")
    )
    test_report_file = artifacts_dir / "test_report.json"
    if test_report_file.exists():
        try:
            with open(test_report_file, encoding="utf-8") as f:
                tr_data = json.load(f)
            if not g4_passed:
                lines.append("> **Note**: Draft test artifact — Gate G4 has not passed yet.")
                lines.append("")
            total_t = tr_data.get("total", 0)
            passed_t = tr_data.get("passed", 0)
            failed_t = tr_data.get("failed", 0)
            skipped_t = tr_data.get("skipped", 0)
            cov = float(tr_data.get("coverage", 0.0))
            summary_msg = tr_data.get("summary", "")

            lines.append(f"- **Total Tests**: {total_t}")
            lines.append(f"- **Passed**: {passed_t}")
            lines.append(f"- **Failed**: {failed_t}")
            lines.append(f"- **Skipped**: {skipped_t}")
            lines.append(f"- **Code Coverage**: {cov:.1f}%")
            lines.append(f"- **Summary**: {summary_msg}")

            failures = tr_data.get("failures", [])
            if failures:
                lines.append("")
                lines.append("### Failed Tests Detail")
                for fail in failures:
                    test_n = fail.get("test", "Unknown Test")
                    err_snip = (
                        fail.get("traceback_summary") or fail.get("traceback") or "No traceback"
                    )
                    lines.append(f"- **`{test_n}`**:")
                    lines.append(f"  ```text\n  {err_snip}\n  ```")

            disputes = tr_data.get("disputed_tests", [])
            if disputes:
                lines.append("")
                lines.append("### Disputed Tests")
                for d in disputes:
                    lines.append(f"- `{d.get('test')}`: {d.get('reasoning')}")
        except Exception as exc:
            lines.append(f"_Error parsing test report: {exc}_")
    else:
        lines.append("_No test_report.json artifact found for this run._")
    lines.append("")

    # 7. Traceability Matrix
    lines.append("## Traceability Matrix")
    lines.append("")
    trace_md_file = artifacts_dir / "traceability.md"
    trace_json_file = artifacts_dir / "traceability.json"

    if trace_md_file.exists():
        try:
            matrix_content = trace_md_file.read_text(encoding="utf-8").strip()
            # Extract table lines
            table_lines = [line for line in matrix_content.splitlines() if "|" in line]
            if table_lines:
                lines.extend(table_lines)
            else:
                lines.append(matrix_content)
        except Exception:
            lines.append("_Failed to read traceability.md_")
    elif trace_json_file.exists():
        try:
            with open(trace_json_file, encoding="utf-8") as f:
                entries = json.load(f)
            lines.append("| Req ID | Title | Module | Source File | Tests | Status |")
            lines.append("| :--- | :--- | :--- | :--- | :--- | :--- |")
            for e in entries:
                t_str = "<br>".join(e.get("tests", [])) or "None"
                lines.append(
                    f"| `{e.get('requirement_id')}` | {e.get('title')} | `{e.get('design_module')}` | `{e.get('source_file')}` | {t_str} | {e.get('status')} |"
                )
        except Exception:
            lines.append("_Failed to render traceability.json_")
    else:
        lines.append("_Traceability matrix artifact not found._")
    lines.append("")

    # 8. Code Review Findings
    lines.append("## Code Review Findings")
    lines.append("")
    rev_sm = metrics.stages.get("review")
    g5_passed = bool(rev_sm and rev_sm.gate_passed is True and rev_sm.artifact_status != "draft")
    review_json_file = artifacts_dir / "review.json"
    if review_json_file.exists():
        try:
            with open(review_json_file, encoding="utf-8") as f:
                rev_data = json.load(f)
            if not g5_passed:
                lines.append("> **Note**: Draft review artifact — Gate G5 has not passed yet.")
                lines.append("")
            findings = rev_data.get("findings", [])
            if findings:
                crit_count = sum(
                    1 for f in findings if str(f.get("severity")).lower() == "critical"
                )
                maj_count = sum(1 for f in findings if str(f.get("severity")).lower() == "major")
                min_count = sum(1 for f in findings if str(f.get("severity")).lower() == "minor")

                lines.append(
                    f"**Findings Summary**: {crit_count} Critical, {maj_count} Major, {min_count} Minor"
                )
                lines.append("")
                lines.append("| File | Line | Severity | Message |")
                lines.append("| :--- | :--- | :--- | :--- |")
                for fn in findings:
                    sev = str(fn.get("severity", "minor")).upper()
                    desc = str(fn.get("description") or fn.get("message") or "").replace("|", "/")
                    lines.append(
                        f"| `{fn.get('file')}` | {fn.get('line', '-')} | `{sev}` | {desc} |"
                    )
            elif g5_passed:
                lines.append(
                    "No security or maintainability issues identified. Clean code review scan."
                )
            else:
                lines.append(
                    "Zero findings listed in draft `review.json`, but Gate G5 has not passed."
                )
        except Exception as exc:
            lines.append(f"_Error parsing review.json: {exc}_")
    else:
        lines.append("_No review.json artifact found._")
    lines.append("")

    # 9. Known Issues & Remediation
    lines.append("## Known Issues & Remediation")
    lines.append("")
    issues: list[str] = []

    # Check for stage errors in state or metrics
    for stg_name, sm in metrics.stages.items():
        if sm.error:
            issues.append(f"**Stage `{stg_name}`**: {sm.error}")
        elif sm.gate_passed is False:
            # If testing initial gate failed but debugging subsequently resolved G4, omit as active issue
            if (
                stg_name == "testing"
                and metrics.stages.get("debugging") is not None
                and metrics.stages["debugging"].gate_passed is True
            ):
                continue
            issues.append(
                f"**Stage `{stg_name}` Gate Failure**: {sm.gate_message or 'Gate check failed'}"
            )
        if sm.draft_artifacts:
            issues.append(
                f"**Stage `{stg_name}` Draft Artifacts (Not Gate-Verified)**: {', '.join(f'`{p}`' for p in sm.draft_artifacts)}"
            )

    # Check test failures
    if test_report_file.exists():
        try:
            with open(test_report_file, encoding="utf-8") as f:
                tr_data = json.load(f)
            for fail in tr_data.get("failures", []):
                t_name = fail.get("test", "Test")
                t_msg = fail.get("traceback_summary", "failed")
                issues.append(f"**Test Failure (`{t_name}`)**: {t_msg}")
        except Exception:
            pass

    # Check review criticals & majors (known issues)
    if review_json_file.exists():
        try:
            with open(review_json_file, encoding="utf-8") as f:
                rev_data = json.load(f)
            for fn in rev_data.get("findings", []):
                sev_raw = str(fn.get("severity", "")).lower()
                if sev_raw in {"critical", "major"}:
                    loc = (
                        f"{fn.get('file')}:{fn.get('line')}"
                        if fn.get("line")
                        else str(fn.get("file") or "-")
                    )
                    desc = fn.get("description") or fn.get("message") or ""
                    rec = fn.get("recommendation")
                    entry = f"**Review Finding ({sev_raw.upper()})** at `{loc}`: {desc}"
                    if rec:
                        entry += f" _(Recommendation: {rec})_"
                    issues.append(entry)
        except Exception:
            pass

    if issues:
        for idx, issue in enumerate(issues, start=1):
            lines.append(f"{idx}. {issue}")
    else:
        lines.append("No active known issues. All gates and stages completed cleanly.")
    lines.append("")

    # Assemble and apply secret redaction
    raw_markdown = "\n".join(lines)
    redacted_markdown = redact_secrets(raw_markdown)

    # Save to runs/<run_id>/RUN_REPORT.md
    report_file = run_dir / "RUN_REPORT.md"
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(redacted_markdown)

    return redacted_markdown
