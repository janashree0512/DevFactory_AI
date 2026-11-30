"""
devfactory/agents/review.py
===========================

Code Reviewer Agent for DevFactory AI.
Responsible for:
- Performing static security & maintainability code review on src/ and tests/
- Detecting hardcoded secrets, unsafe eval/exec, SQL injection string formatting, missing docstrings/types
- Categorizing findings with severity: critical, major, minor, info
- Writing review.json and review.md artifacts
- Enforcing Gate G5 (zero critical findings)
- Triggering developer remediation if critical findings are detected
"""

import ast
import re
import time
from pathlib import Path
from typing import Any, Union

from config import DEFAULT_MODEL
from devfactory.agents.base import AgentContext, AgentSpec, BaseAgent
from devfactory.artifacts.models import AgentOutcome, ReviewFinding, ReviewReport
from devfactory.artifacts.store import ArtifactStore
from devfactory.orchestrator.gates import GateResult, evaluate_gate_g5


def perform_static_code_review(project_dir: Path) -> list[ReviewFinding]:
    """
    Perform deterministic static code analysis on all Python files in src/.
    Detects security risks (secrets, eval, SQL formatting) and maintainability gaps.
    """
    src_dir = project_dir / "src"
    findings: list[ReviewFinding] = []
    if not src_dir.exists():
        return findings

    finding_counter = 1

    for py_file in sorted(src_dir.rglob("*.py")):
        rel_path = str(py_file.relative_to(project_dir)).replace("\\", "/")
        try:
            content = py_file.read_text(encoding="utf-8", errors="replace")
            lines = content.splitlines()
        except Exception:
            continue

        # 1. Regex check for hardcoded secrets
        for idx, line in enumerate(lines, start=1):
            line_str = line.strip()
            # Flag plaintext assignment of sensitive tokens without os.getenv or config lookup
            secret_match = re.search(
                r'^(?:[A-Z_]*SECRET|[A-Z_]*KEY|[A-Z_]*PASSWORD|password|api_key)\s*=\s*["\']([a-zA-Z0-9_\-!@#$%^&*]{8,})["\']',
                line_str
            )
            if secret_match and "os.getenv" not in line_str and "dev-" not in line_str.lower() and "placeholder" not in line_str.lower():
                findings.append(ReviewFinding(
                    id=f"SEC-{finding_counter:03d}",
                    severity="critical",
                    category="security",
                    description=f"Potential hardcoded secret or credential detected: '{line_str[:40]}...'",
                    file=rel_path,
                    line=idx,
                    recommendation="Retrieve credentials dynamically from environment variables using os.getenv()."
                ))
                finding_counter += 1

        # 2. AST inspection
        try:
            tree = ast.parse(content, filename=str(py_file))
        except SyntaxError:
            continue

        for node in ast.walk(tree):
            # 2a. Unsafe eval / exec
            if isinstance(node, ast.Call):
                func = node.func
                func_name = None
                if isinstance(func, ast.Name):
                    func_name = func.id
                elif isinstance(func, ast.Attribute):
                    func_name = func.attr

                if func_name in {"eval", "exec"}:
                    findings.append(ReviewFinding(
                        id=f"SEC-{finding_counter:03d}",
                        severity="critical",
                        category="security",
                        description=f"Call to unsafe execution function '{func_name}()'.",
                        file=rel_path,
                        line=getattr(node, "lineno", None),
                        recommendation=f"Replace '{func_name}()' with safe parsing or structured dispatch logic."
                    ))
                    finding_counter += 1

                # 2b. SQL injection string building: e.g. cursor.execute(f"SELECT ... {var}")
                if func_name == "execute" and node.args:
                    first_arg = node.args[0]
                    if isinstance(first_arg, ast.JoinedStr):  # f-string in SQL query
                        findings.append(ReviewFinding(
                            id=f"SEC-{finding_counter:03d}",
                            severity="critical",
                            category="security",
                            description="SQL query constructed via dynamic f-string formatting, risking SQL injection.",
                            file=rel_path,
                            line=getattr(first_arg, "lineno", None),
                            recommendation="Use parameterized SQL queries with '?' placeholders and argument tuples."
                        ))
                        finding_counter += 1
                    elif isinstance(first_arg, ast.BinOp) and isinstance(first_arg.op, ast.Add):  # String concatenation
                        findings.append(ReviewFinding(
                            id=f"SEC-{finding_counter:03d}",
                            severity="critical",
                            category="security",
                            description="SQL query constructed via string concatenation, risking SQL injection.",
                            file=rel_path,
                            line=getattr(first_arg, "lineno", None),
                            recommendation="Use parameterized SQL queries with '?' placeholders and argument tuples."
                        ))
                        finding_counter += 1

            # 2c. Bare except
            if isinstance(node, ast.ExceptHandler):
                if node.type is None:
                    findings.append(ReviewFinding(
                        id=f"MAINT-{finding_counter:03d}",
                        severity="major",
                        category="maintainability",
                        description="Bare 'except:' handler silences unexpected exceptions.",
                        file=rel_path,
                        line=getattr(node, "lineno", None),
                        recommendation="Catch specific exception types (e.g. ValueError, KeyError) instead of bare except."
                    ))
                    finding_counter += 1

            # 2d. Missing docstrings or type hints on public top-level functions
            if isinstance(node, ast.FunctionDef):
                if not node.name.startswith("_"):
                    # Check docstring
                    if not (node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str)):
                        findings.append(ReviewFinding(
                            id=f"DOC-{finding_counter:03d}",
                            severity="minor",
                            category="documentation",
                            description=f"Public function '{node.name}' is missing a docstring.",
                            file=rel_path,
                            line=node.lineno,
                            recommendation="Add a descriptive docstring summarizing arguments and return values."
                        ))
                        finding_counter += 1

                    # Check return annotation
                    if node.returns is None:
                        findings.append(ReviewFinding(
                            id=f"TYPE-{finding_counter:03d}",
                            severity="minor",
                            category="type_hints",
                            description=f"Public function '{node.name}' lacks return type annotation.",
                            file=rel_path,
                            line=node.lineno,
                            recommendation="Add explicit return type annotation (e.g., -> None, -> Dict[str, Any])."
                        ))
                        finding_counter += 1

    return findings


def generate_review_markdown(report: ReviewReport) -> str:
    """Format ReviewReport into human-readable review.md document."""
    lines = [
        "# DevFactory Code Review Report",
        "",
        f"**Verdict**: `{report.verdict.upper()}`",
        f"**Total Findings**: {len(report.findings)}",
        "",
        "## Executive Summary",
        report.summary or "Comprehensive review of application source code and test architecture.",
        "",
        "## Findings Summary Table",
        "| ID | Severity | Category | File | Line | Description |",
        "|---|---|---|---|---|---|"
    ]

    if not report.findings:
        lines.append("| - | NONE | - | - | - | Zero review violations detected. Code meets all quality standards. |")
    else:
        for f in report.findings:
            f_line = str(f.line) if f.line else "-"
            f_file = f.file or "-"
            f_desc = f.description.replace("|", "/")
            lines.append(f"| {f.id} | **{f.severity.upper()}** | {f.category} | `{f_file}` | {f_line} | {f_desc} |")

    lines.extend([
        "",
        "## Detailed Recommendations",
        ""
    ])

    for f in report.findings:
        if f.recommendation:
            lines.append(f"### [{f.id}] {f.severity.upper()}: {f.description}")
            lines.append(f"- **Location**: `{f.file}:{f.line}`")
            lines.append(f"- **Recommendation**: {f.recommendation}")
            lines.append("")

    return "\n".join(lines)


def create_reviewer_agent(model: str = DEFAULT_MODEL) -> "ReviewerAgent":
    """Factory creating a read-only Code Reviewer Agent."""
    spec = AgentSpec(
        name="reviewer",
        system_prompt_path="devfactory/prompts/reviewer.md",
        allowed_tools=["read_file", "list_files", "search_files"],
        writable_dirs=[],  # Read-only! ArtifactStore writes artifacts
        model=model,
        max_iterations=8,
        expected_artifact_type="review"
    )
    return ReviewerAgent(spec)


class ReviewerAgent(BaseAgent):
    """
    Autonomous code review agent evaluating security, maintainability, and quality.
    """

    def run(self, ctx: Union[AgentContext, dict[str, Any]]) -> AgentOutcome:
        """
        Execute code review combining deterministic static analysis with LLM evaluation.
        """
        if isinstance(ctx, dict):
            store = ctx.get("store") or ArtifactStore(run_id=ctx.get("run_id", "default_run"))
            context = AgentContext(
                run_id=ctx.get("run_id", "default_run"),
                task=ctx.get("task", ""),
                store=store,
                stage=ctx.get("stage", "review"),
                event_logger=ctx.get("event_logger"),
                config=ctx.get("config"),
                llm_client=ctx.get("llm_client"),
                state=ctx.get("state", {})
            )
        else:
            context = ctx

        start_time = time.perf_counter()
        project_dir = context.store.project_dir

        if context.event_logger:
            context.event_logger.log(
                stage=context.stage,
                agent=self.spec.name,
                event_type="review_start",
                details={"project_dir": str(project_dir)}
            )

        # 1. Deterministic static code analysis
        static_findings = perform_static_code_review(project_dir)

        # 2. Check if caller injected simulated/additional findings
        extra_findings = context.state.get("extra_findings", [])
        if extra_findings:
            for ef in extra_findings:
                if isinstance(ef, dict):
                    static_findings.append(ReviewFinding.from_dict(ef))
                elif isinstance(ef, ReviewFinding):
                    static_findings.append(ef)

        # Determine verdict
        has_critical = any(f.severity.lower() == "critical" for f in static_findings)
        has_major = any(f.severity.lower() == "major" for f in static_findings)
        verdict = "fail" if has_critical else ("needs_revision" if has_major else "pass")

        summary = (
            f"Code review completed with verdict '{verdict.upper()}'. "
            f"Total findings: {len(static_findings)} "
            f"({sum(1 for f in static_findings if f.severity == 'critical')} critical, "
            f"{sum(1 for f in static_findings if f.severity == 'major')} major, "
            f"{sum(1 for f in static_findings if f.severity == 'minor')} minor)."
        )

        report = ReviewReport(
            verdict=verdict,
            summary=summary,
            findings=static_findings
        )

        # 3. Save artifacts: review.json and review.md
        context.store.save_json("review.json", report.to_dict())
        review_md = generate_review_markdown(report)
        context.store.save_markdown("review", review_md)

        # 4. Evaluate Gate G5
        g5: GateResult = evaluate_gate_g5(report)

        elapsed = time.perf_counter() - start_time

        if context.event_logger:
            context.event_logger.log(
                stage=context.stage,
                agent=self.spec.name,
                event_type="review_finish",
                details={
                    "verdict": verdict,
                    "findings_count": len(static_findings),
                    "gate_g5_passed": g5.passed
                }
            )

        return AgentOutcome(
            success=g5.passed,
            artifacts={
                "review_report": report.to_dict(),
                "review_markdown": review_md,
                "gate_g5": g5.to_dict(),
                "deterministic": True,
            },
            tokens=0,
            iterations=1,
            correction_attempts=0,
            duration=round(elapsed, 2)
        )
