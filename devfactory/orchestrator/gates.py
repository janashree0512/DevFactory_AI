"""
devfactory/orchestrator/gates.py
================================
Quality gates evaluated between SDLC stages:
- Gate G1: Requirements specification validity
- Gate G2: Architectural design manifest validity
- Gate G3: Developer code compilation and ruff linting
"""

import json
import py_compile
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Union

from devfactory.artifacts.models import ReviewReport, TestReport
from devfactory.artifacts.validators import validate_design_manifest, validate_requirements_doc


@dataclass
class GateResult:
    """Result of evaluating a quality gate."""
    name: str
    passed: bool
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "message": self.message,
            "details": self.details
        }


def evaluate_gate_g1(artifacts_dir: Path) -> GateResult:
    """
    Gate G1 (Requirements Gate):
    Validates that requirements.json exists and strictly conforms to requirements schema.
    """
    req_file = artifacts_dir / "requirements.json"
    if not req_file.exists():
        return GateResult(
            name="G1",
            passed=False,
            message="Gate G1 failed: requirements.json not found in artifacts directory.",
            details={"file": str(req_file)}
        )
    try:
        data = json.loads(req_file.read_text(encoding="utf-8"))
        is_valid, err = validate_requirements_doc(data)
        if not is_valid:
            return GateResult(
                name="G1",
                passed=False,
                message=f"Gate G1 failed: {err}",
                details={"error": err}
            )
        return GateResult(
            name="G1",
            passed=True,
            message="Gate G1 passed: Requirements specification is valid.",
            details={"requirements_count": len(data.get("requirements", []))}
        )
    except Exception as exc:
        return GateResult(
            name="G1",
            passed=False,
            message=f"Gate G1 failed with error: {exc}",
            details={"exception": str(exc)}
        )


def evaluate_gate_g2(artifacts_dir: Path) -> GateResult:
    """
    Gate G2 (Design Manifest Gate):
    Validates that manifest.json exists and conforms to DesignManifest schema.
    """
    manifest_file = artifacts_dir / "manifest.json"
    if not manifest_file.exists():
        return GateResult(
            name="G2",
            passed=False,
            message="Gate G2 failed: manifest.json not found in artifacts directory.",
            details={"file": str(manifest_file)}
        )
    try:
        data = json.loads(manifest_file.read_text(encoding="utf-8"))
        is_valid, err = validate_design_manifest(data)
        if not is_valid:
            return GateResult(
                name="G2",
                passed=False,
                message=f"Gate G2 failed: {err}",
                details={"error": err}
            )
        return GateResult(
            name="G2",
            passed=True,
            message="Gate G2 passed: Design manifest is valid.",
            details={
                "modules_count": len(data.get("modules", [])),
                "files_count": len(data.get("files", []))
            }
        )
    except Exception as exc:
        return GateResult(
            name="G2",
            passed=False,
            message=f"Gate G2 failed with error: {exc}",
            details={"exception": str(exc)}
        )


def evaluate_gate_g3(project_dir: Path, config_file: Path | None = None) -> GateResult:
    """
    Gate G3 (Developer / Code Quality Gate):
    - All Python files in src/ (or project_dir) must compile cleanly (no syntax errors).
    - Ruff linter passes using ruff.toml config.
    """
    src_dir = project_dir / "src" if (project_dir / "src").exists() else project_dir
    py_files = sorted(list(src_dir.rglob("*.py")))

    if not py_files:
        return GateResult(
            name="G3",
            passed=False,
            message=f"Gate G3 failed: No Python files found in {src_dir}.",
            details={"searched_dir": str(src_dir)}
        )

    # 1. Compile check (py_compile)
    compile_failures: list[dict[str, str]] = []
    for f in py_files:
        try:
            py_compile.compile(str(f), doraise=True)
        except py_compile.PyCompileError as exc:
            rel_path = str(f.relative_to(project_dir)) if project_dir in f.parents else f.name
            compile_failures.append({"file": rel_path, "error": str(exc)})
        except SyntaxError as exc:
            rel_path = str(f.relative_to(project_dir)) if project_dir in f.parents else f.name
            compile_failures.append({"file": rel_path, "error": f"SyntaxError: {exc}"})

    if compile_failures:
        return GateResult(
            name="G3",
            passed=False,
            message=f"Gate G3 failed: {len(compile_failures)} file(s) failed compilation.",
            details={"compile_failures": compile_failures}
        )

    # 2. Ruff check
    ruff_config = config_file or (project_dir / "ruff.toml")
    if not ruff_config.exists():
        root_ruff = Path(__file__).resolve().parent.parent.parent / "ruff.toml"
        if root_ruff.exists():
            ruff_config = root_ruff

    cmd = [sys.executable, "-m", "ruff", "check", str(src_dir.resolve())]
    if ruff_config and ruff_config.exists():
        cmd.extend(["--config", str(ruff_config.resolve())])

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(project_dir),
            capture_output=True,
            text=True,
            timeout=30
        )
        ruff_passed = (proc.returncode == 0)
        ruff_output = proc.stdout.strip() if proc.stdout else proc.stderr.strip()
    except Exception as exc:
        ruff_passed = False
        ruff_output = f"Failed to execute ruff: {exc}"

    if not ruff_passed:
        return GateResult(
            name="G3",
            passed=False,
            message=f"Gate G3 failed: ruff check reported linting violations:\n{ruff_output}",
            details={"ruff_output": ruff_output, "files_compiled": len(py_files)}
        )

    return GateResult(
        name="G3",
        passed=True,
        message=f"Gate G3 passed: All {len(py_files)} file(s) compiled successfully and ruff check passed.",
        details={"files_compiled": len(py_files), "ruff_output": ruff_output}
    )


def evaluate_gate_g4(
    test_report: Union[TestReport, dict[str, Any], Path],
    min_coverage: float = 70.0
) -> GateResult:
    """
    Gate G4 (Testing & Quality Gate):
    - All tests must pass (failed == 0 and total > 0).
    - Code coverage must meet or exceed min_coverage (default 70.0%).
    """
    if isinstance(test_report, Path):
        if not test_report.exists():
            return GateResult(
                name="G4",
                passed=False,
                message=f"Gate G4 failed: Test report file not found at {test_report}.",
                details={"file": str(test_report)}
            )
        try:
            report_data = json.loads(test_report.read_text(encoding="utf-8"))
            report = TestReport.from_dict(report_data)
        except Exception as exc:
            return GateResult(
                name="G4",
                passed=False,
                message=f"Gate G4 failed to parse test report: {exc}",
                details={"error": str(exc)}
            )
    elif isinstance(test_report, dict):
        report = TestReport.from_dict(test_report)
    elif isinstance(test_report, TestReport):
        report = test_report
    else:
        return GateResult(
            name="G4",
            passed=False,
            message="Gate G4 failed: Invalid test report format provided.",
            details={"type": type(test_report).__name__}
        )

    # 1. Check for test failures
    if report.failed > 0 or len(report.failures) > 0:
        return GateResult(
            name="G4",
            passed=False,
            message=f"Gate G4 failed: {report.failed} test(s) failed.",
            details={
                "total": report.total,
                "passed": report.passed,
                "failed": report.failed,
                "failures": report.failures,
                "coverage": report.coverage,
                "min_coverage": min_coverage
            }
        )

    # 2. Check total test count
    if report.total == 0 and report.passed == 0:
        return GateResult(
            name="G4",
            passed=False,
            message="Gate G4 failed: No tests were executed (total is 0).",
            details={"total": 0, "passed": 0, "coverage": report.coverage, "min_coverage": min_coverage}
        )

    # 3. Check code coverage threshold
    if report.coverage < min_coverage:
        return GateResult(
            name="G4",
            passed=False,
            message=(
                f"Gate G4 failed: Code coverage {report.coverage:.1f}% is below "
                f"the required threshold of {min_coverage:.1f}%."
            ),
            details={
                "coverage": report.coverage,
                "min_coverage": min_coverage,
                "total": report.total,
                "passed": report.passed
            }
        )

    return GateResult(
        name="G4",
        passed=True,
        message=(
            f"Gate G4 passed: All {report.passed} test(s) passed successfully "
            f"with {report.coverage:.1f}% code coverage (threshold: {min_coverage:.1f}%)."
        ),
        details={
            "total": report.total,
            "passed": report.passed,
            "failed": report.failed,
            "coverage": report.coverage,
            "min_coverage": min_coverage
        }
    )


def evaluate_gate_g5(
    review_report: Union[ReviewReport, dict[str, Any], Path]
) -> GateResult:
    """
    Gate G5 (Code Review Gate):
    - No critical findings allowed (severity == 'critical').
    - If critical findings exist, gate fails so findings can be routed back to Developer.
    """
    if isinstance(review_report, Path):
        if not review_report.exists():
            return GateResult(
                name="G5",
                passed=False,
                message=f"Gate G5 failed: Review report file not found at {review_report}.",
                details={"file": str(review_report)}
            )
        try:
            report_data = json.loads(review_report.read_text(encoding="utf-8"))
            report = ReviewReport.from_dict(report_data)
        except Exception as exc:
            return GateResult(
                name="G5",
                passed=False,
                message=f"Gate G5 failed to parse review report: {exc}",
                details={"error": str(exc)}
            )
    elif isinstance(review_report, dict):
        report = ReviewReport.from_dict(review_report)
    elif isinstance(review_report, ReviewReport):
        report = review_report
    else:
        return GateResult(
            name="G5",
            passed=False,
            message="Gate G5 failed: Invalid review report format provided.",
            details={"type": type(review_report).__name__}
        )

    critical_findings = [f for f in report.findings if f.severity.lower() == "critical"]
    major_findings = [f for f in report.findings if f.severity.lower() == "major"]
    minor_findings = [f for f in report.findings if f.severity.lower() == "minor"]

    if critical_findings:
        return GateResult(
            name="G5",
            passed=False,
            message=f"Gate G5 failed: {len(critical_findings)} critical finding(s) detected in review.",
            details={
                "critical_count": len(critical_findings),
                "critical_findings": [f.to_dict() for f in critical_findings],
                "major_count": len(major_findings),
                "minor_count": len(minor_findings)
            }
        )

    return GateResult(
        name="G5",
        passed=True,
        message=(
            f"Gate G5 passed: Zero critical findings detected "
            f"({len(major_findings)} major, {len(minor_findings)} minor)."
        ),
        details={
            "critical_count": 0,
            "major_count": len(major_findings),
            "minor_count": len(minor_findings),
            "verdict": report.verdict
        }
    )


def evaluate_gate_g6(project_dir: Path) -> GateResult:
    """
    Gate G6 (Documentation Gate):
    - README.md and docs/ (or docs/ARCHITECTURE.md) must exist.
    - README.md must contain explicit sections for setup, usage, and tests.
    """
    readme_path = project_dir / "README.md"
    if not readme_path.exists():
        return GateResult(
            name="G6",
            passed=False,
            message="Gate G6 failed: README.md not found in project directory.",
            details={"missing_file": "README.md"}
        )

    docs_dir = project_dir / "docs"
    arch_doc = docs_dir / "ARCHITECTURE.md"
    if not docs_dir.exists() and not arch_doc.exists():
        return GateResult(
            name="G6",
            passed=False,
            message="Gate G6 failed: Neither docs/ directory nor docs/ARCHITECTURE.md found.",
            details={"missing_file": "docs/ARCHITECTURE.md"}
        )

    readme_content = readme_path.read_text(encoding="utf-8", errors="replace").lower()
    required_sections = ["setup", "usage", "test"]
    missing_sections = []

    for sec in required_sections:
        pattern = rf"(?:#+\s*|\b){sec}(?:\b|s)"
        if not re.search(pattern, readme_content):
            missing_sections.append(sec)

    if missing_sections:
        return GateResult(
            name="G6",
            passed=False,
            message=f"Gate G6 failed: README.md is missing required section(s): {', '.join(missing_sections)}.",
            details={"missing_sections": missing_sections}
        )

    return GateResult(
        name="G6",
        passed=True,
        message="Gate G6 passed: README.md and docs/ exist with all required sections (setup, usage, tests).",
        details={
            "readme_present": True,
            "docs_present": True,
            "required_sections_present": required_sections
        }
    )
