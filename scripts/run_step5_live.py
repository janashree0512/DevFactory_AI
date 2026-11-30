"""
scripts/run_step5_live.py
=========================
Executes a live run demonstrating the Step 5 Tester-Debugger feedback loop:
1. Demonstrates a failing test traced to requirement R-004.
2. Debugger diagnoses the failure using agent/diagnostics.py and patches src/ using edit_file.
3. Tester re-runs pytest with coverage (pytest-cov).
4. Demonstrates the passing re-run and Gate G4 evaluation.
"""

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import load_config
from devfactory.agents.debugging import create_debugger_agent
from devfactory.artifacts.models import TestReport
from devfactory.artifacts.store import ArtifactStore
from devfactory.observability.events import EventLogger
from devfactory.orchestrator.gates import evaluate_gate_g4
from tools.execution_tool import run_tests
from tools.file_tools import edit_file


def main():
    print("=" * 80)
    print("DevFactory AI - Step 5 Live Execution: Tester-Debugger Feedback Loop")
    print("Target: Library Management Loan Fine Calculation (runs/run_step5_demo)")
    print("=" * 80)

    base_cfg = load_config(strict_api_key=False)
    run_id = "run_step5_demo"
    store = ArtifactStore(run_id=run_id)
    EventLogger(run_id=run_id)

    cfg = replace(
        base_cfg,
        workspace_dir=store.project_dir,
        require_user_approval=False
    )

    project_dir = store.project_dir
    src_dir = project_dir / "src"
    tests_dir = project_dir / "tests"
    src_dir.mkdir(parents=True, exist_ok=True)
    tests_dir.mkdir(parents=True, exist_ok=True)

    # 1. Setup initial source file with a deliberate logic bug in fine calculation
    source_file = src_dir / "library_calc.py"
    initial_code = (
        '"""Library loan calculation utility."""\n\n'
        'def calculate_overdue_fine(days_overdue: int, daily_rate: float) -> float:\n'
        '    """Calculate late fine based on overdue days and daily rate."""\n'
        '    if days_overdue <= 0:\n'
        '        return 0.0\n'
        '    # BUG: incorrect multiplier (doubling the fine erroneously)\n'
        '    return round(days_overdue * daily_rate * 2.0, 2)\n'
    )
    source_file.write_text(initial_code, encoding="utf-8")

    # 2. Setup requirement-traced test case
    test_file = tests_dir / "test_fines.py"
    test_code = (
        'from src.library_calc import calculate_overdue_fine\n\n'
        'def test_r004_overdue_fine_calculation():\n'
        '    """[R-004] Verify calculation of overdue loan fines based on daily rate."""\n'
        '    fine = calculate_overdue_fine(days_overdue=5, daily_rate=1.50)\n'
        '    assert fine == 7.50, f"Expected fine 7.50, but got {fine}"\n\n'
        'def test_r004_on_time_return_no_fine():\n'
        '    """[R-004] Verify no fine is charged when item is returned on time."""\n'
        '    fine = calculate_overdue_fine(days_overdue=0, daily_rate=1.50)\n'
        '    assert fine == 0.0\n'
    )
    test_file.write_text(test_code, encoding="utf-8")

    print("\n--- STEP 1: Initial Test Run (Demonstrating Failing Test) ---")
    test_res_1 = run_tests(
        path="tests",
        approved=True,
        config=cfg,
        coverage=True,
        cov_path="src"
    )
    report_1 = TestReport(
        total=test_res_1.get("total", 0),
        passed=test_res_1.get("passed", 0),
        failed=test_res_1.get("failed", 0),
        failures=test_res_1.get("failures", []),
        coverage=test_res_1.get("coverage", 0.0),
        summary=test_res_1.get("summary", "")
    )
    store.save_json("test_report.json", report_1.to_dict())

    print(f"Total Tests: {report_1.total}")
    print(f"Passed: {report_1.passed}")
    print(f"Failed: {report_1.failed}")
    print(f"Failures: {report_1.failures}")
    print(f"Stdout/Traceback:\n{test_res_1.get('stdout')}")

    # Check Gate G4 on initial failing run
    g4_initial = evaluate_gate_g4(report_1, min_coverage=70.0)
    print(f"Gate G4 Result (Initial): Passed={g4_initial.passed}")
    print(f"Gate G4 Message: {g4_initial.message}")

    # 3. Debugger diagnoses the failure and patches src/
    print("\n" + "=" * 80)
    print("--- STEP 2: Debugger Diagnosis & Patch Application ---")
    print("=" * 80)
    debugger = create_debugger_agent()
    diag = debugger.diagnose_failure(report_1.failures[0])
    print(f"Diagnosed Category: {diag.category}")
    print(f"Exception: {diag.exception_name}")
    print(f"Actionable Suggestion: {diag.actionable_suggestion}")

    # Apply minimal patch via edit_file strictly inside src/
    print("\nApplying patch to 'src/library_calc.py'...")
    edit_res = edit_file(
        filename="src/library_calc.py",
        old_text="    return round(days_overdue * daily_rate * 2.0, 2)\n",
        new_text="    return round(days_overdue * daily_rate, 2)\n",
        approved=True,
        config=cfg
    )
    print(f"Edit File Result: Success={edit_res.get('success')}, Path={edit_res.get('filename')}")
    print(f"Patched Source Code:\n{source_file.read_text(encoding='utf-8')}")

    # 4. Tester re-runs pytest with coverage
    print("=" * 80)
    print("--- STEP 3: Passing Re-Run & Gate G4 Evaluation ---")
    print("=" * 80)
    test_res_2 = run_tests(
        path="tests",
        approved=True,
        config=cfg,
        coverage=True,
        cov_path="src"
    )
    report_2 = TestReport(
        total=test_res_2.get("total", 0),
        passed=test_res_2.get("passed", 0),
        failed=test_res_2.get("failed", 0),
        failures=test_res_2.get("failures", []),
        coverage=test_res_2.get("coverage", 0.0),
        summary=test_res_2.get("summary", "")
    )
    store.save_json("test_report.json", report_2.to_dict())

    print(f"Total Tests: {report_2.total}")
    print(f"Passed: {report_2.passed}")
    print(f"Failed: {report_2.failed}")
    print(f"Code Coverage: {report_2.coverage}%")
    print(f"Summary: {report_2.summary}")
    print(f"Stdout:\n{test_res_2.get('stdout')}")

    # 5. Gate G4 evaluation
    g4_final = evaluate_gate_g4(report_2, min_coverage=70.0)
    print("=" * 80)
    print("GATE G4 FINAL EVALUATION")
    print("=" * 80)
    print(f"Gate Name: {g4_final.name}")
    print(f"Gate Passed: {g4_final.passed}")
    print(f"Gate Message:\n{g4_final.message}")
    print(f"Gate Details: {g4_final.details}")


if __name__ == "__main__":
    main()
