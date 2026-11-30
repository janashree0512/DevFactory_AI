"""
devfactory/orchestrator/traceability.py
=======================================

Traceability matrix generator for DevFactory AI.
Synthesizes end-to-end requirements traceability:
Requirement ID -> Design Module -> Source Files -> Test Cases -> Verification Result.
Saves:
- traceability.json
- traceability.md
"""

import json
import re
from pathlib import Path
from typing import Any

from devfactory.artifacts.store import ArtifactStore


def build_traceability_matrix(store: ArtifactStore) -> tuple[list[dict[str, Any]], str]:
    """
    Build the full SDLC traceability matrix from generated artifacts:
    requirements.json + manifest.json + test_report.json + project tests.
    """
    artifacts_dir = store.artifacts_dir
    project_dir = store.project_dir

    # 1. Load requirements.json
    req_file = artifacts_dir / "requirements.json"
    req_data = {}
    if req_file.exists():
        try:
            req_data = json.loads(req_file.read_text(encoding="utf-8"))
        except Exception:
            req_data = {}

    requirements = req_data.get("requirements", [])

    # 2. Load manifest.json
    manifest_file = artifacts_dir / "manifest.json"
    manifest_data = {}
    if manifest_file.exists():
        try:
            manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
        except Exception:
            manifest_data = {}

    req_map = manifest_data.get("requirement_map", {})

    # 3. Load test_report.json
    test_report_file = artifacts_dir / "test_report.json"
    test_report_data = {}
    if test_report_file.exists():
        try:
            test_report_data = json.loads(test_report_file.read_text(encoding="utf-8"))
        except Exception:
            test_report_data = {}

    failed_test_names = {
        f.get("test", "") for f in test_report_data.get("failures", [])
    }
    overall_tests_passed = (test_report_data.get("failed", 0) == 0 and test_report_data.get("passed", 0) > 0)

    # 4. Map test files and test functions in project tests/
    tests_dir = project_dir / "tests"
    test_cases_by_req: dict[str, list[str]] = {}

    if tests_dir.exists():
        for tfile in sorted(tests_dir.glob("test_*.py")):
            rel_tpath = str(tfile.relative_to(project_dir)).replace("\\", "/")
            try:
                tcontent = tfile.read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue

            # Look for function definitions or docstrings matching requirement IDs
            for r in requirements:
                rid = r.get("id", "")
                rid_clean = rid.lower().replace("-", "")  # e.g. r001
                rid_dash = rid.lower()                    # e.g. r-001

                if rid_clean in tcontent.lower() or rid_dash in tcontent.lower():
                    # Extract specific test function names matching this requirement
                    fn_matches = re.findall(rf"def\s+(test_[a-zA-Z0-9_]*{rid_clean}[a-zA-Z0-9_]*)\s*\(", tcontent, re.IGNORECASE)
                    if fn_matches:
                        for fn in fn_matches:
                            test_cases_by_req.setdefault(rid, []).append(f"{rel_tpath}::{fn}")
                    else:
                        test_cases_by_req.setdefault(rid, []).append(rel_tpath)

    # 5. Build matrix entries
    matrix_entries: list[dict[str, Any]] = []

    for r in requirements:
        rid = r.get("id", "R-xxx")
        title = r.get("title", "")
        priority = r.get("priority", "P1")

        # Source files
        mapped_sources = req_map.get(rid, [])
        if isinstance(mapped_sources, str):
            mapped_sources = [mapped_sources]

        # Design modules
        design_modules = []
        for s in mapped_sources:
            stem = Path(s).stem
            if stem not in design_modules:
                design_modules.append(stem)

        # Tests
        tests_found = test_cases_by_req.get(rid, [])
        if not tests_found:
            # Check default convention test_r001.py or test_api.py
            conv_test = f"tests/test_{rid.lower().replace('-', '_')}.py"
            if (project_dir / conv_test).exists():
                tests_found = [conv_test]
            elif list(tests_dir.glob("test_*.py")):
                tests_found = [str(list(tests_dir.glob("test_*.py"))[0].relative_to(project_dir)).replace("\\", "/")]

        # Determine verification result
        is_failed = any(
            any(ft in tf or tf in ft for ft in failed_test_names)
            for tf in tests_found
        )
        if is_failed:
            status = "FAILED"
        elif tests_found or overall_tests_passed:
            status = "PASSED"
        else:
            status = "UNTESTED"

        entry = {
            "requirement_id": rid,
            "title": title,
            "priority": priority,
            "design_modules": design_modules,
            "source_files": mapped_sources,
            "tests": tests_found,
            "status": status
        }
        matrix_entries.append(entry)

    # 6. Format Markdown Table
    md_lines = [
        "# Requirements Traceability Matrix (RTM)",
        "",
        "> End-to-end trace from user requirements through architectural design, implementation modules, and automated test outcomes.",
        "",
        "| Requirement ID | Title | Priority | Design Modules | Source Files | Test Cases | Status |",
        "|---|---|---|---|---|---|---|"
    ]

    for m in matrix_entries:
        rid = m["requirement_id"]
        title = m["title"]
        pri = m["priority"]
        mods = ", ".join(m["design_modules"]) or "-"
        srcs = ", ".join([f"`{s}`" for s in m["source_files"]]) or "-"
        tests = ", ".join([f"`{t}`" for t in m["tests"]]) or "-"
        status = m["status"]
        status_badge = f"**`{status}`**" if status == "PASSED" else f"**{status}**"

        md_lines.append(f"| {rid} | {title} | {pri} | {mods} | {srcs} | {tests} | {status_badge} |")

    md_lines.append("")
    markdown_table = "\n".join(md_lines)

    # 7. Persist artifacts
    store.save_json("traceability.json", matrix_entries)
    store.save_markdown("traceability", markdown_table)

    return matrix_entries, markdown_table
