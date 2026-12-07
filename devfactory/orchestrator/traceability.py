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

import ast
import json
import logging
import re
import warnings
from pathlib import Path
from typing import Any

from devfactory.artifacts.store import ArtifactStore

logger = logging.getLogger("DevFactory.Traceability")

_STOPWORDS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "of",
    "to",
    "in",
    "for",
    "with",
    "by",
    "on",
    "at",
    "from",
    "as",
    "is",
    "be",
    "are",
    "was",
    "were",
    "that",
    "this",
    "it",
    "via",
    "using",
    "into",
    "test",
    "tests",
    "verify",
}


def _extract_keywords(text: str) -> set[str]:
    """Extract lowercased meaningful alphanumeric keywords from free text."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return {t for t in tokens if len(t) > 1 and t not in _STOPWORDS}


def _extract_test_name_keywords(fn_name: str, rid: str) -> set[str]:
    """Extract meaningful keywords from a test function name, stripping 'test' and R-ID."""
    rid_clean = rid.lower().replace("-", "").replace("_", "")
    rid_dash = rid.lower()
    rid_under = rid.lower().replace("-", "_")

    cleaned = fn_name.lower()
    for pat in (rid_dash, rid_under, rid_clean):
        if pat:
            cleaned = re.sub(rf"(?:^|_){re.escape(pat)}(?=$|_)", "_", cleaned)
    tokens = [t for t in cleaned.split("_") if t]
    return {t for t in tokens if len(t) > 1 and t not in _STOPWORDS}


def _strip_rid_from_text(text: str, rid: str) -> str:
    """Remove requirement ID occurrences from text before keyword extraction."""
    rid_clean = rid.lower().replace("-", "").replace("_", "")
    rid_dash = rid.lower()
    rid_under = rid.lower().replace("-", "_")
    cleaned = text.lower()
    for pat in (rid_dash, rid_under, rid_clean):
        if pat:
            cleaned = re.sub(rf"(?<![a-z0-9]){re.escape(pat)}(?![a-z0-9])", " ", cleaned)
    return cleaned


def _test_mentions_req_id(fn_name: str, fn_doc: str, rid: str) -> bool:
    """
    Return True ONLY if the test function's name or docstring explicitly mentions
    the requirement ID (e.g. test_r001_... or [R-001] in docstring).
    """
    if not rid:
        return False
    rid_clean = rid.lower().replace("-", "").replace("_", "")
    rid_dash = rid.lower()
    rid_under = rid.lower().replace("-", "_")

    name_lower = fn_name.lower()
    for pat in (rid_clean, rid_under, rid_dash):
        if pat and re.search(rf"(?:^|_){re.escape(pat)}(?=$|_)", name_lower):
            return True

    if fn_doc:
        doc_lower = fn_doc.lower()
        for pat in (rid_dash, rid_under, rid_clean):
            if pat and re.search(rf"(?<![a-z0-9]){re.escape(pat)}(?![a-z0-9])", doc_lower):
                return True

    return False


def _is_test_path(path_str: str) -> bool:
    """Return True if path_str points to a test file or test directory."""
    norm = path_str.replace("\\", "/").strip().lstrip("./")
    parts = [p for p in norm.split("/") if p]
    if not parts:
        return False
    if "tests" in parts:
        return True
    name = parts[-1]
    return name.startswith("test_") or name == "conftest.py"


def _path_exists_in_project(path_str: str, project_dir: Path) -> bool:
    """Return True if path_str (or bare module name) exists inside project_dir."""
    norm = path_str.replace("\\", "/").strip()
    if not norm:
        return False
    if (project_dir / norm).exists():
        return True
    if "/" not in norm and not norm.endswith(".py"):
        if (project_dir / "src" / f"{norm}.py").exists() or (project_dir / f"{norm}.py").exists():
            return True
    return False


def _extract_test_functions(tfile: Path) -> list[tuple[str, str, str]]:
    """
    Parse a test file via AST and return (qual_name, fn_name, docstring)
    for every test_* function or Test* method.
    """
    content = tfile.read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(content, filename=str(tfile))
    results: list[tuple[str, str, str]] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test_"):
                results.append((node.name, node.name, ast.get_docstring(node) or ""))
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub.name.startswith(
                    "test_"
                ):
                    results.append(
                        (f"{node.name}::{sub.name}", sub.name, ast.get_docstring(sub) or "")
                    )
    return results


def build_traceability_matrix(store: ArtifactStore) -> tuple[list[dict[str, Any]], str]:
    """
    Build the full SDLC traceability matrix from generated artifacts:
    requirements.json + manifest.json + test_report.json + project tests.
    Maps tests strictly by explicit R-ID in the test function name or docstring [R-xxx],
    checks keyword alignment with the requirement title, and marks unmapped items UNTESTED.
    """
    artifacts_dir = store.artifacts_dir
    project_dir = store.project_dir

    # 1. Load requirements.json
    req_file = artifacts_dir / "requirements.json"
    req_data: dict[str, Any] = {}
    if req_file.exists():
        try:
            req_data = json.loads(req_file.read_text(encoding="utf-8"))
        except Exception:
            req_data = {}

    requirements = list(req_data.get("requirements", []) or []) + list(
        req_data.get("non_functional_requirements", []) or []
    )

    # 2. Load manifest.json
    manifest_file = artifacts_dir / "manifest.json"
    manifest_data: dict[str, Any] = {}
    if manifest_file.exists():
        try:
            manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
        except Exception:
            manifest_data = {}

    req_map = manifest_data.get("requirement_map", {})

    # 3. Load test_report.json
    test_report_file = artifacts_dir / "test_report.json"
    test_report_data: dict[str, Any] = {}
    if test_report_file.exists():
        try:
            test_report_data = json.loads(test_report_file.read_text(encoding="utf-8"))
        except Exception:
            test_report_data = {}

    failed_test_names = {
        f.get("test", "") for f in test_report_data.get("failures", []) if f.get("test")
    }
    has_passing_test_run = test_report_data.get("passed", 0) > 0

    # 3b. Load state.json if present for gate evidence
    gate_evidence: dict[str, Any] = {}
    state_file = store.run_dir / "state.json"
    if state_file.is_file():
        try:
            state_data = json.loads(state_file.read_text(encoding="utf-8"))
            stages_map = state_data.get("stages", {}) if isinstance(state_data, dict) else {}
            for stg_name, stg_info in stages_map.items():
                if not isinstance(stg_info, dict):
                    continue
                gname = stg_info.get("gate_name")
                if gname:
                    gate_evidence[stg_name] = {
                        "gate": gname,
                        "passed": stg_info.get("gate_passed"),
                        "status": stg_info.get("status"),
                        "message": stg_info.get("gate_message"),
                    }
        except Exception:
            gate_evidence = {}

    # 4. Collect all test_* functions from project tests/ via AST
    tests_dir = project_dir / "tests"
    discovered_tests: list[
        tuple[str, str, str, str]
    ] = []  # (rel_tpath, qual_name, fn_name, docstring)

    if tests_dir.exists():
        for tfile in sorted(tests_dir.rglob("test_*.py")):
            rel_tpath = str(tfile.relative_to(project_dir)).replace("\\", "/")
            try:
                for qual_name, fn_name, fn_doc in _extract_test_functions(tfile):
                    discovered_tests.append((rel_tpath, qual_name, fn_name, fn_doc))
            except Exception:
                continue

    # Precompute title keywords across all requirements to detect cross-requirement mislabeling
    all_title_kws: dict[str, set[str]] = {
        str(req.get("id", "")): _extract_keywords(str(req.get("title", ""))) for req in requirements
    }

    # 5. Build matrix entries (strict ID mapping + title-keyword verification)
    matrix_entries: list[dict[str, Any]] = []

    for r in requirements:
        rid = r.get("id", "R-xxx")
        title = r.get("title", "")
        description = r.get("description", "")
        priority = r.get("priority", "P1")

        # Source files & Design modules (mark missing paths with "(missing)",
        # and never list test files as design modules)
        raw_sources = req_map.get(rid, [])
        if isinstance(raw_sources, str):
            raw_sources = [raw_sources]

        mapped_sources: list[str] = []
        design_modules: list[str] = []
        for s in raw_sources:
            s_str = str(s).replace("\\", "/").strip()
            exists_in_proj = _path_exists_in_project(s_str, project_dir)
            src_label = s_str if exists_in_proj else f"{s_str} (missing)"
            if src_label not in mapped_sources:
                mapped_sources.append(src_label)

            if _is_test_path(s_str):
                continue
            stem = Path(s_str).stem
            mod_label = stem if exists_in_proj else f"{stem} (missing)"
            if mod_label not in design_modules:
                design_modules.append(mod_label)

        # Match tests ONLY by explicit R-ID in test name or docstring
        title_kw = _extract_keywords(title)
        req_text_kw = _extract_keywords(f"{title} {description}")

        tests_found: list[str] = []
        req_warnings: list[str] = []

        for rel_tpath, qual_name, fn_name, fn_doc in discovered_tests:
            if not _test_mentions_req_id(fn_name, fn_doc, rid):
                continue

            test_id = f"{rel_tpath}::{qual_name}"
            test_name_kw = _extract_test_name_keywords(fn_name, rid)
            doc_kw = _extract_keywords(_strip_rid_from_text(fn_doc, rid))
            shared_title_kw = title_kw & test_name_kw

            # Title-keyword check: warn when the test name shares no keyword with requirement title
            if title_kw and not shared_title_kw:
                warn_msg = (
                    f"Keyword mismatch for {rid} ('{title}'): "
                    f"test '{test_id}' shares no keyword with requirement title."
                )
                logger.warning(warn_msg)
                warnings.warn(warn_msg, UserWarning, stacklevel=2)
                req_warnings.append(warn_msg)

                # Reject attribution when the test's keywords do not match the requirement's text
                if test_name_kw and not (test_name_kw & req_text_kw):
                    continue
                if not test_name_kw and doc_kw and not (doc_kw & req_text_kw):
                    continue
            elif title_kw and shared_title_kw:
                # Cross-requirement conflict check: reject mislabeled tests whose action keyword
                # belongs to a different requirement and is absent from this requirement's text.
                unmatched_name_kw = test_name_kw - req_text_kw
                conflicting_rid = None
                if unmatched_name_kw:
                    for other_rid, other_kw in all_title_kws.items():
                        if other_rid == rid or not other_kw:
                            continue
                        if (unmatched_name_kw & other_kw) and shared_title_kw.issubset(other_kw):
                            conflicting_rid = other_rid
                            break
                if conflicting_rid is not None:
                    warn_msg = (
                        f"Keyword mismatch for {rid} ('{title}'): "
                        f"test '{test_id}' matches {conflicting_rid} rather than '{title}'."
                    )
                    logger.warning(warn_msg)
                    warnings.warn(warn_msg, UserWarning, stacklevel=2)
                    req_warnings.append(warn_msg)
                    continue

            if test_id not in tests_found:
                tests_found.append(test_id)

        # Determine verification result honestly
        if not tests_found:
            status = "UNTESTED"
        else:
            is_failed = any(
                any(ft in tf or tf in ft for ft in failed_test_names) for tf in tests_found
            )
            if is_failed:
                status = "FAILED"
            elif has_passing_test_run:
                status = "PASSED"
            else:
                status = "UNTESTED"

        test_files = sorted({tf.split("::", 1)[0] for tf in tests_found})
        entry = {
            "requirement_id": rid,
            "title": title,
            "priority": priority,
            "acceptance_criteria": list(r.get("acceptance_criteria", []) or []),
            "design_modules": design_modules,
            "source_files": mapped_sources,
            "test_files": test_files,
            "tests": tests_found,
            "test_result": {
                "status": status,
                "tests_matched": len(tests_found),
                "coverage": test_report_data.get("coverage"),
                "report_passed": test_report_data.get("passed"),
                "report_failed": test_report_data.get("failed"),
            },
            "status": status,
            "gate_evidence": gate_evidence,
            "warnings": req_warnings,
        }
        matrix_entries.append(entry)

    # 6. Format Markdown Table
    md_lines = [
        "# Requirements Traceability Matrix (RTM)",
        "",
        "> End-to-end trace from user requirements through architectural design, implementation modules, and automated test outcomes.",
        "",
        "| Requirement ID | Title | Priority | Design Modules | Source Files | Test Cases | Status | Warnings |",
        "|---|---|---|---|---|---|---|---|",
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
        warns = "; ".join(m["warnings"]).replace("|", "\\|") if m["warnings"] else "-"

        md_lines.append(
            f"| {rid} | {title} | {pri} | {mods} | {srcs} | {tests} | {status_badge} | {warns} |"
        )

    md_lines.append("")
    markdown_table = "\n".join(md_lines)

    # 7. Persist artifacts
    store.save_json("traceability.json", matrix_entries)
    store.save_markdown("traceability", markdown_table)

    return matrix_entries, markdown_table
