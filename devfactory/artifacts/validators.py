"""
devfactory/artifacts/validators.py
==================================

Schema and structural validators for DevFactory SDLC artifacts:
- RequirementsDoc
- DesignManifest
- TestReport
- ReviewReport

Returns (is_valid: bool, error_message: Optional[str]).
Used by BaseAgent to verify outputs and trigger repair retries.
"""

import json
import re
from typing import Any


def validate_json_string(raw: str) -> tuple[bool, str | None, dict[str, Any] | None]:
    """
    Attempt to parse raw text into a JSON dictionary.
    Supports markdown code-fence unwrapping (e.g. ```json ... ```).
    """
    if not isinstance(raw, str):
        return False, "Input must be a string containing JSON.", None

    clean = raw.strip()
    # Strip markdown code blocks if wrapped
    if "```" in clean:
        match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", clean)
        if match:
            clean = match.group(1).strip()

    try:
        data = json.loads(clean)
        if not isinstance(data, dict):
            return False, f"Expected JSON object (dict), but got {type(data).__name__}.", None
        return True, None, data
    except json.JSONDecodeError as exc:
        return False, f"Malformed JSON: {exc.msg} at line {exc.lineno} column {exc.colno}.", None


def validate_requirements_doc(data: dict[str, Any]) -> tuple[bool, str | None]:
    """
    Validate structure and fields of a RequirementsDoc.
    Enforces:
    - Non-empty project_name and summary.
    - Non-empty list of requirements.
    - Unique IDs across all requirements (e.g. R-001, R-002...).
    - At least one testable acceptance criterion per requirement.
    """
    if not isinstance(data, dict):
        return False, "RequirementsDoc must be a JSON dictionary."

    project_name = data.get("project_name")
    if not project_name or not str(project_name).strip():
        return False, "RequirementsDoc missing required non-empty 'project_name'."

    summary = data.get("summary")
    if not summary or not str(summary).strip():
        return False, "RequirementsDoc missing required non-empty 'summary'."

    requirements = data.get("requirements")
    if not isinstance(requirements, list) or len(requirements) == 0:
        return False, "RequirementsDoc must contain a non-empty list of 'requirements'."

    seen_ids = set()
    all_reqs = list(requirements)
    if isinstance(data.get("non_functional_requirements"), list):
        all_reqs.extend(data["non_functional_requirements"])

    for idx, req in enumerate(all_reqs):
        if not isinstance(req, dict):
            return False, f"Requirement at index {idx} must be a dictionary object."
        for req_field in ["id", "title", "description"]:
            if not req.get(req_field) or not str(req[req_field]).strip():
                return False, f"Requirement at index {idx} missing required field '{req_field}'."

        req_id = str(req["id"]).strip()
        if req_id in seen_ids:
            return False, f"Duplicate requirement ID '{req_id}' detected. IDs must be unique."
        seen_ids.add(req_id)

        if "priority" in req and req["priority"] not in {
            "P0",
            "P1",
            "P2",
            "Critical",
            "High",
            "Medium",
            "Low",
        }:
            return False, f"Requirement '{req_id}' has invalid priority '{req.get('priority')}'."

        ac = req.get("acceptance_criteria")
        if not isinstance(ac, list) or len(ac) == 0:
            return (
                False,
                f"Requirement '{req_id}' must have at least one testable acceptance criterion.",
            )

    return True, None


def validate_design_manifest(
    data: dict[str, Any], expected_requirements: list[str] | None = None
) -> tuple[bool, str | None]:
    """
    Validate structure and fields of a DesignManifest.
    Enforces:
    - Non-empty modules and files lists.
    - Every file path is relative and inside src/ or tests/.
    - No duplicate files in files list.
    - Every requirement is mapped in requirement_map.
    """
    if not isinstance(data, dict):
        return False, "DesignManifest must be a JSON dictionary."

    required_list_fields = ["modules", "files"]
    for field_name in required_list_fields:
        val = data.get(field_name)
        if not isinstance(val, list) or len(val) == 0:
            return False, f"DesignManifest missing required non-empty list '{field_name}'."

    files = data["files"]
    # Check no duplicate files
    if len(files) != len(set(files)):
        return False, "DesignManifest contains duplicate file paths in 'files'."

    # Check every file path is relative and inside src/ or tests/
    for f in files:
        if not isinstance(f, str) or not f.strip():
            return False, "DesignManifest contains empty or non-string file path."
        f_clean = f.strip().replace("\\", "/")
        if f_clean.startswith("/") or re.match(r"^[a-zA-Z]:", f_clean) or f_clean.startswith("~"):
            return False, f"File path '{f}' must be relative, not absolute."
        if not (f_clean.startswith("src/") or f_clean.startswith("tests/")):
            return (
                False,
                f"File path '{f}' is invalid. Every file path must be inside src/ or tests/.",
            )

    requirement_map = data.get("requirement_map")
    if not isinstance(requirement_map, dict) or len(requirement_map) == 0:
        return False, "DesignManifest missing required non-empty dictionary 'requirement_map'."

    for req_id, mapped in requirement_map.items():
        if not isinstance(mapped, list) or len(mapped) == 0:
            return (
                False,
                f"Requirement '{req_id}' in requirement_map must be mapped to at least one module or file.",
            )

    if expected_requirements:
        missing_reqs = [r for r in expected_requirements if r not in requirement_map]
        if missing_reqs:
            return (
                False,
                f"The following requirements are not mapped in requirement_map: {missing_reqs}",
            )

    return True, None


def validate_test_report(data: dict[str, Any]) -> tuple[bool, str | None]:
    """Validate structure and fields of a TestReport."""
    if not isinstance(data, dict):
        return False, "TestReport must be a JSON dictionary."

    for count_field in ["total", "passed", "failed"]:
        if count_field not in data or not isinstance(data[count_field], int):
            return False, f"TestReport missing integer field '{count_field}'."

    total = data["total"]
    passed = data["passed"]
    failed = data["failed"]
    skipped = data.get("skipped", 0)
    if not isinstance(skipped, int) or skipped < 0:
        return False, f"TestReport 'skipped' must be a non-negative integer (got {skipped})."

    if passed + failed + skipped > total:
        return (
            False,
            f"TestReport total count ({total}) is less than passed ({passed}) + failed ({failed}) + skipped ({skipped}).",
        )

    if "failures" in data and not isinstance(data["failures"], list):
        return False, "TestReport 'failures' must be a list."

    if "coverage" in data:
        cov = data["coverage"]
        if not isinstance(cov, (int, float)) or not (0.0 <= cov <= 100.0):
            return (
                False,
                f"TestReport 'coverage' must be a numeric value between 0.0 and 100.0 (got {cov}).",
            )

    return True, None


def validate_review_report(data: dict[str, Any]) -> tuple[bool, str | None]:
    """Validate structure and fields of a ReviewReport."""
    if not isinstance(data, dict):
        return False, "ReviewReport must be a JSON dictionary."

    verdict = data.get("verdict")
    allowed_verdicts = {"pass", "fail", "needs_revision"}
    if verdict not in allowed_verdicts:
        return False, f"ReviewReport 'verdict' must be one of {allowed_verdicts} (got '{verdict}')."

    findings = data.get("findings")
    if not isinstance(findings, list):
        return False, "ReviewReport 'findings' must be a list."

    allowed_severities = {"critical", "major", "minor", "info"}
    for idx, f in enumerate(findings):
        if not isinstance(f, dict):
            return False, f"Review finding at index {idx} must be a dictionary."
        if not f.get("id"):
            return False, f"Review finding at index {idx} missing 'id'."
        sev = f.get("severity", "info").lower()
        if sev not in allowed_severities:
            return False, f"Review finding '{f.get('id')}' has invalid severity '{sev}'."
        if not f.get("description"):
            return False, f"Review finding '{f.get('id')}' missing 'description'."

    return True, None


_ALIGNMENT_STOPWORDS = {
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
    "build",
    "create",
    "using",
    "python",
    "sqlite",
    "flask",
    "fastapi",
    "system",
    "application",
    "app",
    "web",
    "cli",
    "api",
    "rest",
    "restful",
    "service",
    "project",
    "tool",
    "users",
    "user",
    "can",
    "where",
    "manage",
    "management",
    "data",
    "local",
    "simple",
    "lightweight",
}


def _domain_keywords(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return {t for t in tokens if len(t) >= 3 and t not in _ALIGNMENT_STOPWORDS}


def check_artifact_idea_alignment(
    project_idea: str, artifact_data: dict[str, Any] | str
) -> tuple[bool, str | None]:
    """
    Verify that generated artifact content aligns with the active run's project_idea
    rather than containing stale content from an unrelated project.
    """
    idea_clean = (project_idea or "").strip()
    if not idea_clean:
        return True, None
    idea_kws = _domain_keywords(idea_clean)
    if len(idea_kws) < 2:
        return True, None

    if isinstance(artifact_data, dict):
        artifact_text = json.dumps(artifact_data, ensure_ascii=False)
    else:
        artifact_text = str(artifact_data or "")
    if len(artifact_text.strip()) < 20:
        return False, "Generated artifact content is empty or too short to match project idea."

    art_lower = artifact_text.lower()
    art_tokens = set(re.findall(r"[a-z0-9]+", art_lower))
    for kw in idea_kws:
        stem = kw.rstrip("s") if len(kw) > 4 else kw
        if kw in art_tokens or any(stem in tok for tok in art_tokens):
            return True, None

    return (
        False,
        f"Artifact content does not match the active project idea '{idea_clean[:80]}' "
        "(possible stale or unrelated project artifact).",
    )


VALIDATOR_MAP = {
    "requirements": validate_requirements_doc,
    "requirements_doc": validate_requirements_doc,
    "design": validate_design_manifest,
    "design_manifest": validate_design_manifest,
    "manifest": validate_design_manifest,
    "test_report": validate_test_report,
    "testing": validate_test_report,
    "review": validate_review_report,
    "review_report": validate_review_report,
}


def validate_artifact(artifact_type: str, data: Any) -> tuple[bool, str | None]:
    """
    Dispatch validation to the corresponding validator function based on artifact_type.
    """
    key = artifact_type.lower().strip()
    validator = VALIDATOR_MAP.get(key)
    if not validator:
        return True, None  # No strict schema required for unspecified artifact type
    return validator(data)
