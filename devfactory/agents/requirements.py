"""
devfactory/agents/requirements.py
=================================
Requirements Analyst Agent: transforms raw product goals into structured RequirementsDoc.
"""

import json
from typing import Any, Union

from config import DEFAULT_MODEL
from devfactory.agents.base import AgentContext, AgentSpec, BaseAgent, resolve_project_idea
from devfactory.artifacts.models import AgentOutcome
from devfactory.artifacts.store import ArtifactStore
from devfactory.artifacts.validators import (
    check_artifact_idea_alignment,
    validate_requirements_doc,
)


def _render_requirements_markdown(req_data: dict[str, Any]) -> str:
    """Render a deterministic human-readable requirements.md from validated requirements JSON."""
    project_name = str(req_data.get("project_name") or "Project").strip()
    summary = str(req_data.get("summary") or "").strip()
    lines: list[str] = [f"# {project_name} — Requirements", ""]
    if summary:
        lines.extend(["## Project Overview", summary, ""])

    target_users = req_data.get("target_users") or req_data.get("target_audience")
    if isinstance(target_users, list) and target_users:
        lines.append("## Target Users")
        lines.extend(f"- {u}" for u in target_users if str(u).strip())
        lines.append("")
    elif isinstance(target_users, str) and target_users.strip():
        lines.extend(["## Target Users", target_users.strip(), ""])

    for section_title, key in (
        ("Functional Requirements", "requirements"),
        ("Non-Functional Requirements", "non_functional_requirements"),
    ):
        items = req_data.get(key) or []
        if not isinstance(items, list) or not items:
            continue
        lines.append(f"## {section_title}")
        for item in items:
            if not isinstance(item, dict):
                continue
            rid = str(item.get("id") or "").strip()
            title = str(item.get("title") or "").strip()
            prio = str(item.get("priority") or "").strip()
            desc = str(item.get("description") or "").strip()
            header = f"### {rid}: {title}" if rid else f"### {title}"
            if prio:
                header += f" ({prio})"
            lines.append(header)
            if desc:
                lines.append(desc)
            criteria = item.get("acceptance_criteria") or []
            if isinstance(criteria, list) and criteria:
                lines.append("Acceptance Criteria:")
                lines.extend(f"- {c}" for c in criteria if str(c).strip())
            lines.append("")

    for section_title, key in (("Constraints", "constraints"), ("Assumptions", "assumptions")):
        items = req_data.get(key) or []
        if isinstance(items, list) and items:
            lines.append(f"## {section_title}")
            lines.extend(f"- {x}" for x in items if str(x).strip())
            lines.append("")
        elif isinstance(items, str) and items.strip():
            lines.extend([f"## {section_title}", items.strip(), ""])

    return "\n".join(lines).rstrip() + "\n"


class RequirementsAgent(BaseAgent):
    """Requirements analyst enforcing requirements.md + requirements.json and idea alignment."""

    def run(self, ctx: Union[AgentContext, dict[str, Any]]) -> AgentOutcome:
        if isinstance(ctx, dict):
            store = ctx.get("store") or ArtifactStore(run_id=ctx.get("run_id", "default_run"))
            context = AgentContext(
                run_id=ctx.get("run_id", "default_run"),
                task=ctx.get("task", ""),
                store=store,
                stage=ctx.get("stage", "requirements"),
                event_logger=ctx.get("event_logger"),
                config=ctx.get("config"),
                llm_client=ctx.get("llm_client"),
                state=ctx.get("state", {}),
                project_idea=ctx.get("project_idea")
                or (ctx.get("state", {}) or {}).get("project_idea", ""),
            )
        else:
            context = ctx

        outcome = super().run(context)
        if not outcome.success:
            return outcome

        req_data = outcome.artifacts.get("requirements")
        req_json_path = context.store.artifacts_dir / "requirements.json"
        if req_data is None and req_json_path.is_file():
            try:
                loaded = json.loads(req_json_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    req_data = loaded
            except Exception:
                req_data = None

        if isinstance(req_data, dict):
            ok_schema, schema_err = validate_requirements_doc(req_data)
            if not ok_schema:
                outcome.success = False
                outcome.error = schema_err
                return outcome
            resolved_idea = resolve_project_idea(context)
            ok_align, align_err = check_artifact_idea_alignment(resolved_idea, req_data)
            if not ok_align:
                outcome.success = False
                outcome.error = align_err
                return outcome

        req_md = context.store.artifacts_dir / "requirements.md"
        if req_md.is_file():
            if not req_md.read_text(encoding="utf-8", errors="replace").strip():
                outcome.success = False
                outcome.error = "Requirements artifact 'requirements.md' is empty."
                return outcome
        elif isinstance(req_data, dict):
            req_md.write_text(_render_requirements_markdown(req_data), encoding="utf-8")
        else:
            outcome.success = False
            outcome.error = "Requirements artifact 'requirements.md' is missing or empty."
            return outcome

        return outcome


def create_requirements_agent(model: str = DEFAULT_MODEL) -> BaseAgent:
    spec = AgentSpec(
        name="RequirementsAgent",
        system_prompt_path="devfactory/prompts/requirements.md",
        allowed_tools=["read_file", "create_file", "update_plan"],
        writable_dirs=["artifacts"],
        model=model,
        expected_artifact_type="requirements",
    )
    return RequirementsAgent(spec)
