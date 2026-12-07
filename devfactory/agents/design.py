"""
devfactory/agents/design.py
===========================
System Architect Agent: converts requirements into architectural DesignManifest.
"""

import json
from typing import Any, Union

from config import DEFAULT_MODEL
from devfactory.agents.base import AgentContext, AgentSpec, BaseAgent
from devfactory.artifacts.models import AgentOutcome
from devfactory.artifacts.store import ArtifactStore
from devfactory.artifacts.validators import validate_design_manifest


def _render_design_markdown(manifest_data: dict[str, Any]) -> str:
    """Render a deterministic design.md from a validated manifest dictionary."""
    lines: list[str] = ["# System Architecture & Design", ""]
    notes = str(manifest_data.get("architecture_notes") or "").strip()
    if notes:
        lines.extend(["## Architecture Overview", notes, ""])

    modules = manifest_data.get("modules") or []
    if isinstance(modules, list) and modules:
        lines.append("## Components / Modules")
        lines.extend(f"- {m}" for m in modules if str(m).strip())
        lines.append("")

    files = manifest_data.get("files") or []
    if isinstance(files, list) and files:
        lines.append("## Planned Files")
        lines.extend(f"- `{f}`" for f in files if str(f).strip())
        lines.append("")

    data_models = manifest_data.get("data_models") or []
    if isinstance(data_models, list) and data_models:
        lines.append("## Data Models")
        lines.extend(f"- {dm}" for dm in data_models if str(dm).strip())
        lines.append("")

    endpoints = manifest_data.get("endpoints") or []
    if isinstance(endpoints, list) and endpoints:
        lines.append("## APIs / Interfaces")
        lines.extend(f"- {ep}" for ep in endpoints if str(ep).strip())
        lines.append("")

    req_map = manifest_data.get("requirement_map") or {}
    if isinstance(req_map, dict) and req_map:
        lines.append("## Implementation Plan (Requirement Mapping)")
        for rid, paths in req_map.items():
            lines.append(f"- **{rid}**: {', '.join(str(p) for p in (paths or []))}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


class DesignAgent(BaseAgent):
    """Architect agent enforcing manifest validation against all generated requirements."""

    def run(self, ctx: Union[AgentContext, dict[str, Any]]) -> AgentOutcome:
        if isinstance(ctx, dict):
            store = ctx.get("store") or ArtifactStore(run_id=ctx.get("run_id", "default_run"))
            context = AgentContext(
                run_id=ctx.get("run_id", "default_run"),
                task=ctx.get("task", ""),
                store=store,
                stage=ctx.get("stage", "design"),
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
        if outcome.success:
            req_file = context.store.artifacts_dir / "requirements.json"
            man_file = context.store.artifacts_dir / "manifest.json"
            manifest_data = outcome.artifacts.get("manifest")
            if manifest_data is None and man_file.exists():
                try:
                    manifest_data = json.loads(man_file.read_text(encoding="utf-8"))
                except Exception:
                    manifest_data = None

            des_file = context.store.artifacts_dir / "design.md"
            if des_file.is_file():
                des_text = des_file.read_text(encoding="utf-8", errors="replace").strip()
                if not des_text:
                    outcome.success = False
                    outcome.error = "Design artifact 'design.md' is empty."
                    return outcome
            elif isinstance(manifest_data, dict):
                des_file.write_text(_render_design_markdown(manifest_data), encoding="utf-8")
            else:
                outcome.success = False
                outcome.error = "Design artifact 'design.md' is missing or empty."
                return outcome

            if req_file.exists() and isinstance(manifest_data, dict):
                try:
                    req_doc = json.loads(req_file.read_text(encoding="utf-8"))
                    if isinstance(req_doc, dict):
                        req_items = list(req_doc.get("requirements", []) or []) + list(
                            req_doc.get("non_functional_requirements", []) or []
                        )
                        expected_reqs = [
                            str(item.get("id", "")).strip()
                            for item in req_items
                            if isinstance(item, dict) and str(item.get("id", "")).strip()
                        ]
                        if expected_reqs:
                            ok, err = validate_design_manifest(
                                manifest_data, expected_requirements=expected_reqs
                            )
                            if not ok:
                                outcome.success = False
                                outcome.error = err
                                return outcome
                except Exception:
                    pass
        return outcome


def create_design_agent(model: str = DEFAULT_MODEL) -> BaseAgent:
    spec = AgentSpec(
        name="DesignAgent",
        system_prompt_path="devfactory/prompts/design.md",
        allowed_tools=["read_file", "create_file", "update_plan"],
        writable_dirs=["artifacts"],
        model=model,
        max_iterations=10,
        max_history_messages=16,
        expected_artifact_type="manifest",
    )
    return DesignAgent(spec)
