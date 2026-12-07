"""
devfactory/agents/documenter.py
===============================

Documenter Agent for DevFactory AI.
Responsible for:
- Reading requirements.json, manifest.json, design.md, and source code
- Authoring professional README.md with setup, usage examples, test commands, and requirements table
- Authoring docs/ARCHITECTURE.md reflecting technical design
- Enforcing Gate G6 (README and docs/ exist with setup, usage, and test sections)
- Strictly restricted to writing README.md and files in docs/
"""

import json
import re
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Union

from config import DEFAULT_MODEL, load_config
from devfactory.agents.base import (
    AgentContext,
    AgentSpec,
    BaseAgent,
    DevFactoryCodeMateAgent,
    collect_tool_calls_from_history,
    compute_honest_duration,
    resolve_project_idea,
    safe_metric_int,
    sync_llm_client_model,
)
from devfactory.artifacts.models import AgentOutcome
from devfactory.artifacts.store import ArtifactStore
from devfactory.orchestrator.gates import GateResult, evaluate_gate_g6


def _discover_project_files(project_dir: Path | None) -> tuple[list[str], list[str]]:
    """Return sorted relative (src_files, test_files) present on disk inside project_dir."""
    if project_dir is None or not project_dir.exists():
        return [], []
    src_files: list[str] = []
    test_files: list[str] = []
    src_dir = project_dir / "src"
    if src_dir.exists():
        src_files = sorted(
            str(p.relative_to(project_dir)).replace("\\", "/")
            for p in src_dir.rglob("*.py")
            if "__pycache__" not in p.parts
        )
    tests_dir = project_dir / "tests"
    if tests_dir.exists():
        test_files = sorted(
            str(p.relative_to(project_dir)).replace("\\", "/")
            for p in tests_dir.rglob("test_*.py")
            if "__pycache__" not in p.parts
        )
    return src_files, test_files


def _detect_tech_stack_and_config(
    req_data: dict[str, Any],
    manifest_data: dict[str, Any],
    src_files: list[str],
    project_dir: Path | None,
) -> tuple[list[str], list[str]]:
    """Derive actual project technology stack items and env configuration keys from project artifacts/code."""
    tech_items: list[str] = ["Python 3.10+"]
    seen_lower: set[str] = {"python 3.10+"}

    def _add_tech(label: str) -> None:
        clean = label.strip()
        if clean and clean.lower() not in seen_lower:
            seen_lower.add(clean.lower())
            tech_items.append(clean)

    env_vars: list[str] = []
    seen_env: set[str] = set()

    if project_dir is not None and project_dir.exists():
        req_txt = project_dir / "requirements.txt"
        if req_txt.exists():
            for raw_ln in req_txt.read_text(encoding="utf-8", errors="replace").splitlines():
                line = raw_ln.strip()
                if line and not line.startswith("#") and not line.startswith("-"):
                    pkg = re.split(r"[=<>!~\[]", line, maxsplit=1)[0].strip()
                    if pkg:
                        _add_tech(pkg)

        for rel_f in src_files:
            fpath = project_dir / rel_f
            if not fpath.exists():
                continue
            code = fpath.read_text(encoding="utf-8", errors="replace")
            if "sqlite3" in code:
                _add_tech("SQLite (sqlite3)")
            for pat in (
                r'os\.getenv\(\s*["\']([A-Za-z0-9_]+)["\']',
                r'os\.environ\.get\(\s*["\']([A-Za-z0-9_]+)["\']',
                r'os\.environ\[\s*["\']([A-Za-z0-9_]+)["\']\s*\]',
            ):
                for m in re.findall(pat, code):
                    if m not in seen_env:
                        seen_env.add(m)
                        env_vars.append(m)

    for c in req_data.get("constraints", []) or []:
        c_low = str(c).lower()
        if "sqlite" in c_low:
            _add_tech("SQLite")
        elif "fastapi" in c_low:
            _add_tech("FastAPI")
        elif "flask" in c_low:
            _add_tech("Flask")

    if manifest_data.get("endpoints") and "fastapi" not in seen_lower and "flask" not in seen_lower:
        first_ep = str(manifest_data["endpoints"][0]).strip().split()
        if first_ep and first_ep[0].upper() in {"GET", "POST", "PUT", "DELETE", "PATCH"}:
            _add_tech("REST API")

    _add_tech("pytest")
    return tech_items, env_vars


def _build_dynamic_usage_examples(
    endpoints: list[str],
    src_files: list[str],
    project_name: str,
) -> list[str]:
    """Build project-specific API/CLI usage snippets from actual manifest endpoints or src/ files."""
    if endpoints:
        lines = ["### Endpoints"]
        for ep in endpoints:
            lines.append(f"- `{ep}`")
        lines.append("")
        first_ep = str(endpoints[0]).strip()
        parts = first_ep.split()
        if len(parts) >= 2 and parts[0].upper() in {"GET", "POST", "PUT", "DELETE", "PATCH"}:
            method = parts[0].upper()
            path = parts[1].rstrip(":,")
            lines.extend(
                [
                    "### Example Request",
                    "```bash",
                    f"curl -X {method} http://localhost:8000{path} -H 'Accept: application/json'",
                    "```",
                    "",
                ]
            )
        else:
            lines.extend(
                [
                    "### Example Command",
                    "```bash",
                    f"python -m src.main --help  # {first_ep}",
                    "```",
                    "",
                ]
            )
        return lines

    entrypoint = (
        "src.main"
        if "src/main.py" in src_files
        else (src_files[0].removesuffix(".py").replace("/", ".") if src_files else "src.main")
    )
    return [
        "### Example Execution",
        "```bash",
        f"# Run {project_name}",
        f"python -m {entrypoint}",
        "```",
        "",
    ]


def generate_project_readme(
    req_data: dict[str, Any],
    manifest_data: dict[str, Any],
    design_md: str,
    project_dir: Path | None = None,
    project_idea: str = "",
) -> str:
    """
    Synthesize complete, project-specific README.md adhering to Gate G6 requirements.
    """
    project_name = req_data.get("project_name") or (
        project_idea[:60] if project_idea else "DevFactory AI Application"
    )
    summary = (
        req_data.get("summary") or project_idea or "Python application generated by DevFactory AI."
    )
    reqs = list(req_data.get("requirements", []) or []) + list(
        req_data.get("non_functional_requirements", []) or []
    )
    endpoints = [str(e) for e in (manifest_data.get("endpoints") or [])]
    req_map = manifest_data.get("requirement_map", {})
    src_files, actual_test_files = _discover_project_files(project_dir)
    manifest_tests = [
        str(f).replace("\\", "/")
        for f in (manifest_data.get("files") or [])
        if "tests/" in str(f).replace("\\", "/")
    ]
    available_tests = actual_test_files or manifest_tests

    has_web_endpoints = any(
        ep.strip().split()[0].upper() in {"GET", "POST", "PUT", "DELETE", "PATCH"}
        for ep in endpoints
        if ep.strip()
    )
    entrypoint_mod = (
        "src.main"
        if "src/main.py" in src_files
        else (src_files[0].removesuffix(".py").replace("/", ".") if src_files else "src.main")
    )

    lines = [
        f"# {project_name}",
        "",
        f"> {summary}",
        "",
        "---",
        "",
        "## Overview",
        summary,
        "",
        "## Key Features",
    ]

    for r in reqs:
        r_id = r.get("id", "R-xxx")
        r_title = r.get("title", "")
        r_desc = r.get("description", "")
        lines.append(f"- **{r_id} - {r_title}**: {r_desc}")

    lines.extend(
        [
            "",
            "## Technology Stack",
        ]
    )
    tech_stack, env_vars = _detect_tech_stack_and_config(
        req_data, manifest_data, src_files, project_dir
    )
    for item in tech_stack:
        lines.append(f"- {item}")

    lines.extend(
        [
            "",
            "## Setup & Installation",
            "Follow these steps to set up the local development environment:",
            "",
            "```bash",
            "# 1. Create and activate a Python virtual environment",
            "python -m venv venv",
            "# Windows",
            ".\\venv\\Scripts\\activate",
            "# Linux / macOS",
            "source venv/bin/activate",
            "",
            "# 2. Install required dependencies",
            "pip install -r requirements.txt",
            "```",
            "",
            "## Configuration",
        ]
    )
    if env_vars:
        lines.append("Set the following environment variables as needed:")
        for ev in env_vars:
            lines.append(f"- `{ev}`: Runtime configuration variable read by the application.")
    else:
        lines.append(
            "No mandatory external environment variables are required; local storage and defaults are configured automatically."
        )

    lines.extend(
        [
            "",
            "## How to Run",
            "Launch the application using Python" + (" or uvicorn:" if has_web_endpoints else ":"),
            "",
            "```bash",
            f"python -m {entrypoint_mod}",
        ]
    )
    if has_web_endpoints:
        lines.extend(
            [
                "",
                "# Or launch the ASGI server",
                f"uvicorn {entrypoint_mod}:app --host 0.0.0.0 --port 8000 --reload",
            ]
        )
    lines.extend(
        [
            "```",
            "",
            "## Usage Examples",
            "",
        ]
    )
    lines.extend(_build_dynamic_usage_examples(endpoints, src_files, project_name))

    lines.extend(
        [
            "## How to Run Tests",
            "Execute automated test suites and verify code coverage:",
            "",
            "```bash",
            "# Run all pytest tests",
            "python -m pytest tests -v",
            "",
            "# Run with code coverage report",
            "python -m pytest tests --cov=src --cov-report=term-missing",
            "```",
            "",
            "## Project Structure",
            "```text",
        ]
    )
    tree_entries = (
        src_files
        + available_tests
        + (
            ["requirements.txt"]
            if (project_dir and (project_dir / "requirements.txt").exists())
            else []
        )
    )
    for rel_p in tree_entries or ["src/", "tests/"]:
        lines.append(rel_p)
    lines.extend(
        [
            "```",
            "",
            "## Requirements Traceability Table",
            "| Requirement ID | Title | Priority | Implemented In | Tests |",
            "|---|---|---|---|---|",
        ]
    )

    for r in reqs:
        r_id = r.get("id", "R-xxx")
        r_title = r.get("title", "Feature")
        r_pri = r.get("priority", "P1")
        mapped = req_map.get(r_id, [])
        src_mapped = [str(p) for p in mapped if not str(p).replace("\\", "/").startswith("tests/")]
        test_mapped = [str(p) for p in mapped if str(p).replace("\\", "/").startswith("tests/")]
        impl_files = ", ".join(src_mapped or src_files[:2] or ["src/main.py"])
        test_ref = ", ".join(test_mapped or available_tests[:1] or ["tests/"])
        lines.append(f"| {r_id} | {r_title} | {r_pri} | `{impl_files}` | `{test_ref}` |")

    lines.append("")
    return "\n".join(lines)


def generate_architecture_doc(manifest_data: dict[str, Any], design_md: str) -> str:
    """
    Synthesize docs/ARCHITECTURE.md from design manifest and technical design notes.
    """
    modules = manifest_data.get("modules", [])
    data_models = manifest_data.get("data_models", [])
    endpoints = manifest_data.get("endpoints", [])
    notes = manifest_data.get("architecture_notes") or "Modular Layered Architecture."

    lines = [
        "# System Architecture Specification",
        "",
        "## Architectural Pattern",
        notes,
        "",
        "## Module Decomposition",
        "The application is decomposed into clean, single-responsibility modules:",
        "",
    ]

    for mod in modules:
        lines.append(f"- **`src/{mod}.py`**: Implementation of {mod} service layer and operations.")

    lines.extend(
        [
            "",
            "## Data Models",
        ]
    )
    for dm in data_models:
        lines.append(f"- `{dm}`")

    if endpoints:
        lines.extend(
            [
                "",
                "## API Endpoints",
            ]
        )
        for ep in endpoints:
            lines.append(f"- `{ep}`")

    if design_md:
        lines.extend(["", "## Technical Design Notes", design_md])

    lines.append("")
    return "\n".join(lines)


def create_documenter_agent(model: str = DEFAULT_MODEL) -> "DocumenterAgent":
    """Factory creating a least-privileged Documenter Agent."""
    spec = AgentSpec(
        name="DocumenterAgent",
        system_prompt_path="devfactory/prompts/documenter.md",
        allowed_tools=["create_file", "edit_file", "read_file", "list_files", "search_files"],
        writable_dirs=["README.md", "docs/"],  # STRICTLY README.md and docs/ only
        model=model,
        max_iterations=8,
    )
    return DocumenterAgent(spec)


class DocumenterAgent(BaseAgent):
    """
    Autonomous documentation agent authoring user guides, usage examples,
    and system architecture documentation.
    """

    def run(self, ctx: Union[AgentContext, dict[str, Any]]) -> AgentOutcome:
        """
        Synthesize README.md and docs/ARCHITECTURE.md, then evaluate Gate G6.
        """
        if isinstance(ctx, dict):
            store = ctx.get("store") or ArtifactStore(run_id=ctx.get("run_id", "default_run"))
            context = AgentContext(
                run_id=ctx.get("run_id", "default_run"),
                task=ctx.get("task", ""),
                store=store,
                stage=ctx.get("stage", "documentation"),
                event_logger=ctx.get("event_logger"),
                config=ctx.get("config"),
                llm_client=ctx.get("llm_client"),
                state=ctx.get("state", {}),
                project_idea=ctx.get("project_idea")
                or (ctx.get("state", {}) or {}).get("project_idea", ""),
            )
        else:
            context = ctx

        project_idea = resolve_project_idea(context)
        if project_idea and not context.project_idea:
            context.project_idea = project_idea

        start_time = time.perf_counter()
        project_dir = context.store.project_dir
        docs_dir = project_dir / "docs"
        docs_dir.mkdir(parents=True, exist_ok=True)

        if context.event_logger:
            context.event_logger.log(
                stage=context.stage,
                agent=self.spec.name,
                event_type="documenter_start",
                details={"project_dir": str(project_dir)},
            )

        # 1. Load artifacts: requirements.json, manifest.json, design.md
        req_file = context.store.artifacts_dir / "requirements.json"
        req_data = json.loads(req_file.read_text(encoding="utf-8")) if req_file.exists() else {}

        man_file = context.store.artifacts_dir / "manifest.json"
        manifest_data = (
            json.loads(man_file.read_text(encoding="utf-8")) if man_file.exists() else {}
        )

        design_file = context.store.artifacts_dir / "design.md"
        design_md = design_file.read_text(encoding="utf-8") if design_file.exists() else ""

        readme_path = project_dir / "README.md"
        arch_path = docs_dir / "ARCHITECTURE.md"

        ran_llm = False
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_tokens = 0
        total_iterations = 1
        total_tool_calls = 0
        tool_calls_by_tool: dict[str, int] = {}

        # 2. Run LLM Documenter pass when llm_client is available
        if context.llm_client is not None:
            ran_llm = True
            base_cfg = context.config or load_config(strict_api_key=False)
            agent_config = replace(
                base_cfg,
                workspace_dir=project_dir,
                model_name=self.spec.model,
                max_iterations=self.spec.max_iterations,
                max_history_messages=self.spec.max_history_messages,
                max_tool_output_chars=8000,
                require_user_approval=False,
            )
            scoped_registry = self.build_scoped_registry(agent_config)
            sync_llm_client_model(context.llm_client, self.spec.model)
            system_prompt = self.spec.load_system_prompt(project_root=agent_config.project_root)

            src_files, test_files = _discover_project_files(project_dir)
            src_signatures: list[str] = []
            for rel_src in src_files:
                raw = (project_dir / rel_src).read_text(encoding="utf-8", errors="replace")
                sigs = [
                    ln.strip()
                    for ln in raw.splitlines()
                    if ln.startswith(("class ", "def ", "@app.", "@router."))
                ][:12]
                src_signatures.append(f"- {rel_src}: {', '.join(sigs) if sigs else '(module)'}")

            idea_line = f"Project Idea: {project_idea}\n" if project_idea else ""
            doc_task = (
                f"Generate accurate documentation for project '{req_data.get('project_name', project_idea or 'Project')}'.\n\n"
                f"{idea_line}"
                f"Summary: {req_data.get('summary', project_idea)}\n"
                f"Requirements: {json.dumps([{'id': r.get('id'), 'title': r.get('title'), 'priority': r.get('priority')} for r in req_data.get('requirements', [])])}\n"
                f"Endpoints: {json.dumps(manifest_data.get('endpoints', []))}\n"
                f"Data Models: {json.dumps(manifest_data.get('data_models', []))}\n"
                f"Actual Source Files:\n" + ("\n".join(src_signatures) or "(none)") + "\n"
                f"Actual Test Files: {test_files}\n\n"
                f"INSTRUCTIONS:\n"
                f"1. Call 'create_file' to write 'README.md' (overwrite=True) with sections: Overview, Key Features, "
                f"Technology Stack, Setup & Installation, Configuration, How to Run & Usage Examples (using ONLY real endpoints/CLI commands from above), "
                f"How to Run Tests, Project Structure, and Requirements Traceability Table.\n"
                f"2. Call 'create_file' to write 'docs/ARCHITECTURE.md' (overwrite=True) documenting the actual modules, models, and architecture.\n"
                f"3. Do NOT write to src/ or tests/."
            )

            doc_agent = DevFactoryCodeMateAgent(
                system_prompt=system_prompt,
                config=agent_config,
                registry=scoped_registry,
                llm_client=context.llm_client,
                auto_approve=True,
            )
            res = doc_agent.run(doc_task, max_iterations=self.spec.max_iterations)

            p_tok = safe_metric_int(getattr(res, "total_prompt_tokens", 0))
            c_tok = safe_metric_int(getattr(res, "total_completion_tokens", 0))
            t_tok = safe_metric_int(getattr(res, "total_tokens", 0))
            if t_tok == 0 and (p_tok + c_tok) > 0:
                t_tok = p_tok + c_tok
            total_prompt_tokens = p_tok
            total_completion_tokens = c_tok
            total_tokens = t_tok
            total_iterations = max(1, safe_metric_int(getattr(res, "iterations", 1)))
            tc, tools = collect_tool_calls_from_history(
                getattr(res, "action_history", None),
                event_logger=context.event_logger,
                stage=context.stage,
                agent_name=self.spec.name,
            )
            total_tool_calls = tc
            tool_calls_by_tool = dict(tools)

        # 3. Deterministic fallback / gap fill if files were not created or miss Gate G6 sections
        if not readme_path.exists() or not evaluate_gate_g6(project_dir).passed:
            if not readme_path.exists():
                readme_path.write_text(
                    generate_project_readme(
                        req_data,
                        manifest_data,
                        design_md,
                        project_dir=project_dir,
                        project_idea=project_idea,
                    ),
                    encoding="utf-8",
                )
            if not arch_path.exists():
                arch_path.write_text(
                    generate_architecture_doc(manifest_data, design_md), encoding="utf-8"
                )
            # If README exists from LLM but missed a Gate G6 section, regenerate deterministically
            if not evaluate_gate_g6(project_dir).passed:
                readme_path.write_text(
                    generate_project_readme(
                        req_data,
                        manifest_data,
                        design_md,
                        project_dir=project_dir,
                        project_idea=project_idea,
                    ),
                    encoding="utf-8",
                )

        readme_content = readme_path.read_text(encoding="utf-8")

        # 4. Evaluate Gate G6
        g6: GateResult = evaluate_gate_g6(project_dir)

        elapsed = (
            compute_honest_duration(start_time, total_tokens)
            if ran_llm
            else round(time.perf_counter() - start_time, 4)
        )

        if context.event_logger:
            context.event_logger.log(
                stage=context.stage,
                agent=self.spec.name,
                event_type="documenter_finish",
                details={
                    "gate_g6_passed": g6.passed,
                    "readme_size": len(readme_content),
                    "llm_used": ran_llm,
                    "prompt_tokens": total_prompt_tokens,
                    "completion_tokens": total_completion_tokens,
                    "tokens": total_tokens,
                    "iterations": total_iterations,
                    "tool_calls": total_tool_calls,
                    "tool_calls_by_tool": dict(tool_calls_by_tool),
                    "duration": elapsed,
                },
            )

        return AgentOutcome(
            success=g6.passed,
            artifacts={
                "readme_path": "README.md",
                "architecture_path": "docs/ARCHITECTURE.md",
                "gate_g6": g6.to_dict(),
                "deterministic": not ran_llm,
            },
            tokens=total_tokens,
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            iterations=total_iterations,
            correction_attempts=0,
            tool_calls=total_tool_calls,
            tool_calls_by_tool=dict(tool_calls_by_tool),
            duration=elapsed,
        )
