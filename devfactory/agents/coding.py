"""
devfactory/agents/coding.py
===========================
Developer Agent: implements project source files file-by-file in dependency order
from manifest.json and design.md under least-privilege boundaries (writable: src/ only).
"""

import json
import py_compile
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Union

from agent.agent import AgentResult
from config import DEFAULT_MODEL, load_config
from devfactory.agents.base import AgentContext, AgentSpec, BaseAgent, DevFactoryCodeMateAgent
from devfactory.artifacts.models import AgentOutcome
from devfactory.artifacts.store import ArtifactStore
from devfactory.orchestrator.gates import GateResult, evaluate_gate_g3


class DeveloperAgent(BaseAgent):
    """
    Developer / Coding Agent:
    - Allowed tools: create_file, edit_file, read_file, list_files, search_files, execute_python, run_shell
    - Writable directories: src/ only
    - Implements files in dependency order from manifest.json
    - Performs py_compile and quick import checks after each file
    - Evaluates Gate G3 upon completion
    """

    def __init__(self, spec: AgentSpec | None = None):
        default_spec = AgentSpec(
            name="DeveloperAgent",
            system_prompt_path="devfactory/prompts/developer.md",
            allowed_tools=[
                "create_file", "edit_file", "read_file",
                "list_files", "search_files", "execute_python", "run_shell"
            ],
            writable_dirs=["src"],
            model=DEFAULT_MODEL,
            max_iterations=10,
            max_history_messages=10
        )
        super().__init__(spec or default_spec)

    @staticmethod
    def order_files_by_dependency(manifest: dict[str, Any]) -> list[str]:
        """
        Extract src/ files and sort them in dependency order using manifest['modules'].
        """
        all_files = manifest.get("files", [])
        src_files = [f.replace("\\", "/") for f in all_files if f.startswith("src/")]

        if not src_files and manifest.get("modules"):
            src_files = [f"src/{m}.py" for m in manifest["modules"]]

        modules = manifest.get("modules", [])

        def module_priority(fpath: str) -> int:
            stem = Path(fpath).stem.lower()
            for idx, mod in enumerate(modules):
                m_clean = mod.lower()
                if stem == m_clean or stem.startswith(m_clean) or m_clean in stem:
                    return idx
            if "main" in stem or "app" in stem:
                return 9999
            return 5000

        return sorted(src_files, key=module_priority)

    def _extract_file_context(
        self,
        target_file: str,
        manifest: dict[str, Any],
        design_md: str,
        implemented_files: list[str],
        project_dir: Path
    ) -> str:
        """
        Build a concise prompt context for a single file to keep token usage small.
        """
        stem = Path(target_file).stem
        context_lines = [f"Target File: {target_file}"]

        # Endpoints & data models relevant
        data_models = manifest.get("data_models", [])
        if data_models:
            context_lines.append(f"Data Models Defined in Architecture: {'; '.join(data_models[:6])}")

        endpoints = manifest.get("endpoints", [])
        relevant_endpoints = [ep for ep in endpoints if stem in ep.lower() or "api" in ep.lower()]
        if relevant_endpoints:
            context_lines.append(f"Relevant Endpoints: {'; '.join(relevant_endpoints[:5])}")

        # Summary of previous files to facilitate clean imports
        if implemented_files:
            prior_summary = []
            for prev in implemented_files[-3:]:
                p_path = project_dir / prev
                if p_path.exists():
                    p_content = p_path.read_text(encoding="utf-8", errors="replace")
                    # Extract class and def headers
                    headers = [
                        line.strip()
                        for line in p_content.splitlines()
                        if line.startswith("class ") or line.startswith("def ")
                    ][:4]
                    if headers:
                        prior_summary.append(f"{prev} defines: {', '.join(headers)}")
                    else:
                        prior_summary.append(f"{prev} (available to import)")
            if prior_summary:
                context_lines.append("Prerequisite Modules Implemented:")
                context_lines.extend([f"- {s}" for s in prior_summary])

        return "\n".join(context_lines)

    def _verify_file(self, target_file: str, project_dir: Path) -> tuple[bool, str | None]:
        """
        Compile (py_compile) and run a quick import check on the newly implemented file.
        """
        full_path = project_dir / target_file
        if not full_path.exists():
            return False, f"File '{target_file}' was not created on disk."

        # 1. py_compile check
        try:
            py_compile.compile(str(full_path), doraise=True)
        except (py_compile.PyCompileError, SyntaxError) as exc:
            return False, f"py_compile SyntaxError: {exc}"

        # 2. Quick import check
        stem = full_path.stem
        proj_abs = str(project_dir.resolve())
        src_abs = str((project_dir / "src").resolve())
        import_cmd = (
            f"import sys\n"
            f"sys.path.insert(0, r'{proj_abs}')\n"
            f"sys.path.insert(0, r'{src_abs}')\n"
            f"try:\n"
            f"    import src.{stem}\n"
            f"except ImportError:\n"
            f"    import {stem}\n"
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-c", import_cmd],
                cwd=str(project_dir),
                capture_output=True,
                text=True,
                timeout=10
            )
            if proc.returncode != 0:
                err_text = proc.stderr.strip() or proc.stdout.strip()
                # If error is due to missing external runtime dependency (e.g. fastapi, pydantic), that's acceptable in sandbox
                if "No module named" in err_text and not any(f.stem in err_text for f in (project_dir / "src").glob("*.py")):
                    return True, None
                return False, f"Import check failed: {err_text}"
        except subprocess.TimeoutExpired:
            return False, "Import check timed out."
        except Exception as exc:
            return False, f"Import check execution error: {exc}"

        return True, None

    def run(self, ctx: Union[AgentContext, dict[str, Any]]) -> AgentOutcome:
        """
        Implement the project file by file from manifest.json in dependency order.
        """
        if isinstance(ctx, dict):
            store = ctx.get("store") or ArtifactStore(run_id=ctx.get("run_id", "default_run"))
            context = AgentContext(
                run_id=ctx.get("run_id", "default_run"),
                task=ctx.get("task", ""),
                store=store,
                stage=ctx.get("stage", "development"),
                event_logger=ctx.get("event_logger"),
                config=ctx.get("config"),
                llm_client=ctx.get("llm_client"),
                state=ctx.get("state", {})
            )
        else:
            context = ctx

        # Check for manifest.json
        manifest_path = context.store.artifacts_dir / "manifest.json"
        if not manifest_path.exists() or context.state.get("single_task", False):
            # Fall back to single-task execution through BaseAgent
            return super().run(context)

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        design_path = context.store.artifacts_dir / "design.md"
        design_md = design_path.read_text(encoding="utf-8") if design_path.exists() else ""

        # Prepare workspace & copy ruff.toml
        project_dir = context.store.project_dir
        src_dir = project_dir / "src"
        src_dir.mkdir(parents=True, exist_ok=True)

        root_ruff = (context.config.project_root if context.config else Path.cwd()) / "ruff.toml"
        target_ruff = project_dir / "ruff.toml"
        if root_ruff.exists() and not target_ruff.exists():
            shutil.copy(root_ruff, target_ruff)

        # Order files by dependency
        ordered_files = self.order_files_by_dependency(manifest)

        base_cfg = context.config or load_config(strict_api_key=False)
        agent_config = replace(
            base_cfg,
            workspace_dir=project_dir,
            model_name=self.spec.model,
            max_iterations=self.spec.max_iterations,
            max_history_messages=self.spec.max_history_messages,
            max_tool_output_chars=8000,
            require_user_approval=False
        )

        scoped_registry = self.build_scoped_registry(agent_config)
        system_prompt = self.spec.load_system_prompt(project_root=agent_config.project_root)

        total_tokens = 0
        total_iterations = 0
        total_corrections = 0
        per_file_metrics: dict[str, Any] = {}
        implemented_files: list[str] = []
        start_time = time.perf_counter()

        if context.event_logger:
            context.event_logger.log(
                stage=context.stage,
                agent=self.spec.name,
                event_type="developer_start",
                details={"files_to_implement": ordered_files}
            )

        # Only reuse existing files when explicitly allowed via reuse_existing=True
        # (for example `scripts/run_step4_live.py --reuse-existing`).  Every
        # `factory.py run` starts in a new directory with reuse_existing=False.
        reuse_existing = context.state.get("reuse_existing", False)

        for target_file in ordered_files:
            if reuse_existing and (project_dir / target_file).exists():
                is_ok, _ = self._verify_file(target_file, project_dir)
                if is_ok:
                    implemented_files.append(target_file)
                    per_file_metrics[target_file] = {
                        "iterations": 0,
                        "tokens": 0,
                        "verified": True,
                        "status": "reused",
                    }
                    continue

            file_ctx_str = self._extract_file_context(
                target_file=target_file,
                manifest=manifest,
                design_md=design_md,
                implemented_files=implemented_files,
                project_dir=project_dir
            )

            file_task = (
                f"Implement source module '{target_file}' according to the architecture.\n\n"
                f"{file_ctx_str}\n\n"
                f"Requirements:\n"
                f"1. DIRECT ACTION: On your very first turn, call 'create_file' with filename='{target_file}' and provide the full Python code. Do NOT list files or read files; all context and definitions are provided above.\n"
                f"2. Write clean, complete code with type annotations and docstrings. No placeholder 'pass'.\n"
                f"3. Ensure the file compiles without syntax errors."
            )

            file_agent = DevFactoryCodeMateAgent(
                system_prompt=system_prompt,
                config=agent_config,
                registry=scoped_registry,
                llm_client=context.llm_client,
                auto_approve=True
            )

            if context.event_logger:
                context.event_logger.log(
                    stage=context.stage,
                    agent=self.spec.name,
                    event_type="file_start",
                    details={"file": target_file}
                )

            # Primary implementation turn
            res: AgentResult = file_agent.run(file_task, max_iterations=6)
            f_tokens = res.total_tokens
            f_iters = res.iterations
            f_corrections = 0

            # Verification: py_compile & import check
            is_ok, verify_err = self._verify_file(target_file, project_dir)

            # If failed, attempt repair turn
            if not is_ok:
                f_corrections += 1
                total_corrections += 1
                if context.event_logger:
                    context.event_logger.log(
                        stage=context.stage,
                        agent=self.spec.name,
                        event_type="compile_failure",
                        details={"file": target_file, "error": verify_err}
                    )

                fix_prompt = (
                    f"Verification failed for '{target_file}':\n"
                    f"{verify_err}\n\n"
                    f"DIRECT ACTION: Immediately overwrite '{target_file}' using 'create_file' with the complete, corrected Python code so that it compiles and imports cleanly. Do NOT call list_files."
                )
                fix_res = file_agent.run(fix_prompt, max_iterations=4)
                f_tokens += fix_res.total_tokens
                f_iters += fix_res.iterations
                is_ok, verify_err = self._verify_file(target_file, project_dir)

            total_tokens += f_tokens
            total_iterations += f_iters
            implemented_files.append(target_file)
            per_file_metrics[target_file] = {
                "iterations": f_iters,
                "tokens": f_tokens,
                "verified": is_ok,
                "error": verify_err
            }

            if context.event_logger:
                context.event_logger.log(
                    stage=context.stage,
                    agent=self.spec.name,
                    event_type="file_finish",
                    details={
                        "file": target_file,
                        "verified": is_ok,
                        "iterations": f_iters,
                        "tokens": f_tokens,
                        "error": verify_err
                    }
                )

        # Gate G3 Evaluation
        g3: GateResult = evaluate_gate_g3(project_dir, config_file=target_ruff)
        elapsed = time.perf_counter() - start_time

        overall_success = g3.passed and all(m.get("verified", False) for m in per_file_metrics.values())

        if context.event_logger:
            context.event_logger.log(
                stage=context.stage,
                agent=self.spec.name,
                event_type="gate_g3_evaluation",
                details=g3.to_dict()
            )

        return AgentOutcome(
            success=overall_success,
            artifacts={
                "files": implemented_files,
                "gate_g3": g3.to_dict()
            },
            tokens=total_tokens,
            iterations=total_iterations,
            correction_attempts=total_corrections,
            duration=round(elapsed, 4),
            error=g3.message if not g3.passed else None,
            per_file_metrics=per_file_metrics
        )


def create_developer_agent(model: str = DEFAULT_MODEL) -> DeveloperAgent:
    """Instantiate a DeveloperAgent container."""
    spec = AgentSpec(
        name="DeveloperAgent",
        system_prompt_path="devfactory/prompts/developer.md",
        allowed_tools=[
            "create_file", "edit_file", "read_file",
            "list_files", "search_files", "execute_python", "run_shell"
        ],
        writable_dirs=["src"],
        model=model,
        max_iterations=10,
        max_history_messages=10
    )
    return DeveloperAgent(spec)


def create_coding_agent(model: str = DEFAULT_MODEL) -> DeveloperAgent:
    """Backward compatibility alias for DeveloperAgent."""
    return create_developer_agent(model=model)
