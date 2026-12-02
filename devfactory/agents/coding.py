"""
devfactory/agents/coding.py
===========================
Developer Agent: implements project source files file-by-file in dependency order
from manifest.json and design.md under least-privilege boundaries (writable: src/ only).
"""

import ast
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
from devfactory.agents.base import (
    AgentContext,
    AgentSpec,
    BaseAgent,
    DevFactoryCodeMateAgent,
    collect_tool_calls_from_history,
    compute_honest_duration,
    merge_tool_counts,
    safe_metric_int,
)
from devfactory.artifacts.models import AgentOutcome
from devfactory.artifacts.store import ArtifactStore
from devfactory.orchestrator.gates import GateResult, evaluate_gate_g3, write_requirements_txt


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
            if stem in {"main", "app"} or stem.startswith(("main_", "app_")):
                return 9999
            base_idx = 5000
            for idx, mod in enumerate(modules):
                m_clean = mod.lower()
                if stem == m_clean or stem.startswith(m_clean) or m_clean in stem:
                    base_idx = idx
                    break
            if stem in {"config", "settings", "constants", "exceptions"}:
                return -2000 + base_idx
            if stem in {"db", "database", "models", "schema", "schemas"}:
                return -1000 + base_idx
            return base_idx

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
        manifest_src = [
            str(f).replace("\\", "/").removesuffix(".py").replace("/", ".")
            for f in manifest.get("files", [])
            if str(f).replace("\\", "/").startswith("src/")
        ]
        if manifest_src:
            context_lines.append(
                f"Allowed Local Import Modules: {', '.join(manifest_src)} "
                "(ONLY import local src.* modules in this list; define classes locally if no dedicated models module is listed)"
            )

        # Endpoints & data models relevant
        data_models = manifest.get("data_models", [])
        if data_models:
            context_lines.append(f"Data Models Defined in Architecture: {'; '.join(data_models[:6])}")

        endpoints = manifest.get("endpoints", [])
        stem_lower = stem.lower()
        is_entrypoint = stem_lower in {"main", "app", "api"}
        if endpoints:
            if is_entrypoint:
                context_lines.append(f"All Endpoints in Manifest: {'; '.join(endpoints)}")
            else:
                # Match endpoints by module stem (ignoring generic router prefixes like routers_)
                noun = stem_lower.replace("routers_", "").replace("router_", "")
                relevant_endpoints = [
                    ep for ep in endpoints
                    if stem_lower in ep.lower() or (noun and noun in ep.lower())
                ]
                shown = relevant_endpoints if relevant_endpoints else endpoints
                context_lines.append(f"Relevant Endpoints: {'; '.join(shown[:10])}")

        # Summary of ALL previous files so later modules / main.py never miss earlier routers/models
        if implemented_files:
            prior_summary = []
            router_modules = []
            for prev in implemented_files:
                p_path = project_dir / prev
                if p_path.exists():
                    p_content = p_path.read_text(encoding="utf-8", errors="replace")
                    headers = [
                        line.strip()
                        for line in p_content.splitlines()
                        if line.startswith("class ")
                        or line.startswith("def ")
                        or "APIRouter(" in line
                    ][:8]
                    if "APIRouter(" in p_content:
                        router_modules.append(prev)
                    if headers:
                        prior_summary.append(f"{prev} defines: {', '.join(headers)}")
                    else:
                        prior_summary.append(f"{prev} (available to import)")
            if prior_summary:
                context_lines.append("Prerequisite Modules Implemented:")
                context_lines.extend([f"- {s}" for s in prior_summary])
            if is_entrypoint and router_modules:
                context_lines.append(
                    f"CRITICAL FOR {target_file}: You MUST include ALL of these router modules via app.include_router(...): {router_modules}"
                )

        return "\n".join(context_lines)

    def _verify_file(self, target_file: str, project_dir: Path) -> tuple[bool, str | None]:
        """
        Compile (py_compile), disallow forbidden imports (jose/python-jose),
        and run a quick import check on the newly implemented file.
        """
        full_path = project_dir / target_file
        if not full_path.exists():
            return False, f"File '{target_file}' was not created on disk."

        # 1. py_compile check
        try:
            py_compile.compile(str(full_path), doraise=True)
        except (py_compile.PyCompileError, SyntaxError) as exc:
            return False, f"py_compile SyntaxError: {exc}"

        # 1b. Reject disallowed python-jose imports immediately during per-file verification
        try:
            tree = ast.parse(full_path.read_text(encoding="utf-8", errors="replace"), filename=str(full_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.split(".")[0].lower() == "jose":
                            return False, "Disallowed import 'jose' (python-jose). Use PyJWT ('import jwt') instead."
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    if node.module.split(".")[0].lower() == "jose":
                        return False, "Disallowed import 'from jose ...' (python-jose). Use PyJWT ('import jwt') instead."
        except SyntaxError:
            pass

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

        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_tokens = 0
        total_iterations = 0
        total_corrections = 0
        total_tool_calls = 0
        tool_calls_by_tool: dict[str, int] = {}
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

        try:
            for target_file in ordered_files:
                if reuse_existing and (project_dir / target_file).exists():
                    is_ok, _ = self._verify_file(target_file, project_dir)
                    if is_ok:
                        implemented_files.append(target_file)
                        per_file_metrics[target_file] = {
                            "iterations": 0,
                            "prompt_tokens": 0,
                            "completion_tokens": 0,
                            "tokens": 0,
                            "tool_calls": 0,
                            "duration": 0.0,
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

                overwrite_hint = " Set overwrite=True because this file already exists." if (project_dir / target_file).exists() else ""
                file_task = (
                    f"Implement source module '{target_file}' according to the architecture.\n\n"
                    f"{file_ctx_str}\n\n"
                    f"Requirements:\n"
                    f"1. DIRECT ACTION: On your very first turn, call 'create_file' with filename='{target_file}' and provide the full Python code.{overwrite_hint} Do NOT list files or read files; all context and definitions are provided above.\n"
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

                f_start = time.perf_counter()
                f_prompt_tokens = 0
                f_completion_tokens = 0
                f_tokens = 0
                f_iters = 0
                f_tool_calls = 0

                try:
                    # Primary implementation turn
                    res: AgentResult = file_agent.run(file_task, max_iterations=6)
                except Exception as file_exc:
                    if file_agent.state is not None:
                        st_p = safe_metric_int(getattr(file_agent.state, "total_prompt_tokens", 0))
                        st_c = safe_metric_int(getattr(file_agent.state, "total_completion_tokens", 0))
                        st_t = safe_metric_int(getattr(file_agent.state, "total_tokens", 0))
                        if st_t == 0 and (st_p + st_c) > 0:
                            st_t = st_p + st_c
                        st_it = safe_metric_int(getattr(file_agent.state, "current_iteration", 0))
                        st_tc = safe_metric_int(getattr(file_agent.state, "tool_calls", 0))
                        st_by_tool = dict(getattr(file_agent.state, "tool_calls_by_tool", {}) or {})
                        total_prompt_tokens += st_p
                        total_completion_tokens += st_c
                        total_tokens += st_t
                        total_iterations += st_it
                        total_tool_calls += st_tc
                        merge_tool_counts(tool_calls_by_tool, st_by_tool)
                    raise file_exc

                p_tok = safe_metric_int(getattr(res, "total_prompt_tokens", 0))
                c_tok = safe_metric_int(getattr(res, "total_completion_tokens", 0))
                t_tok = safe_metric_int(getattr(res, "total_tokens", 0))
                if t_tok == 0 and (p_tok + c_tok) > 0:
                    t_tok = p_tok + c_tok
                f_prompt_tokens += p_tok
                f_completion_tokens += c_tok
                f_tokens += t_tok
                f_iters += safe_metric_int(getattr(res, "iterations", 0))
                tc1, tools1 = collect_tool_calls_from_history(
                    getattr(res, "action_history", None),
                    event_logger=context.event_logger,
                    stage=context.stage,
                    agent_name=self.spec.name,
                )
                f_tool_calls += tc1
                merge_tool_counts(tool_calls_by_tool, tools1)

                # Verification: py_compile & import check
                is_ok, verify_err = self._verify_file(target_file, project_dir)

                # If failed, attempt repair turn
                if not is_ok:
                    total_corrections += 1
                    if context.event_logger:
                        context.event_logger.log(
                            stage=context.stage,
                            agent=self.spec.name,
                            event_type="compile_failure",
                            details={"file": target_file, "error": verify_err}
                        )

                    current_code = ""
                    target_path = project_dir / target_file
                    if target_path.exists():
                        current_code = target_path.read_text(encoding="utf-8", errors="replace")[:6000]
                    code_section = (
                        f"\nCurrent contents of '{target_file}':\n```python\n{current_code}\n```\n"
                        if current_code
                        else ""
                    )
                    fix_prompt = (
                        f"Verification failed for '{target_file}':\n"
                        f"{verify_err}\n"
                        f"{code_section}\n"
                        f"DIRECT ACTION: Immediately overwrite '{target_file}' using 'create_file' (with overwrite=True) "
                        f"or 'edit_file' with the complete, corrected Python code so that it compiles and imports cleanly. "
                        f"Do NOT call list_files or read_file — the current code is already shown above."
                    )
                    fix_res = file_agent.run(fix_prompt, max_iterations=6)
                    fp_tok = safe_metric_int(getattr(fix_res, "total_prompt_tokens", 0))
                    fc_tok = safe_metric_int(getattr(fix_res, "total_completion_tokens", 0))
                    ft_tok = safe_metric_int(getattr(fix_res, "total_tokens", 0))
                    if ft_tok == 0 and (fp_tok + fc_tok) > 0:
                        ft_tok = fp_tok + fc_tok
                    f_prompt_tokens += fp_tok
                    f_completion_tokens += fc_tok
                    f_tokens += ft_tok
                    f_iters += safe_metric_int(getattr(fix_res, "iterations", 0))
                    tc2, tools2 = collect_tool_calls_from_history(
                        getattr(fix_res, "action_history", None),
                        event_logger=context.event_logger,
                        stage=context.stage,
                        agent_name=self.spec.name,
                    )
                    f_tool_calls += tc2
                    merge_tool_counts(tool_calls_by_tool, tools2)
                    is_ok, verify_err = self._verify_file(target_file, project_dir)

                f_duration = compute_honest_duration(f_start, f_tokens)
                total_prompt_tokens += f_prompt_tokens
                total_completion_tokens += f_completion_tokens
                total_tokens += f_tokens
                total_iterations += f_iters
                total_tool_calls += f_tool_calls
                implemented_files.append(target_file)
                per_file_metrics[target_file] = {
                    "iterations": f_iters,
                    "prompt_tokens": f_prompt_tokens,
                    "completion_tokens": f_completion_tokens,
                    "tokens": f_tokens,
                    "tool_calls": f_tool_calls,
                    "duration": f_duration,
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
                            "prompt_tokens": f_prompt_tokens,
                            "completion_tokens": f_completion_tokens,
                            "tokens": f_tokens,
                            "tool_calls": f_tool_calls,
                            "duration": f_duration,
                            "error": verify_err
                        }
                    )
        except Exception as exc:
            partial_duration = compute_honest_duration(start_time, total_tokens)
            exc._partial_metrics = {  # type: ignore[attr-defined]
                "prompt_tokens": total_prompt_tokens,
                "completion_tokens": total_completion_tokens,
                "tokens": total_tokens,
                "iterations": total_iterations,
                "correction_attempts": total_corrections,
                "tool_calls": total_tool_calls,
                "tool_calls_by_tool": dict(tool_calls_by_tool),
                "duration": partial_duration,
                "agent_invoked": True,
            }
            if context.event_logger:
                context.event_logger.log(
                    stage=context.stage,
                    agent=self.spec.name,
                    event_type="developer_finish",
                    details={
                        "success": False,
                        "prompt_tokens": total_prompt_tokens,
                        "completion_tokens": total_completion_tokens,
                        "tokens": total_tokens,
                        "iterations": total_iterations,
                        "correction_attempts": total_corrections,
                        "tool_calls": total_tool_calls,
                        "tool_calls_by_tool": dict(tool_calls_by_tool),
                        "duration": partial_duration,
                        "error": str(exc),
                    }
                )
            raise

        # Deterministically generate project/requirements.txt from actual imports used
        req_path, req_packages, disallowed_imports = write_requirements_txt(project_dir)
        if context.event_logger:
            context.event_logger.log(
                stage=context.stage,
                agent=self.spec.name,
                event_type="requirements_generated",
                details={
                    "requirements_file": str(req_path),
                    "packages": req_packages,
                    "disallowed_imports": disallowed_imports,
                },
            )

        # Auto-fix safe formatting/unused-import lint noise (e.g. W291 trailing space, F401)
        src_target = project_dir / "src" if (project_dir / "src").exists() else project_dir
        try:
            fix_cmd = [sys.executable, "-m", "ruff", "check", "--fix", str(src_target)]
            if target_ruff.exists():
                fix_cmd.extend(["--config", str(target_ruff)])
            subprocess.run(fix_cmd, capture_output=True, text=True, timeout=30)
        except Exception:
            pass

        # Gate G3 Evaluation
        g3: GateResult = evaluate_gate_g3(
            project_dir,
            config_file=target_ruff,
            manifest_path=manifest_path,
        )
        duration = compute_honest_duration(start_time, total_tokens)

        overall_success = g3.passed and all(m.get("verified", False) for m in per_file_metrics.values())

        if context.event_logger:
            context.event_logger.log(
                stage=context.stage,
                agent=self.spec.name,
                event_type="gate_g3_evaluation",
                details=g3.to_dict()
            )
            context.event_logger.log(
                stage=context.stage,
                agent=self.spec.name,
                event_type="developer_finish",
                details={
                    "success": overall_success,
                    "prompt_tokens": total_prompt_tokens,
                    "completion_tokens": total_completion_tokens,
                    "tokens": total_tokens,
                    "iterations": total_iterations,
                    "correction_attempts": total_corrections,
                    "tool_calls": total_tool_calls,
                    "tool_calls_by_tool": dict(tool_calls_by_tool),
                    "duration": duration,
                    "error": g3.message if not g3.passed else None,
                }
            )

        return AgentOutcome(
            success=overall_success,
            artifacts={
                "files": implemented_files,
                "requirements_file": str(req_path),
                "requirements": req_packages,
                "disallowed_imports": disallowed_imports,
                "gate_g3": g3.to_dict()
            },
            tokens=total_tokens,
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            iterations=total_iterations,
            correction_attempts=total_corrections,
            tool_calls=total_tool_calls,
            tool_calls_by_tool=dict(tool_calls_by_tool),
            duration=duration,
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
