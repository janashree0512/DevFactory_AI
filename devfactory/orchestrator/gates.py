"""
devfactory/orchestrator/gates.py
================================
Quality gates evaluated between SDLC stages:
- Gate G1: Requirements specification validity
- Gate G2: Architectural design manifest validity
- Gate G3: Developer code compilation, ruff linting, isolated venv install,
  app import, manifest route contract check, and router inclusion check
"""

import ast
import json
import py_compile
import re
import subprocess
import sys
import venv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Union

from devfactory.artifacts.models import ReviewReport, TestReport
from devfactory.artifacts.validators import (
    check_artifact_idea_alignment,
    validate_design_manifest,
    validate_requirements_doc,
)
from devfactory.orchestrator.traceability import _is_test_path, _test_mentions_req_id


IGNORED_PROJECT_DIRS = {".venv", "venv", "__pycache__", ".ruff_cache", ".pytest_cache", ".git"}
FORBIDDEN_PACKAGES = {"python-jose", "python_jose"}
FORBIDDEN_IMPORT_MODULES = {"jose"}
HTTP_METHODS = {"GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"}

IMPORT_TO_PACKAGE: dict[str, str] = {
    "fastapi": "fastapi",
    "httpx": "httpx",
    "uvicorn": "uvicorn",
    "jwt": "PyJWT",
    "pydantic": "pydantic",
    "pydantic_settings": "pydantic-settings",
    "email_validator": "email-validator",
    "sqlalchemy": "SQLAlchemy",
    "flask": "Flask",
    "flask_sqlalchemy": "Flask-SQLAlchemy",
    "pytest": "pytest",
    "dotenv": "python-dotenv",
    "yaml": "PyYAML",
    "multipart": "python-multipart",
    "passlib": "passlib",
    "bcrypt": "bcrypt",
    "requests": "requests",
    "starlette": "starlette",
    "anyio": "anyio",
    "httptools": "httptools",
}

SAFE_REQ_LINE_RE = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]*"
    r"(?:\[[A-Za-z0-9_,.-]+\])?"
    r"(?:\s*(?:==|>=|<=|>|<|!=|~=)\s*[A-Za-z0-9.*+_,-]+"
    r"(?:\s*,\s*(?:==|>=|<=|>|<|!=|~=)\s*[A-Za-z0-9.*+_,-]+)*)?$"
)


def _iter_py_files(root_dir: Path) -> list[Path]:
    """Return sorted .py files beneath root_dir skipping venv/cache folders."""
    if not root_dir.exists():
        return []
    result: list[Path] = []
    for path in sorted(root_dir.rglob("*.py")):
        rel_parts = path.relative_to(root_dir).parts
        if any(part in IGNORED_PROJECT_DIRS for part in rel_parts):
            continue
        result.append(path)
    return result


def _collect_local_module_names(project_dir: Path) -> set[str]:
    """Collect local module and package names inside project_dir."""
    local: set[str] = {"src", "tests"}
    for subdir in (project_dir, project_dir / "src", project_dir / "tests"):
        if not subdir.exists():
            continue
        for child in subdir.iterdir():
            if child.name in IGNORED_PROJECT_DIRS or child.name.startswith("."):
                continue
            if child.is_file() and child.suffix == ".py":
                local.add(child.stem)
            elif child.is_dir():
                local.add(child.name)
    return local


def derive_project_requirements(project_dir: Path) -> tuple[list[str], list[str]]:
    """
    Scan src/ (and tests/ if present) via AST to determine third-party PyPI packages.

    Returns (packages, disallowed_imports). Never emits python-jose.
    """
    scan_roots: list[Path] = []
    if (project_dir / "src").exists():
        scan_roots.append(project_dir / "src")
    else:
        scan_roots.append(project_dir)
    if (project_dir / "tests").exists():
        scan_roots.append(project_dir / "tests")

    py_files: list[Path] = []
    for root in scan_roots:
        py_files.extend(_iter_py_files(root))

    stdlib = set(getattr(sys, "stdlib_module_names", set())) | {"__future__"}
    local_mods = _collect_local_module_names(project_dir)

    seen_imports: set[str] = set()
    extra_packages: set[str] = set()
    disallowed: list[str] = []

    for fpath in py_files:
        try:
            tree = ast.parse(
                fpath.read_text(encoding="utf-8", errors="replace"), filename=str(fpath)
            )
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    seen_imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    top_mod = node.module.split(".")[0]
                    seen_imports.add(top_mod)
                    if top_mod == "pydantic":
                        for alias in node.names:
                            if alias.name == "EmailStr":
                                extra_packages.add("email-validator")

    pkg_by_lower: dict[str, str] = {}
    has_fastapi = False

    def _add_pkg(pkg_name: str) -> None:
        key = pkg_name.lower().replace("_", "-")
        if key in FORBIDDEN_PACKAGES:
            return
        pkg_by_lower.setdefault(key, pkg_name)

    for extra in sorted(extra_packages):
        _add_pkg(extra)

    for mod in sorted(seen_imports):
        if not mod or mod in stdlib or mod in local_mods:
            continue
        if mod.lower() in FORBIDDEN_IMPORT_MODULES:
            if mod not in disallowed:
                disallowed.append(mod)
            continue
        pkg = IMPORT_TO_PACKAGE.get(mod)
        if pkg is None and IMPORT_TO_PACKAGE.get(mod.lower()) is not None:
            pkg = IMPORT_TO_PACKAGE[mod.lower()]
        if pkg is None:
            if not re.match(r"^[A-Za-z0-9_.-]+$", mod):
                continue
            pkg = mod
        if mod.lower() == "fastapi":
            has_fastapi = True
        _add_pkg(pkg)

    if has_fastapi:
        _add_pkg("fastapi")
        _add_pkg("httpx")
        _add_pkg("uvicorn")
        _add_pkg("pytest")
        _add_pkg("pytest-cov")
    elif pkg_by_lower:
        # Whenever the project has third-party dependencies, ensure pytest is available.
        _add_pkg("pytest")
        _add_pkg("pytest-cov")

    packages = sorted(pkg_by_lower.values(), key=lambda s: s.lower())
    return packages, sorted(disallowed)


def write_requirements_txt(project_dir: Path) -> tuple[Path, list[str], list[str]]:
    """
    Deterministically write project/requirements.txt from imports used in the project.
    Never writes python-jose.
    """
    packages, disallowed = derive_project_requirements(project_dir)
    req_path = project_dir / "requirements.txt"
    if packages:
        content = "\n".join(packages) + "\n"
    else:
        content = "# Generated by DevFactory AI (standard library only)\n"
    req_path.write_text(content, encoding="utf-8")
    return req_path, packages, disallowed


def validate_requirements_lines(raw_text: str) -> tuple[list[str], list[str]]:
    """
    Validate requirements.txt so only plain package specs (no flags, URLs, editables,
    or forbidden packages like python-jose) can be passed to pip.
    """
    valid_specs: list[str] = []
    errors: list[str] = []

    for lineno, raw_line in enumerate(raw_text.splitlines(), 1):
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("-"):
            errors.append(f"Line {lineno}: pip option '{line}' is not allowed in requirements.txt")
            continue
        if any(bad in line for bad in ("://", "git+", "file:", "/", "\\", "..", ";")):
            errors.append(f"Line {lineno}: unsafe requirement specifier '{line}' is not allowed")
            continue
        if not SAFE_REQ_LINE_RE.match(line):
            errors.append(f"Line {lineno}: invalid requirement format '{line}'")
            continue
        base_name = re.split(r"[<>=!~\[\s]", line, maxsplit=1)[0].strip().lower().replace("_", "-")
        if base_name in FORBIDDEN_PACKAGES or base_name in FORBIDDEN_IMPORT_MODULES:
            errors.append(
                f"Line {lineno}: disallowed package '{base_name}' (use PyJWT instead of python-jose)"
            )
            continue
        valid_specs.append(line)

    return valid_specs, errors


def get_venv_python(venv_dir: Path) -> Path:
    """Return the Python interpreter path inside a virtual environment."""
    win_py = venv_dir / "Scripts" / "python.exe"
    if win_py.exists():
        return win_py
    posix_py = venv_dir / "bin" / "python"
    if posix_py.exists():
        return posix_py
    return win_py if sys.platform == "win32" else posix_py


def _install_requirements_in_venv(
    venv_python: Path,
    req_file: Path,
    project_dir: Path,
) -> tuple[bool, str | None]:
    """Run pip install -r req_file inside the per-run venv (requirements only)."""
    cmd = [
        str(venv_python),
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        "--no-input",
        "-r",
        str(req_file.resolve()),
    ]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(project_dir),
            capture_output=True,
            text=True,
            timeout=180,
        )
    except subprocess.TimeoutExpired:
        return False, "pip install timed out after 180s."
    except Exception as exc:
        return False, f"Failed to execute pip install in venv: {exc}"

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        tail = err[-1000:] if len(err) > 1000 else err
        return False, f"pip install failed (exit {proc.returncode}): {tail}"
    return True, None


def _ensure_and_install_venv(
    project_dir: Path,
    req_file: Path,
) -> tuple[bool, str | None, Path, list[str]]:
    """
    Validate requirements.txt, create runs/<run_id>/project/.venv if needed,
    and install only the listed requirements into .venv.
    """
    venv_dir = project_dir / ".venv"
    venv_python = get_venv_python(venv_dir)

    if not req_file.exists():
        return False, f"requirements.txt not found at {req_file}.", venv_python, []

    raw_text = req_file.read_text(encoding="utf-8", errors="replace")
    valid_specs, val_errors = validate_requirements_lines(raw_text)
    if val_errors:
        return False, "; ".join(val_errors), venv_python, valid_specs

    if not venv_python.exists():
        try:
            venv.EnvBuilder(with_pip=True, system_site_packages=False).create(str(venv_dir))
        except Exception as exc:
            return (
                False,
                f"Failed to create per-run virtual environment at {venv_dir}: {exc}",
                venv_python,
                valid_specs,
            )
        venv_python = get_venv_python(venv_dir)

    if not venv_python.exists():
        return (
            False,
            f"Virtual environment Python interpreter not found at {venv_python}.",
            venv_python,
            valid_specs,
        )

    if not valid_specs:
        return True, None, venv_python, valid_specs

    ok, install_err = _install_requirements_in_venv(venv_python, req_file, project_dir)
    if not ok:
        return False, install_err, venv_python, valid_specs
    return True, None, venv_python, valid_specs


def _load_manifest_for_project(
    project_dir: Path, manifest_path: Path | None = None
) -> dict[str, Any] | None:
    """Resolve manifest.json from explicit path, sibling artifacts/, or project_dir."""
    candidates: list[Path] = []
    if manifest_path is not None:
        candidates.append(manifest_path)
    candidates.extend(
        [
            project_dir.parent / "artifacts" / "manifest.json",
            project_dir / "manifest.json",
        ]
    )
    for cand in candidates:
        if cand.exists() and cand.is_file():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                return None
    return None


def _normalize_route(method: str, path: str) -> tuple[str, str]:
    """Normalize HTTP method and path (parameter names and trailing slashes) for comparison."""
    m = method.strip().upper()
    p = path.strip()
    p = re.sub(r"<(?:[^:>]+:)?([^>]+)>", "{param}", p)
    p = re.sub(r"\{[^}]+\}", "{param}", p)
    if not p.startswith("/"):
        p = "/" + p
    p = re.sub(r"/+", "/", p)
    if len(p) > 1:
        p = p.rstrip("/")
    return m, p


def _parse_manifest_endpoints(manifest: dict[str, Any] | None) -> list[tuple[str, str, str]]:
    """Parse manifest['endpoints'] into [(norm_method, norm_path, display_label), ...]."""
    if not manifest:
        return []
    raw_endpoints = manifest.get("endpoints") or []
    parsed: list[tuple[str, str, str]] = []
    for entry in raw_endpoints:
        if isinstance(entry, dict):
            method = str(entry.get("method", "")).strip().upper()
            path = str(entry.get("path", "")).strip()
            if method in HTTP_METHODS and path:
                nm, np_ = _normalize_route(method, path)
                parsed.append((nm, np_, f"{method} {path}"))
            continue
        text = str(entry).strip()
        if not text:
            continue
        parts = text.split()
        if len(parts) >= 2 and parts[0].upper() in HTTP_METHODS:
            method = parts[0].upper()
            path = parts[1].rstrip(":,")
            nm, np_ = _normalize_route(method, path)
            parsed.append((nm, np_, f"{method} {path}"))
    return parsed


def _get_call_name(node: ast.AST) -> str | None:
    """Return function name for simple Name or Attribute AST call target."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _dotted_name(node: ast.AST) -> list[str]:
    """Extract dotted attribute chain from Name/Attribute nodes."""
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, ast.Attribute):
        prefix = _dotted_name(node.value)
        if prefix:
            return prefix + [node.attr]
    return []


def _extract_string_arg(call: ast.Call, kw_name: str, pos_index: int | None = None) -> str | None:
    """Extract constant string from call keyword or positional argument."""
    for kw in call.keywords:
        if (
            kw.arg == kw_name
            and isinstance(kw.value, ast.Constant)
            and isinstance(kw.value.value, str)
        ):
            return kw.value.value
    if pos_index is not None and len(call.args) > pos_index:
        arg = call.args[pos_index]
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            return arg.value
    return None


def _file_has_web_indicators(py_files: list[Path]) -> bool:
    """Return True if any source file imports FastAPI/Starlette/Flask or declares app/router objects."""
    for fpath in py_files:
        try:
            tree = ast.parse(
                fpath.read_text(encoding="utf-8", errors="replace"), filename=str(fpath)
            )
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                if any(
                    a.name.split(".")[0] in {"fastapi", "starlette", "flask"} for a in node.names
                ):
                    return True
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                if node.module.split(".")[0] in {"fastapi", "starlette", "flask"}:
                    return True
            elif isinstance(node, ast.Call):
                cname = _get_call_name(node.func)
                if cname in {"FastAPI", "APIRouter", "Flask", "Blueprint"}:
                    return True
    return False


def _find_app_entrypoint(project_dir: Path, src_dir: Path) -> tuple[str | None, Path | None]:
    """Locate the app module (preferring src/main.py) and return (dotted_module, file_path)."""
    candidates = [
        ("src.main", src_dir / "main.py"),
        ("src.app", src_dir / "app.py"),
        ("main", project_dir / "main.py"),
    ]
    for mod_name, path in candidates:
        if path.exists() and path.is_file():
            return mod_name, path

    for path in _iter_py_files(src_dir):
        if path.name == "__init__.py":
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"), filename=str(path))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and _get_call_name(node.func) in {"FastAPI", "Flask"}:
                rel = path.relative_to(project_dir).with_suffix("")
                return ".".join(rel.parts), path

    return None, None


def _inspect_app_in_venv(
    venv_python: Path,
    project_dir: Path,
    app_module: str,
) -> tuple[bool, bool, list[tuple[str, str]], str | None]:
    """
    Import app_module inside the isolated per-run venv and inspect its route table
    (supporting FastAPI/Starlette `.routes` and Flask `.url_map.iter_rules()`).

    Returns (imported, has_app, routes_list, error_message).
    """
    marker = "__DEVFACTORY_G3_JSON__"
    inspect_script = (
        "import importlib, json, sys\n"
        f"sys.path.insert(0, {repr(str(project_dir.resolve()))})\n"
        f"mod = importlib.import_module({repr(app_module)})\n"
        "app = getattr(mod, 'app', None)\n"
        "if app is None:\n"
        "    for val in list(vars(mod).values()):\n"
        "        if (hasattr(val, 'routes') and callable(getattr(val, 'include_router', None))) or (\n"
        "            hasattr(val, 'url_map') and callable(getattr(getattr(val, 'url_map', None), 'iter_rules', None))\n"
        "        ):\n"
        "            app = val\n"
        "            break\n"
        "if app is None and callable(getattr(mod, 'create_app', None)):\n"
        "    try:\n"
        "        app = mod.create_app()\n"
        "    except TypeError:\n"
        "        app = None\n"
        "routes = []\n"
        "if app is not None and hasattr(app, 'routes'):\n"
        "    for r in app.routes:\n"
        "        path = getattr(r, 'path', None)\n"
        "        methods = getattr(r, 'methods', None)\n"
        "        if path and methods:\n"
        "            for m in sorted(methods):\n"
        "                routes.append([str(m).upper(), str(path)])\n"
        "elif app is not None and hasattr(app, 'url_map') and callable(getattr(app.url_map, 'iter_rules', None)):\n"
        "    for rule in app.url_map.iter_rules():\n"
        "        if getattr(rule, 'endpoint', None) == 'static':\n"
        "            continue\n"
        "        path = getattr(rule, 'rule', None)\n"
        "        raw_methods = set(getattr(rule, 'methods', None) or ())\n"
        "        methods = sorted(m.upper() for m in raw_methods if m.upper() not in {'HEAD', 'OPTIONS'}) or sorted(m.upper() for m in raw_methods)\n"
        "        if path and methods:\n"
        "            for m in methods:\n"
        "                routes.append([m, str(path)])\n"
        f"print({repr(marker)} + json.dumps({{'has_app': app is not None, 'routes': routes}}))\n"
    )

    try:
        proc = subprocess.run(
            [str(venv_python), "-c", inspect_script],
            cwd=str(project_dir),
            capture_output=True,
            text=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return False, False, [], f"Importing app module '{app_module}' in .venv timed out."
    except Exception as exc:
        return False, False, [], f"Failed to run venv import check for '{app_module}': {exc}"

    if proc.returncode != 0:
        err_text = (proc.stderr or proc.stdout or "").strip()
        tail = err_text[-1200:] if len(err_text) > 1200 else err_text
        return (
            False,
            False,
            [],
            tail or f"Importing '{app_module}' exited with code {proc.returncode}.",
        )

    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(marker):
            payload = json.loads(line[len(marker) :])
            routes = [(str(m).upper(), str(p)) for m, p in payload.get("routes", [])]
            return True, bool(payload.get("has_app")), routes, None

    return (
        False,
        False,
        [],
        f"Venv import check for '{app_module}' did not return route table metadata.",
    )


def _resolve_module_to_file(
    module_name: str,
    level: int,
    current_file: Path,
    src_dir: Path,
    project_dir: Path,
) -> Path | None:
    """Resolve an import target inside project_dir/src to a concrete .py Path."""
    if level > 0:
        base = current_file.parent
        for _ in range(level - 1):
            base = base.parent
        parts = module_name.split(".") if module_name else []
        cand = base.joinpath(*parts)
        py_cand = cand.with_suffix(".py")
        if py_cand.exists():
            return py_cand.resolve()
        init_cand = cand / "__init__.py"
        if init_cand.exists():
            return init_cand.resolve()
        return None

    parts = module_name.split(".") if module_name else []
    if not parts:
        return None
    for root in (project_dir, src_dir):
        cand = root.joinpath(*parts)
        py_cand = cand.with_suffix(".py")
        if py_cand.exists():
            return py_cand.resolve()
        init_cand = cand / "__init__.py"
        if init_cand.exists():
            return init_cand.resolve()
    return None


def _analyze_module_routers(
    py_path: Path,
    src_dir: Path,
    project_dir: Path,
) -> dict[str, Any]:
    """Parse one Python file for router definitions, imports, include_router calls, and static routes."""
    try:
        tree = ast.parse(
            py_path.read_text(encoding="utf-8", errors="replace"), filename=str(py_path)
        )
    except SyntaxError:
        return {
            "defines_router": False,
            "defines_app": False,
            "imports": {},
            "include_targets": [],
            "static_routes": [],
        }

    imports: dict[str, Path] = {}
    router_prefixes: dict[str, str] = {}
    defines_router = False
    defines_app = False
    include_targets: list[tuple[Path, str]] = []
    static_routes: list[tuple[str, str]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                resolved = _resolve_module_to_file(alias.name, 0, py_path, src_dir, project_dir)
                if resolved is not None:
                    local_name = alias.asname or alias.name.split(".")[0]
                    imports[local_name] = resolved
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for alias in node.names:
                if alias.name == "*":
                    continue
                resolved = _resolve_module_to_file(mod, node.level, py_path, src_dir, project_dir)
                if resolved is None and node.level >= 1:
                    sub_mod = f"{mod}.{alias.name}" if mod else alias.name
                    resolved = _resolve_module_to_file(
                        sub_mod, node.level, py_path, src_dir, project_dir
                    )
                elif resolved is None and mod in {"src", "src."}:
                    resolved = _resolve_module_to_file(
                        f"{mod}.{alias.name}" if mod else alias.name,
                        0,
                        py_path,
                        src_dir,
                        project_dir,
                    )
                if resolved is not None:
                    local_name = alias.asname or alias.name
                    imports[local_name] = resolved
        elif isinstance(node, ast.Assign):
            if isinstance(node.value, ast.Call):
                cname = _get_call_name(node.value.func)
                if cname in {"APIRouter", "Blueprint"}:
                    defines_router = True
                    prefix = (
                        _extract_string_arg(node.value, "prefix")
                        or _extract_string_arg(node.value, "url_prefix")
                        or ""
                    )
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name):
                            router_prefixes[tgt.id] = prefix
                elif cname in {"FastAPI", "Flask"}:
                    defines_app = True
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name):
                            router_prefixes[tgt.id] = ""

    # Second pass for include_router/register_blueprint calls and @router/@app decorators
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"include_router", "register_blueprint"}
        ):
            target_expr: ast.AST | None = node.args[0] if node.args else None
            if target_expr is None:
                for kw in node.keywords:
                    if kw.arg in {"router", "blueprint"}:
                        target_expr = kw.value
                        break
            if target_expr is not None:
                parts = _dotted_name(target_expr)
                resolved_target: Path | None = None
                if parts:
                    if parts[0] in imports:
                        resolved_target = imports[parts[0]]
                    elif len(parts) >= 2:
                        resolved_target = _resolve_module_to_file(
                            ".".join(parts[:-1]), 0, py_path, src_dir, project_dir
                        )
                if resolved_target is not None:
                    inc_prefix = (
                        _extract_string_arg(node, "prefix")
                        or _extract_string_arg(node, "url_prefix")
                        or ""
                    )
                    include_targets.append((resolved_target.resolve(), inc_prefix))

        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute):
                    attr = dec.func.attr.lower()
                    obj_name = dec.func.value.id if isinstance(dec.func.value, ast.Name) else ""
                    base_prefix = router_prefixes.get(obj_name, "")
                    if attr in {"get", "post", "put", "delete", "patch", "options", "head"}:
                        if not defines_app and obj_name and obj_name != "app":
                            defines_router = True
                        sub_path = _extract_string_arg(
                            dec, "path", pos_index=0
                        ) or _extract_string_arg(dec, "rule", pos_index=0)
                        if sub_path is not None:
                            static_routes.append((attr.upper(), base_prefix + sub_path))
                    elif attr in {"api_route", "route"}:
                        if not defines_app and obj_name and obj_name != "app":
                            defines_router = True
                        sub_path = _extract_string_arg(
                            dec, "path", pos_index=0
                        ) or _extract_string_arg(dec, "rule", pos_index=0)
                        methods = ["GET"]
                        for kw in dec.keywords:
                            if kw.arg == "methods" and isinstance(
                                kw.value, (ast.List, ast.Tuple, ast.Set)
                            ):
                                extracted = [
                                    elt.value.upper()
                                    for elt in kw.value.elts
                                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                                ]
                                if extracted:
                                    methods = extracted
                        if sub_path is not None:
                            for m in methods:
                                static_routes.append((m, base_prefix + sub_path))

    return {
        "defines_router": defines_router and not defines_app,
        "defines_app": defines_app,
        "imports": imports,
        "include_targets": include_targets,
        "static_routes": static_routes,
    }


def _inspect_src_routers(
    project_dir: Path,
    src_dir: Path,
    entrypoint_path: Path | None,
) -> tuple[list[str], set[Path], list[tuple[str, str]]]:
    """
    Find all router modules in src/, verify which are transitively included by main.py,
    and collect static AST routes declared in main.py and included routers.

    Returns (unincluded_router_relpaths, included_paths, static_routes_from_main).
    """
    all_src_files = _iter_py_files(src_dir)
    if entrypoint_path and entrypoint_path.exists() and entrypoint_path not in all_src_files:
        all_src_files.append(entrypoint_path)

    analyses: dict[Path, dict[str, Any]] = {}
    for fpath in all_src_files:
        analyses[fpath.resolve()] = _analyze_module_routers(fpath.resolve(), src_dir, project_dir)

    main_cand = src_dir / "main.py"
    effective_main = (
        main_cand.resolve()
        if main_cand.exists()
        else (entrypoint_path.resolve() if entrypoint_path else None)
    )

    router_files: list[Path] = []
    for fpath_resolved, info in sorted(analyses.items()):
        if fpath_resolved.name == "__init__.py":
            continue
        if effective_main is not None and fpath_resolved == effective_main:
            continue
        if info["defines_router"]:
            router_files.append(fpath_resolved)

    included_paths: set[Path] = set()
    include_prefixes: dict[Path, list[str]] = {}
    if effective_main is not None and effective_main in analyses:
        queue: list[tuple[Path, str]] = [(effective_main, "")]
        visited_edges: set[tuple[Path, str]] = set()
        while queue:
            cur_path, cur_prefix = queue.pop(0)
            info = analyses.get(cur_path)
            if not info:
                continue
            for tgt_path, inc_prefix in info["include_targets"]:
                combined = cur_prefix + inc_prefix
                included_paths.add(tgt_path)
                include_prefixes.setdefault(tgt_path, []).append(combined)
                edge = (tgt_path, combined)
                if edge not in visited_edges:
                    visited_edges.add(edge)
                    queue.append(edge)

    unincluded_rel: list[str] = []
    for rf in router_files:
        if rf not in included_paths:
            try:
                rel = rf.relative_to(project_dir.resolve()).as_posix()
            except ValueError:
                rel = rf.name
            unincluded_rel.append(rel)

    static_routes: list[tuple[str, str]] = []
    if effective_main is not None and effective_main in analyses:
        static_routes.extend(analyses[effective_main]["static_routes"])
        for inc_path in sorted(included_paths):
            inc_info = analyses.get(inc_path)
            if not inc_info:
                continue
            prefixes = include_prefixes.get(inc_path) or [""]
            for pfx in prefixes:
                for m, subp in inc_info["static_routes"]:
                    static_routes.append((m, pfx + subp))

    return unincluded_rel, included_paths, static_routes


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
            "details": self.details,
        }


def evaluate_gate_g1(
    artifacts_dir: Path,
    project_idea: str | None = None,
    require_markdown: bool = False,
) -> GateResult:
    """
    Gate G1 (Requirements Gate):
    Validates that requirements.json exists, is non-empty, conforms to schema,
    optionally verifies requirements.md exists and aligns with project_idea.
    """
    req_file = artifacts_dir / "requirements.json"
    if not req_file.exists():
        return GateResult(
            name="G1",
            passed=False,
            message="Gate G1 failed: requirements.json not found in artifacts directory.",
            details={"file": str(req_file)},
        )
    if require_markdown:
        req_md = artifacts_dir / "requirements.md"
        if not req_md.is_file() or not req_md.read_text(encoding="utf-8", errors="replace").strip():
            return GateResult(
                name="G1",
                passed=False,
                message="Gate G1 failed: requirements.md is missing or empty.",
                details={"file": str(req_md)},
            )
    try:
        raw_text = req_file.read_text(encoding="utf-8")
        if not raw_text.strip():
            return GateResult(
                name="G1",
                passed=False,
                message="Gate G1 failed: requirements.json is empty.",
                details={"file": str(req_file)},
            )
        data = json.loads(raw_text)
        is_valid, err = validate_requirements_doc(data)
        if not is_valid:
            return GateResult(
                name="G1", passed=False, message=f"Gate G1 failed: {err}", details={"error": err}
            )
        if project_idea:
            aligned, align_err = check_artifact_idea_alignment(project_idea, data)
            if not aligned:
                return GateResult(
                    name="G1",
                    passed=False,
                    message=f"Gate G1 failed: {align_err}",
                    details={"error": align_err},
                )
        return GateResult(
            name="G1",
            passed=True,
            message="Gate G1 passed: Requirements specification is valid.",
            details={"requirements_count": len(data.get("requirements", []))},
        )
    except Exception as exc:
        return GateResult(
            name="G1",
            passed=False,
            message=f"Gate G1 failed with error: {exc}",
            details={"exception": str(exc)},
        )


def evaluate_gate_g2(
    artifacts_dir: Path,
    expected_requirements: list[str] | None = None,
    require_markdown: bool = False,
) -> GateResult:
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
            details={"file": str(manifest_file)},
        )
    if require_markdown:
        des_md = artifacts_dir / "design.md"
        if not des_md.is_file() or not des_md.read_text(encoding="utf-8", errors="replace").strip():
            return GateResult(
                name="G2",
                passed=False,
                message="Gate G2 failed: design.md is missing or empty.",
                details={"file": str(des_md)},
            )
    try:
        data = json.loads(manifest_file.read_text(encoding="utf-8"))
        is_valid, err = validate_design_manifest(data, expected_requirements=expected_requirements)
        if not is_valid:
            return GateResult(
                name="G2", passed=False, message=f"Gate G2 failed: {err}", details={"error": err}
            )
        return GateResult(
            name="G2",
            passed=True,
            message="Gate G2 passed: Design manifest is valid.",
            details={
                "modules_count": len(data.get("modules", [])),
                "files_count": len(data.get("files", [])),
            },
        )
    except Exception as exc:
        return GateResult(
            name="G2",
            passed=False,
            message=f"Gate G2 failed with error: {exc}",
            details={"exception": str(exc)},
        )


def evaluate_gate_g3(
    project_dir: Path,
    config_file: Path | None = None,
    manifest_path: Path | None = None,
) -> GateResult:
    """
    Gate G3 (Developer / Code Quality & Runtime Contract Gate):
    1. All Python files in src/ (or project_dir, skipping .venv) compile cleanly.
    2. Ruff linter passes using ruff.toml config.
    3. When requirements, manifest endpoints, or app/router code exist:
       (a) Validate requirements.txt (no python-jose / unsafe pip options) and install
           requirements only into runs/<run_id>/project/.venv.
       (b) Import the app module inside .venv and fail if the import fails.
       (c) CONTRACT CHECK: every endpoint listed in manifest.json exists in app.routes.
       (d) Every router module in src/ must be included by main.py.
    """
    src_dir = project_dir / "src" if (project_dir / "src").exists() else project_dir
    py_files = _iter_py_files(src_dir)

    if not py_files:
        return GateResult(
            name="G3",
            passed=False,
            message=f"Gate G3 failed: No Python files found in {src_dir}.",
            details={"searched_dir": str(src_dir)},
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
            details={"compile_failures": compile_failures},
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
        proc = subprocess.run(cmd, cwd=str(project_dir), capture_output=True, text=True, timeout=30)
        ruff_passed = proc.returncode == 0
        ruff_output = proc.stdout.strip() if proc.stdout else proc.stderr.strip()
    except Exception as exc:
        ruff_passed = False
        ruff_output = f"Failed to execute ruff: {exc}"

    if not ruff_passed:
        return GateResult(
            name="G3",
            passed=False,
            message=f"Gate G3 failed: ruff check reported linting violations:\n{ruff_output}",
            details={"ruff_output": ruff_output, "files_compiled": len(py_files)},
        )

    # 3. Step 14 Runtime, Venv, Contract, and Router Verification
    manifest = _load_manifest_for_project(project_dir, manifest_path=manifest_path) or {}
    expected_endpoints = _parse_manifest_endpoints(manifest)
    req_file = project_dir / "requirements.txt"
    req_has_packages = False
    req_has_errors = False
    if req_file.exists():
        specs, req_val_errs = validate_requirements_lines(
            req_file.read_text(encoding="utf-8", errors="replace")
        )
        req_has_packages = bool(specs)
        req_has_errors = bool(req_val_errs)

    derived_packages, disallowed_imports = derive_project_requirements(project_dir)
    app_module, entrypoint_path = _find_app_entrypoint(project_dir, src_dir)
    unincluded_routers, _, static_routes = _inspect_src_routers(
        project_dir, src_dir, entrypoint_path
    )
    has_web_app = (
        _file_has_web_indicators(py_files) or bool(expected_endpoints) or bool(unincluded_routers)
    )

    should_verify_runtime = (
        req_has_packages or req_has_errors or has_web_app or bool(disallowed_imports)
    )
    if not should_verify_runtime:
        if app_module is not None:
            startup_cmd = [
                sys.executable,
                "-c",
                f"import importlib, sys; sys.path.insert(0, '.'); importlib.import_module('{app_module}')",
            ]
            try:
                startup_proc = subprocess.run(
                    startup_cmd,
                    cwd=str(project_dir),
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if startup_proc.returncode != 0:
                    err_out = (startup_proc.stderr or startup_proc.stdout or "").strip()
                    return GateResult(
                        name="G3",
                        passed=False,
                        message=f"Gate G3 failed startup verification for '{app_module}': {err_out}",
                        details={"app_module": app_module, "startup_error": err_out},
                    )
            except Exception as exc:
                return GateResult(
                    name="G3",
                    passed=False,
                    message=f"Gate G3 failed startup verification for '{app_module}': {exc}",
                    details={"app_module": app_module, "startup_error": str(exc)},
                )
        return GateResult(
            name="G3",
            passed=True,
            message=f"Gate G3 passed: All {len(py_files)} file(s) compiled successfully and ruff check passed.",
            details={
                "files_compiled": len(py_files),
                "ruff_output": ruff_output,
                "app_module": app_module,
            },
        )

    failures: list[str] = []
    if disallowed_imports:
        failures.append(
            f"Disallowed dependency import(s) found in source code: {disallowed_imports} "
            "(do NOT use python-jose; use PyJWT instead)."
        )

    # (a) Per-run venv setup & pip install of requirements only
    venv_dir = project_dir / ".venv"
    venv_ok, venv_err, venv_python, installed_specs = _ensure_and_install_venv(
        project_dir, req_file
    )
    if not venv_ok:
        failures.append(f"(a) Virtual environment / requirements install failed: {venv_err}")

    # (b) Import the app module inside the per-run .venv
    app_imported = False
    has_app = False
    app_routes: list[tuple[str, str]] = []
    import_err: str | None = None

    if app_module is None:
        if has_web_app:
            failures.append(
                "(b) App import failed: no app entrypoint module (e.g. src/main.py) found in project."
            )
    elif venv_python.exists():
        app_imported, has_app, app_routes, import_err = _inspect_app_in_venv(
            venv_python, project_dir, app_module
        )
        if not app_imported:
            failures.append(
                f"(b) App module '{app_module}' failed to import in .venv: {import_err}"
            )
        elif has_web_app and not has_app:
            failures.append(
                f"(b) App module '{app_module}' imported cleanly but exposes no ASGI/WSGI 'app' object."
            )
    else:
        failures.append(
            f"(b) Cannot import app module '{app_module}': per-run venv Python missing at {venv_python}."
        )

    # (c) CONTRACT CHECK: every endpoint listed in manifest.json exists in app.routes
    missing_routes: list[str] = []
    if expected_endpoints:
        if app_imported and has_app:
            norm_actual = {_normalize_route(m, p) for m, p in app_routes}
            missing_routes = [
                label for nm, np_, label in expected_endpoints if (nm, np_) not in norm_actual
            ]
        elif static_routes:
            # Diagnostic comparison against AST-declared included routes when runtime import fails.
            norm_static = {_normalize_route(m, p) for m, p in static_routes}
            missing_routes = [
                label for nm, np_, label in expected_endpoints if (nm, np_) not in norm_static
            ]
        else:
            missing_routes = [label for _, _, label in expected_endpoints]

        if missing_routes:
            failures.append(
                f"(c) CONTRACT CHECK failed: {len(missing_routes)} manifest endpoint(s) missing from app route table: "
                f"{missing_routes}"
            )

    # (d) Router check: fail if any router module in src/ is not included by main.py
    if unincluded_routers:
        failures.append(
            f"(d) Unincluded router module(s) in src/ not registered in main.py: {unincluded_routers}"
        )

    details: dict[str, Any] = {
        "files_compiled": len(py_files),
        "ruff_output": ruff_output,
        "venv_path": str(venv_dir),
        "requirements_file": str(req_file),
        "requirements": installed_specs if installed_specs else derived_packages,
        "disallowed_imports": disallowed_imports,
        "app_module": app_module,
        "app_imported": app_imported,
        "has_app": has_app,
        "app_routes": [f"{m} {p}" for m, p in app_routes],
        "expected_endpoints": [label for _, _, label in expected_endpoints],
        "missing_routes": missing_routes,
        "unincluded_routers": unincluded_routers,
        "failures": failures,
    }

    if failures:
        summary_lines = "\n".join(f"  - {reason}" for reason in failures)
        return GateResult(
            name="G3",
            passed=False,
            message=f"Gate G3 failed runtime verification:\n{summary_lines}",
            details=details,
        )

    return GateResult(
        name="G3",
        passed=True,
        message=(
            f"Gate G3 passed: All {len(py_files)} file(s) compiled cleanly, ruff check passed, "
            f"venv requirements installed, app '{app_module}' imported, "
            f"{len(expected_endpoints)} manifest route(s) verified, and all src/ routers included."
        ),
        details=details,
    )


def _is_vacuous_assert_expr(expr: ast.AST) -> bool:
    """
    Return True if an assertion expression is vacuous:
    - isinstance(...)
    - <expr> is not None (or None is not <expr>)
    - boolean conjunction (and) whose clauses are all vacuous
    """
    if isinstance(expr, ast.Call):
        func = expr.func
        if isinstance(func, ast.Name) and func.id == "isinstance":
            return True
    elif isinstance(expr, ast.Compare):
        if expr.ops and all(isinstance(op, ast.IsNot) for op in expr.ops):
            operands = [expr.left] + list(expr.comparators)
            if any(isinstance(o, ast.Constant) and o.value is None for o in operands):
                return True
    elif isinstance(expr, ast.BoolOp) and isinstance(expr.op, ast.And):
        return bool(expr.values) and all(_is_vacuous_assert_expr(v) for v in expr.values)
    return False


def _is_raises_or_unittest_assert(call: ast.Call) -> bool:
    """Recognize pytest.raises / pytest.warns / pytest.fail / self.assert* checks."""
    func = call.func
    if isinstance(func, ast.Attribute):
        if func.attr in {"raises", "warns", "fail"}:
            return True
        if (
            isinstance(func.value, ast.Name)
            and func.value.id == "self"
            and func.attr.startswith("assert")
        ):
            return True
    elif isinstance(func, ast.Name) and func.id in {"raises", "warns", "fail"}:
        return True
    return False


def _collect_statements_in_fn(node: ast.AST) -> list[ast.AST]:
    """Yield AST nodes inside a function body without descending into nested defs/classes."""
    collected: list[ast.AST] = []
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        collected.append(child)
        collected.extend(_collect_statements_in_fn(child))
    return collected


def _analyze_test_function_vacuity(
    fn_node: Union[ast.FunctionDef, ast.AsyncFunctionDef],
    rel_file: str,
    qual_name: str,
) -> tuple[bool, dict[str, Any] | None]:
    """
    Inspect a single test function for vacuous assertions or missing assertions.
    Returns (is_vacuous, violation_dict_or_none).
    """
    nodes = _collect_statements_in_fn(fn_node)
    substantive_count = 0
    vacuous_details: list[str] = []

    for sub in nodes:
        if isinstance(sub, ast.Assert):
            if _is_vacuous_assert_expr(sub.test):
                src_seg = ast.unparse(sub.test) if hasattr(ast, "unparse") else "vacuous assert"
                vacuous_details.append(
                    f"line {getattr(sub, 'lineno', fn_node.lineno)}: assert {src_seg}"
                )
            else:
                substantive_count += 1
        elif isinstance(sub, ast.Call) and _is_raises_or_unittest_assert(sub):
            substantive_count += 1

    if substantive_count == 0:
        if vacuous_details:
            reason = "only vacuous assertion(s) (isinstance / is not None)"
        else:
            reason = "no assert statement found"
        return True, {
            "file": rel_file,
            "test": qual_name,
            "fn_name": fn_node.name,
            "line": fn_node.lineno,
            "reason": reason,
            "vacuous_details": vacuous_details,
        }
    return False, None


def check_tests_vacuity(project_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Statically scan project_dir/tests/ for test functions with no assertions or
    only vacuous assertions (isinstance(...), is not None).

    Returns (vacuous_tests, non_vacuous_tests).
    """
    tests_dir = project_dir / "tests"
    vacuous_tests: list[dict[str, Any]] = []
    non_vacuous_tests: list[dict[str, Any]] = []
    if not tests_dir.exists():
        return vacuous_tests, non_vacuous_tests

    test_files = [
        p
        for p in _iter_py_files(tests_dir)
        if p.name != "conftest.py" and (p.name.startswith("test_") or p.name.endswith("_test.py"))
    ]

    for tfile in test_files:
        try:
            rel_tpath = str(tfile.relative_to(project_dir)).replace("\\", "/")
        except ValueError:
            rel_tpath = tfile.name
        try:
            source = tfile.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(source, filename=str(tfile))
        except SyntaxError as exc:
            vacuous_tests.append(
                {
                    "file": rel_tpath,
                    "test": "<module>",
                    "fn_name": "<module>",
                    "line": exc.lineno or 1,
                    "reason": f"SyntaxError in test file: {exc}",
                    "vacuous_details": [],
                }
            )
            continue

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith(
                "test_"
            ):
                doc = ast.get_docstring(node) or ""
                is_vac, violation = _analyze_test_function_vacuity(node, rel_tpath, node.name)
                if is_vac and violation is not None:
                    vacuous_tests.append(violation)
                else:
                    non_vacuous_tests.append(
                        {
                            "file": rel_tpath,
                            "test": node.name,
                            "fn_name": node.name,
                            "docstring": doc,
                            "line": node.lineno,
                        }
                    )
            elif isinstance(node, ast.ClassDef):
                for sub in node.body:
                    if isinstance(
                        sub, (ast.FunctionDef, ast.AsyncFunctionDef)
                    ) and sub.name.startswith("test_"):
                        doc = ast.get_docstring(sub) or ""
                        qual = f"{node.name}::{sub.name}"
                        is_vac, violation = _analyze_test_function_vacuity(sub, rel_tpath, qual)
                        if is_vac and violation is not None:
                            vacuous_tests.append(violation)
                        else:
                            non_vacuous_tests.append(
                                {
                                    "file": rel_tpath,
                                    "test": qual,
                                    "fn_name": sub.name,
                                    "docstring": doc,
                                    "line": sub.lineno,
                                }
                            )

    return vacuous_tests, non_vacuous_tests


def _resolve_g4_dirs(
    test_report: Union[TestReport, dict[str, Any], Path],
    project_dir: Path | None,
    artifacts_dir: Path | None,
) -> tuple[Path | None, Path | None]:
    """Resolve optional project_dir and artifacts_dir for extended Gate G4 checks."""
    eff_artifacts = artifacts_dir
    eff_project = project_dir

    if eff_artifacts is None and isinstance(test_report, Path):
        parent = test_report.parent
        if (parent / "requirements.json").exists() or (parent / "manifest.json").exists():
            eff_artifacts = parent

    if eff_project is None and eff_artifacts is not None:
        sibling_proj = eff_artifacts.parent / "project"
        if sibling_proj.exists():
            eff_project = sibling_proj

    if eff_project is None and isinstance(test_report, Path):
        parent = test_report.parent
        if (parent / "tests").exists():
            eff_project = parent
        elif (parent.parent / "project").exists():
            eff_project = parent.parent / "project"

    if eff_artifacts is None and eff_project is not None:
        for cand in (eff_project.parent / "artifacts", eff_project):
            if (cand / "requirements.json").exists() or (cand / "manifest.json").exists():
                eff_artifacts = cand
                break

    return eff_project, eff_artifacts


def evaluate_gate_g4(
    test_report: Union[TestReport, dict[str, Any], Path],
    min_coverage: float = 80.0,
    project_dir: Path | None = None,
    artifacts_dir: Path | None = None,
) -> GateResult:
    """
    Gate G4 (Testing & Quality Gate):
    - All tests must pass (failed == 0 and total > 0).
    - Code coverage must meet or exceed min_coverage (default 80.0%, configurable).
    - When project/artifacts directories are supplied or discoverable:
      * Reject tests whose only assertions are isinstance(...), `is not None`, or no assert at all.
      * Every requirement in requirements.json must have >= 1 non-vacuous test with its own R-ID.
      * Every test file declared in manifest.json must exist on disk.
    """
    if isinstance(test_report, Path):
        if not test_report.exists():
            return GateResult(
                name="G4",
                passed=False,
                message=f"Gate G4 failed: Test report file not found at {test_report}.",
                details={"file": str(test_report)},
            )
        try:
            report_data = json.loads(test_report.read_text(encoding="utf-8"))
            report = TestReport.from_dict(report_data)
        except Exception as exc:
            return GateResult(
                name="G4",
                passed=False,
                message=f"Gate G4 failed to parse test report: {exc}",
                details={"error": str(exc)},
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
            details={"type": type(test_report).__name__},
        )

    eff_project, eff_artifacts = _resolve_g4_dirs(test_report, project_dir, artifacts_dir)

    g4_reasons: list[str] = []

    # 1. Check for test failures
    if report.failed > 0 or len(report.failures) > 0:
        g4_reasons.append(f"{report.failed} test(s) failed.")

    # 2. Check total test count
    if report.total == 0 and report.passed == 0:
        g4_reasons.append("No tests were executed (total is 0).")

    # 3. Check code coverage threshold
    if report.coverage < min_coverage:
        g4_reasons.append(
            f"Code coverage {report.coverage:.1f}% is below the required threshold of {min_coverage:.1f}%."
        )

    # 4. Static vacuity check, manifest test file existence, and R-ID requirement coverage
    vacuous_tests: list[dict[str, Any]] = []
    non_vacuous_tests: list[dict[str, Any]] = []
    missing_test_files: list[str] = []
    untested_requirements: list[str] = []

    if eff_project is not None:
        vacuous_tests, non_vacuous_tests = check_tests_vacuity(eff_project)
        if vacuous_tests:
            listed = "; ".join(
                f"{v['file']}::{v['test']} (line {v['line']}: {v['reason']})"
                for v in vacuous_tests[:10]
            )
            g4_reasons.append(f"Vacuity check rejected {len(vacuous_tests)} test(s): {listed}")

        manifest_data: dict[str, Any] = {}
        if eff_artifacts is not None and (eff_artifacts / "manifest.json").exists():
            try:
                loaded_man = json.loads(
                    (eff_artifacts / "manifest.json").read_text(encoding="utf-8")
                )
                if isinstance(loaded_man, dict):
                    manifest_data = loaded_man
            except Exception:
                manifest_data = {}

        for raw_f in manifest_data.get("files", []) or []:
            norm_f = str(raw_f).replace("\\", "/").strip()
            if _is_test_path(norm_f) and not (eff_project / norm_f).exists():
                missing_test_files.append(norm_f)

        if missing_test_files:
            g4_reasons.append(f"Missing manifest test file(s): {missing_test_files}")

        if eff_artifacts is not None and (eff_artifacts / "requirements.json").exists():
            try:
                req_data = json.loads(
                    (eff_artifacts / "requirements.json").read_text(encoding="utf-8")
                )
            except Exception:
                req_data = {}
            reqs = req_data.get("requirements", []) if isinstance(req_data, dict) else []
            for req in reqs:
                if not isinstance(req, dict):
                    continue
                rid = str(req.get("id", "")).strip()
                if not rid:
                    continue
                matched = [
                    t
                    for t in non_vacuous_tests
                    if _test_mentions_req_id(t["fn_name"], t["docstring"], rid)
                ]
                if not matched:
                    untested_requirements.append(rid)

            if untested_requirements:
                g4_reasons.append(
                    f"Requirement(s) missing >= 1 non-vacuous test with own R-ID: {untested_requirements}"
                )

    details: dict[str, Any] = {
        "total": report.total,
        "passed": report.passed,
        "failed": report.failed,
        "failures": report.failures,
        "coverage": report.coverage,
        "min_coverage": min_coverage,
        "vacuous_tests": vacuous_tests,
        "non_vacuous_tests_count": len(non_vacuous_tests),
        "missing_test_files": missing_test_files,
        "untested_requirements": untested_requirements,
    }

    if g4_reasons:
        if len(g4_reasons) == 1:
            msg = f"Gate G4 failed: {g4_reasons[0]}"
        else:
            joined = "\n".join(f"  - {r}" for r in g4_reasons)
            msg = f"Gate G4 failed:\n{joined}"
        return GateResult(
            name="G4",
            passed=False,
            message=msg,
            details=details,
        )

    return GateResult(
        name="G4",
        passed=True,
        message=(
            f"Gate G4 passed: All {report.passed} test(s) passed successfully "
            f"with {report.coverage:.1f}% code coverage (threshold: {min_coverage:.1f}%)."
        ),
        details=details,
    )


def evaluate_gate_g5(review_report: Union[ReviewReport, dict[str, Any], Path]) -> GateResult:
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
                details={"file": str(review_report)},
            )
        try:
            report_data = json.loads(review_report.read_text(encoding="utf-8"))
            report = ReviewReport.from_dict(report_data)
        except Exception as exc:
            return GateResult(
                name="G5",
                passed=False,
                message=f"Gate G5 failed to parse review report: {exc}",
                details={"error": str(exc)},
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
            details={"type": type(review_report).__name__},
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
                "major_findings": [f.to_dict() for f in major_findings],
                "minor_count": len(minor_findings),
            },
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
            "major_findings": [f.to_dict() for f in major_findings],
            "minor_count": len(minor_findings),
            "verdict": report.verdict,
        },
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
            details={"missing_file": "README.md"},
        )

    docs_dir = project_dir / "docs"
    arch_doc = docs_dir / "ARCHITECTURE.md"
    if not docs_dir.exists() and not arch_doc.exists():
        return GateResult(
            name="G6",
            passed=False,
            message="Gate G6 failed: Neither docs/ directory nor docs/ARCHITECTURE.md found.",
            details={"missing_file": "docs/ARCHITECTURE.md"},
        )
    if arch_doc.exists() and not arch_doc.read_text(encoding="utf-8", errors="replace").strip():
        return GateResult(
            name="G6",
            passed=False,
            message="Gate G6 failed: docs/ARCHITECTURE.md is empty.",
            details={"empty_file": "docs/ARCHITECTURE.md"},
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
            details={"missing_sections": missing_sections},
        )

    return GateResult(
        name="G6",
        passed=True,
        message="Gate G6 passed: README.md and docs/ exist with all required sections (setup, usage, tests).",
        details={
            "readme_present": True,
            "docs_present": True,
            "required_sections_present": required_sections,
        },
    )
