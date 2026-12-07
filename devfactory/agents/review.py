"""
devfactory/agents/review.py
===========================

Code Reviewer Agent for DevFactory AI.
Responsible for:
- Performing deterministic static security & maintainability analysis on src/
- Running an LLM-assisted read-only review pass citing file:line for every finding
- Merging and deduplicating static + LLM findings cleanly
- Writing review.json and review.md artifacts
- Enforcing Gate G5 (zero critical findings)
"""

import ast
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
    resolve_provider_label,
    safe_metric_int,
    sync_llm_client_model,
)
from devfactory.artifacts.models import AgentOutcome, ReviewFinding, ReviewReport
from devfactory.artifacts.store import ArtifactStore
from devfactory.artifacts.validators import validate_json_string
from devfactory.orchestrator.gates import (
    GateResult,
    check_tests_vacuity,
    evaluate_gate_g5,
    validate_requirements_lines,
)


IGNORED_REVIEW_DIRS = {".venv", "venv", "__pycache__", ".ruff_cache", ".pytest_cache", ".git"}
SENSITIVE_ENV_TOKENS = ("SECRET", "KEY", "PASSWORD", "TOKEN")
AUTH_KEYWORDS_RE = re.compile(
    r"\b(?:auth|authentication|authorized|unauthorized|jwt|bearer|login|token|oauth|rbac|401)\b",
    re.IGNORECASE,
)
AUTH_DEP_NAME_TOKENS = (
    "auth",
    "current_user",
    "user",
    "token",
    "jwt",
    "oauth",
    "bearer",
    "security",
    "role",
    "admin",
    "permission",
    "session",
)
PUBLIC_ROUTE_PATHS = {
    "/login",
    "/token",
    "/auth/login",
    "/register",
    "/signup",
    "/health",
    "/healthz",
    "/ready",
    "/ping",
    "/docs",
    "/redoc",
    "/openapi.json",
}
SQL_FSTRING_RE = re.compile(
    r"\b(?:SELECT\b[\s\S]*\bFROM|INSERT\s+INTO|UPDATE\b[\s\S]*\bSET|DELETE\s+FROM|ALTER\s+TABLE|DROP\s+TABLE)\b",
    re.IGNORECASE,
)


def _iter_src_py_files(src_dir: Path) -> list[Path]:
    """Return sorted .py files under src_dir skipping venv/cache subdirectories."""
    if not src_dir.exists():
        return []
    files: list[Path] = []
    for py_file in sorted(src_dir.rglob("*.py")):
        rel_parts = py_file.relative_to(src_dir).parts
        if any(p in IGNORED_REVIEW_DIRS for p in rel_parts):
            continue
        files.append(py_file)
    return files


def _load_requirements_for_review(
    project_dir: Path, artifacts_dir: Path | None = None
) -> dict[str, Any] | None:
    """Resolve requirements.json from explicit artifacts_dir or standard sibling paths."""
    candidates: list[Path] = []
    if artifacts_dir is not None:
        candidates.append(artifacts_dir / "requirements.json")
    candidates.extend(
        [
            project_dir.parent / "artifacts" / "requirements.json",
            project_dir / "requirements.json",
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


def _requirements_mention_auth(req_data: dict[str, Any] | None) -> bool:
    """Return True if requirements.json mentions authentication, JWT, login, bearer, or tokens."""
    if not req_data:
        return False
    chunks: list[str] = [
        str(req_data.get("project_name", "")),
        str(req_data.get("summary", "")),
    ]
    for list_key in ("assumptions", "constraints"):
        for item in req_data.get(list_key, []) or []:
            chunks.append(str(item))
    for req in req_data.get("requirements", []) or []:
        if not isinstance(req, dict):
            continue
        chunks.append(str(req.get("title", "")))
        chunks.append(str(req.get("description", "")))
        for ac in req.get("acceptance_criteria", []) or []:
            chunks.append(str(ac))
    return bool(AUTH_KEYWORDS_RE.search("\n".join(chunks)))


def _call_target_parts(node: ast.AST) -> list[str]:
    """Extract dotted name parts from Name or Attribute call target."""
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, ast.Attribute):
        prefix = _call_target_parts(node.value)
        return prefix + [node.attr] if prefix else [node.attr]
    return []


def _extract_const_str(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _fstring_static_text(joined: ast.JoinedStr) -> str:
    """Join literal string fragments of an f-string AST node."""
    return " ".join(
        val.value
        for val in joined.values
        if isinstance(val, ast.Constant) and isinstance(val.value, str)
    )


def _node_mentions_password(node: ast.AST) -> bool:
    """Return True if identifiers or string constants inside AST mention password."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and any(
            tok in sub.id.lower() for tok in ("password", "passwd", "pwd")
        ):
            return True
        if isinstance(sub, ast.Attribute) and any(
            tok in sub.attr.lower() for tok in ("password", "passwd", "pwd")
        ):
            return True
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            if any(tok in sub.value.lower() for tok in ("password", "passwd")):
                return True
    return False


def _fn_uses_salt_or_kdf(fn_node: Union[ast.FunctionDef, ast.AsyncFunctionDef]) -> bool:
    """Return True if enclosing function uses salt or a slow password KDF."""
    for sub in ast.walk(fn_node):
        if isinstance(sub, ast.Name) and "salt" in sub.id.lower():
            return True
        if isinstance(sub, ast.arg) and "salt" in sub.arg.lower():
            return True
        if isinstance(sub, ast.Call):
            parts = [p.lower() for p in _call_target_parts(sub.func)]
            if any(
                k in parts
                for k in ("pbkdf2_hmac", "scrypt", "bcrypt", "argon2", "hashpw", "checkpw")
            ):
                return True
    return False


def _is_auth_dependency_expr(expr: ast.AST) -> bool:
    """
    Return True if expr is Depends(<auth_dep>) or Security(...) referencing an auth/user/token
    dependency (explicitly NOT Depends(lambda ...) or non-auth helpers like Depends(get_db)).
    """
    for sub in ast.walk(expr):
        if not isinstance(sub, ast.Call):
            continue
        parts = _call_target_parts(sub.func)
        cname = parts[-1] if parts else ""
        if cname == "Security":
            return True
        if cname == "Depends":
            dep_arg: ast.AST | None = sub.args[0] if sub.args else None
            if dep_arg is None:
                for kw in sub.keywords:
                    if kw.arg == "dependency":
                        dep_arg = kw.value
                        break
            if dep_arg is None or isinstance(dep_arg, ast.Lambda):
                return False
            dep_names = " ".join(_call_target_parts(dep_arg)).lower()
            if not dep_names:
                dep_names = ast.unparse(dep_arg).lower() if hasattr(ast, "unparse") else ""
            if any(tok in dep_names for tok in AUTH_DEP_NAME_TOKENS):
                return True
    return False


def _decorator_or_router_has_auth(dec_call: ast.Call) -> bool:
    """Check dependencies=[...] keyword argument inside @router.<m>(...) or APIRouter(...)."""
    for kw in dec_call.keywords:
        if kw.arg == "dependencies" and _is_auth_dependency_expr(kw.value):
            return True
    return False


def _fn_signature_has_auth_dependency(
    fn_node: Union[ast.FunctionDef, ast.AsyncFunctionDef],
) -> bool:
    """Inspect route handler defaults and Annotated[...] parameter annotations for auth Depends."""
    all_args = (
        list(fn_node.args.posonlyargs) + list(fn_node.args.args) + list(fn_node.args.kwonlyargs)
    )
    defaults = list(fn_node.args.defaults) + [d for d in fn_node.args.kw_defaults if d is not None]
    for d in defaults:
        if _is_auth_dependency_expr(d):
            return True
    for arg in all_args:
        if arg.annotation is not None and _is_auth_dependency_expr(arg.annotation):
            return True
    return False


def _is_public_route_path(full_path: str) -> bool:
    """Return True if path is an inherently public/health/auth-bootstrap endpoint."""
    norm = full_path.strip().rstrip("/") or "/"
    if norm in PUBLIC_ROUTE_PATHS:
        return True
    for pub in ("/login", "/token", "/register", "/signup", "/health", "/healthz"):
        if norm.endswith(pub):
            return True
    return False


def perform_static_code_review(
    project_dir: Path,
    artifacts_dir: Path | None = None,
) -> list[ReviewFinding]:
    """
    Perform deterministic static code analysis on all Python files in src/.
    Detects:
    - Hardcoded plaintext secrets & os.getenv/os.environ.get secret fallbacks (CRITICAL)
    - SQL injection via f-strings or concatenation (CRITICAL)
    - Unsafe eval()/exec() (CRITICAL)
    - Weak password hashing: md5 / sha1 / unsalted sha256 (MAJOR)
    - API routes missing an auth dependency when requirements mention auth (MAJOR)
    - FastAPI Depends(lambda ...) (MAJOR)
    - Deprecated datetime.utcnow (MINOR)
    - Bare except: handlers (MINOR)
    - Missing public function docstrings & return type annotations (MINOR)
    """
    src_dir = project_dir / "src"
    findings: list[ReviewFinding] = []
    if not src_dir.exists():
        return findings

    req_data = _load_requirements_for_review(project_dir, artifacts_dir=artifacts_dir)
    auth_required = _requirements_mention_auth(req_data)

    finding_counter = 1

    def _add(
        prefix: str,
        severity: str,
        category: str,
        description: str,
        rel_path: str,
        line: int | None,
        recommendation: str,
    ) -> None:
        nonlocal finding_counter
        findings.append(
            ReviewFinding(
                id=f"{prefix}-{finding_counter:03d}",
                severity=severity,
                category=category,
                description=description,
                file=rel_path,
                line=line,
                recommendation=recommendation,
            )
        )
        finding_counter += 1

    for py_file in _iter_src_py_files(src_dir):
        rel_path = str(py_file.relative_to(project_dir)).replace("\\", "/")
        try:
            content = py_file.read_text(encoding="utf-8", errors="replace")
            lines = content.splitlines()
        except Exception:
            continue

        # 1. Regex check for plaintext hardcoded secret assignments
        for idx, line in enumerate(lines, start=1):
            line_str = line.strip()
            secret_match = re.search(
                r"^(?:[A-Z_]*SECRET|[A-Z_]*KEY|[A-Z_]*PASSWORD|[A-Z_]*TOKEN|password|api_key)"
                r'(?:\s*:\s*[^=]+)?\s*=\s*["\']([a-zA-Z0-9_\-!@#$%^&*]{8,})["\']',
                line_str,
            )
            if (
                secret_match
                and "os.getenv" not in line_str
                and "dev-" not in line_str.lower()
                and "placeholder" not in line_str.lower()
            ):
                _add(
                    "SEC",
                    "critical",
                    "security",
                    f"Potential hardcoded secret or credential detected: '{line_str[:40]}...'",
                    rel_path,
                    idx,
                    "Retrieve credentials dynamically from environment variables using os.getenv() without defaults.",
                )

        # 2. AST inspection with enclosing-function context
        try:
            tree = ast.parse(content, filename=str(py_file))
        except SyntaxError:
            continue

        reported_sql_lines: set[int] = set()
        reported_utcnow_lines: set[int] = set()
        router_prefixes: dict[str, str] = {}
        router_has_auth: dict[str, bool] = {}

        # Pre-pass: inspect router variables and top-level/module metadata
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                parts = _call_target_parts(node.value.func)
                if parts and parts[-1] == "APIRouter":
                    pfx = ""
                    for kw in node.value.keywords:
                        if kw.arg == "prefix":
                            pfx = _extract_const_str(kw.value) or ""
                    has_auth = _decorator_or_router_has_auth(node.value)
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name):
                            router_prefixes[tgt.id] = pfx
                            router_has_auth[tgt.id] = has_auth

        class _FileVisitor(ast.NodeVisitor):
            def __init__(self) -> None:
                self.fn_stack: list[Union[ast.FunctionDef, ast.AsyncFunctionDef]] = []

            def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                self._handle_function(node, is_top_level=(node in tree.body))

            def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
                self._handle_function(node, is_top_level=(node in tree.body))

            def _handle_function(
                self,
                node: Union[ast.FunctionDef, ast.AsyncFunctionDef],
                is_top_level: bool,
            ) -> None:
                # Route auth dependency check (MAJOR when requirements mention auth)
                if auth_required:
                    for dec in node.decorator_list:
                        if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute):
                            method_attr = dec.func.attr.lower()
                            if method_attr in {
                                "get",
                                "post",
                                "put",
                                "delete",
                                "patch",
                                "api_route",
                            }:
                                router_var = (
                                    dec.func.value.id
                                    if isinstance(dec.func.value, ast.Name)
                                    else ""
                                )
                                sub_path = _extract_const_str(dec.args[0]) if dec.args else None
                                if sub_path is None:
                                    for kw in dec.keywords:
                                        if kw.arg == "path":
                                            sub_path = _extract_const_str(kw.value)
                                            break
                                full_path = (
                                    router_prefixes.get(router_var, "") + (sub_path or "")
                                ).strip() or "/"
                                if not _is_public_route_path(full_path):
                                    has_auth = (
                                        router_has_auth.get(router_var, False)
                                        or _decorator_or_router_has_auth(dec)
                                        or _fn_signature_has_auth_dependency(node)
                                    )
                                    if not has_auth:
                                        _add(
                                            "AUTH",
                                            "major",
                                            "security",
                                            (
                                                f"Route handler '{node.name}' ({method_attr.upper()} {full_path}) "
                                                "lacks an authentication dependency (Depends) while requirements require auth."
                                            ),
                                            rel_path,
                                            node.lineno,
                                            "Add an auth dependency (e.g., current_user: User = Depends(get_current_user)).",
                                        )

                # Missing docstring & return type hints on public functions
                if is_top_level and not node.name.startswith("_"):
                    has_doc = bool(
                        node.body
                        and isinstance(node.body[0], ast.Expr)
                        and isinstance(node.body[0].value, ast.Constant)
                        and isinstance(node.body[0].value.value, str)
                    )
                    if not has_doc:
                        _add(
                            "DOC",
                            "minor",
                            "documentation",
                            f"Public function '{node.name}' is missing a docstring.",
                            rel_path,
                            node.lineno,
                            "Add a descriptive docstring summarizing arguments and return values.",
                        )
                    if node.returns is None:
                        _add(
                            "TYPE",
                            "minor",
                            "type_hints",
                            f"Public function '{node.name}' lacks return type annotation.",
                            rel_path,
                            node.lineno,
                            "Add explicit return type annotation (e.g., -> None, -> Dict[str, Any]).",
                        )

                self.fn_stack.append(node)
                self.generic_visit(node)
                self.fn_stack.pop()

            def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
                if node.type is None:
                    _add(
                        "MAINT",
                        "minor",
                        "maintainability",
                        "Bare 'except:' handler silences unexpected exceptions.",
                        rel_path,
                        getattr(node, "lineno", None),
                        "Catch specific exception types (e.g. ValueError, KeyError) instead of bare except.",
                    )
                self.generic_visit(node)

            def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
                # SQL query built with f-strings anywhere in code (CRITICAL)
                lno = getattr(node, "lineno", None)
                if lno not in reported_sql_lines:
                    static_text = _fstring_static_text(node)
                    if SQL_FSTRING_RE.search(static_text):
                        if lno is not None:
                            reported_sql_lines.add(lno)
                        _add(
                            "SEC",
                            "critical",
                            "security",
                            "SQL query built with f-string interpolation, risking SQL injection.",
                            rel_path,
                            lno,
                            "Use parameterized SQL queries with '?' placeholders and parameter tuples.",
                        )
                self.generic_visit(node)

            def visit_Attribute(self, node: ast.Attribute) -> None:
                if node.attr == "utcnow":
                    lno = getattr(node, "lineno", None)
                    if lno not in reported_utcnow_lines:
                        if lno is not None:
                            reported_utcnow_lines.add(lno)
                        _add(
                            "MAINT",
                            "minor",
                            "maintainability",
                            "Deprecated datetime.utcnow used; returns naive UTC datetime.",
                            rel_path,
                            lno,
                            "Use datetime.now(timezone.utc) for timezone-aware UTC timestamps.",
                        )
                self.generic_visit(node)

            def visit_Call(self, node: ast.Call) -> None:
                parts = _call_target_parts(node.func)
                func_name = parts[-1] if parts else None
                full_call = ".".join(parts)
                lno = getattr(node, "lineno", None)

                # 1. Unsafe eval / exec (CRITICAL)
                if func_name in {"eval", "exec"}:
                    _add(
                        "SEC",
                        "critical",
                        "security",
                        f"Call to unsafe execution function '{func_name}()'.",
                        rel_path,
                        lno,
                        f"Replace '{func_name}()' with safe parsing or structured dispatch logic.",
                    )

                # 2. SQL injection inside .execute(...) (CRITICAL)
                if func_name == "execute" and node.args:
                    first_arg = node.args[0]
                    arg_line = getattr(first_arg, "lineno", lno)
                    if isinstance(first_arg, ast.JoinedStr) and arg_line not in reported_sql_lines:
                        if arg_line is not None:
                            reported_sql_lines.add(arg_line)
                        _add(
                            "SEC",
                            "critical",
                            "security",
                            "SQL query constructed via dynamic f-string formatting, risking SQL injection.",
                            rel_path,
                            arg_line,
                            "Use parameterized SQL queries with '?' placeholders and argument tuples.",
                        )
                    elif isinstance(first_arg, ast.BinOp) and isinstance(first_arg.op, ast.Add):
                        _add(
                            "SEC",
                            "critical",
                            "security",
                            "SQL query constructed via string concatenation, risking SQL injection.",
                            rel_path,
                            arg_line,
                            "Use parameterized SQL queries with '?' placeholders and argument tuples.",
                        )

                # 3. Hardcoded secret fallback in os.getenv("X", "literal") / os.environ.get("X", "literal")
                if full_call in {"os.getenv", "os.environ.get", "getenv"}:
                    var_node = node.args[0] if node.args else None
                    default_node: ast.AST | None = node.args[1] if len(node.args) >= 2 else None
                    for kw in node.keywords:
                        if kw.arg == "key" and var_node is None:
                            var_node = kw.value
                        elif kw.arg == "default" and default_node is None:
                            default_node = kw.value
                    var_name = _extract_const_str(var_node) if var_node is not None else None
                    default_val = (
                        _extract_const_str(default_node) if default_node is not None else None
                    )
                    if (
                        var_name
                        and any(tok in var_name.upper() for tok in SENSITIVE_ENV_TOKENS)
                        and default_val is not None
                        and default_val.strip() != ""
                    ):
                        _add(
                            "SEC",
                            "critical",
                            "security",
                            (
                                f"Hardcoded secret fallback literal in {full_call}('{var_name}', ...) "
                                "exposes sensitive credential in source code."
                            ),
                            rel_path,
                            lno,
                            f"Remove fallback literal from {full_call}('{var_name}') and require secret via environment.",
                        )

                # 4. Weak hashing: md5 / sha1 / unsalted sha256 for passwords (MAJOR)
                weak_alg: str | None = None
                if full_call in {"hashlib.md5", "md5"}:
                    weak_alg = "md5"
                elif full_call in {"hashlib.sha1", "sha1"}:
                    weak_alg = "sha1"
                elif full_call in {"hashlib.sha256", "sha256"}:
                    weak_alg = "sha256"
                elif full_call == "hashlib.new" and node.args:
                    alg_name = _extract_const_str(node.args[0])
                    if alg_name and alg_name.lower() in {"md5", "sha1", "sha256"}:
                        weak_alg = alg_name.lower()

                if weak_alg in {"md5", "sha1"}:
                    _add(
                        "CRYPTO",
                        "major",
                        "security",
                        f"Weak cryptographic hash '{weak_alg}' used; unsuitable for password/security hashing.",
                        rel_path,
                        lno,
                        "Use a strong salted KDF such as bcrypt, argon2, hashlib.scrypt, or hashlib.pbkdf2_hmac.",
                    )
                elif weak_alg == "sha256":
                    cur_fn = self.fn_stack[-1] if self.fn_stack else None
                    in_pw_fn = cur_fn is not None and (
                        any(t in cur_fn.name.lower() for t in ("password", "passwd", "pwd"))
                        or any(
                            any(t in a.arg.lower() for t in ("password", "passwd", "pwd"))
                            for a in cur_fn.args.args + cur_fn.args.kwonlyargs
                        )
                    )
                    if in_pw_fn or _node_mentions_password(node):
                        salted = cur_fn is not None and _fn_uses_salt_or_kdf(cur_fn)
                        if not salted:
                            _add(
                                "CRYPTO",
                                "major",
                                "security",
                                "Weak password hashing: unsalted sha256 lacks a salt and slow work factor.",
                                rel_path,
                                lno,
                                "Replace unsalted sha256 with bcrypt, argon2, hashlib.scrypt, or hashlib.pbkdf2_hmac.",
                            )

                # 5. FastAPI Depends(lambda ...) (MAJOR)
                if func_name == "Depends":
                    dep_arg: ast.AST | None = node.args[0] if node.args else None
                    if dep_arg is None:
                        for kw in node.keywords:
                            if kw.arg == "dependency":
                                dep_arg = kw.value
                                break
                    if isinstance(dep_arg, ast.Lambda):
                        _add(
                            "AUTH",
                            "major",
                            "security",
                            "FastAPI Depends(lambda ...) bypasses proper dependency injection and OpenAPI security.",
                            rel_path,
                            lno,
                            "Replace Depends(lambda ...) with a named dependency or OAuth2PasswordBearer/HTTPBearer.",
                        )

                self.generic_visit(node)

        _FileVisitor().visit(tree)

    # 3. Inspect dependencies in requirements.txt (if present)
    req_txt_path = project_dir / "requirements.txt"
    if req_txt_path.is_file():
        _, dep_errors = validate_requirements_lines(
            req_txt_path.read_text(encoding="utf-8", errors="replace")
        )
        for dep_err in dep_errors:
            sev = "critical" if "disallowed package" in dep_err.lower() else "major"
            _add(
                "DEP",
                sev,
                "dependencies",
                f"Dependency issue in requirements.txt: {dep_err}",
                "requirements.txt",
                1,
                "Use safe pinned/named PyPI dependencies and replace disallowed packages.",
            )

    # 4. Inspect test suite quality when tests/ exists
    tests_dir = project_dir / "tests"
    if tests_dir.is_dir():
        vacuous_tests, _ = check_tests_vacuity(project_dir)
        for vac in vacuous_tests:
            _add(
                "TST",
                "major",
                "test_quality",
                f"Vacuous or assertion-free test '{vac.get('test')}': {vac.get('reason')}",
                str(vac.get("file", "tests/")),
                int(vac.get("line", 1) or 1),
                "Add substantive assertions verifying real behavior and outputs.",
            )

    return findings


def _normalize_finding_file_and_line(file_val: Any, line_val: Any) -> tuple[str | None, int | None]:
    """Normalize 'src/foo.py:37' or (file, line) into (clean_rel_path, int_line)."""
    clean_file = str(file_val).strip().replace("\\", "/").lstrip("./") if file_val else None
    parsed_line: int | None = None
    if isinstance(line_val, int) and not isinstance(line_val, bool):
        parsed_line = line_val if line_val >= 1 else None
    elif isinstance(line_val, str) and line_val.strip().isdigit():
        parsed_line = int(line_val.strip()) if int(line_val.strip()) >= 1 else None

    if clean_file and ":" in clean_file:
        head, tail = clean_file.rsplit(":", 1)
        if tail.isdigit():
            clean_file = head
            if parsed_line is None and int(tail) >= 1:
                parsed_line = int(tail)

    return (clean_file or None), parsed_line


def _parse_llm_review_findings(raw_text: str) -> tuple[list[ReviewFinding], list[str]]:
    """
    Parse structured ReviewReport JSON from LLM output.
    Rejects any LLM finding missing a valid file:line citation so all LLM findings cite file:line.
    Returns (valid_findings, dropped_uncited_descriptions).
    """
    is_valid_json, _, data = validate_json_string(raw_text)
    if not is_valid_json or not isinstance(data, dict):
        return [], []

    raw_findings = data.get("findings")
    if not isinstance(raw_findings, list):
        return [], []

    valid: list[ReviewFinding] = []
    dropped: list[str] = []
    counter = 1

    for item in raw_findings:
        if not isinstance(item, dict):
            continue
        desc = str(item.get("description") or item.get("message") or "").strip()
        if not desc:
            continue
        clean_file, parsed_line = _normalize_finding_file_and_line(
            item.get("file"), item.get("line")
        )
        if clean_file is None or parsed_line is None:
            # Try extracting file:line citation embedded in description (e.g. src/auth.py:37)
            match = re.search(r"([A-Za-z0-9_./\\-]+\.py):(\d+)", desc)
            if match:
                clean_file = clean_file or match.group(1).replace("\\", "/").lstrip("./")
                parsed_line = parsed_line or int(match.group(2))

        if not clean_file or not parsed_line or parsed_line < 1:
            dropped.append(desc)
            continue

        sev = str(item.get("severity", "minor")).strip().lower()
        if sev not in {"critical", "major", "minor", "info"}:
            sev = "minor"
        cat = str(item.get("category", "security")).strip() or "security"
        rec = item.get("recommendation")
        fid = str(item.get("id") or f"LLM-{counter:03d}")
        counter += 1
        valid.append(
            ReviewFinding(
                id=fid,
                severity=sev,
                category=cat,
                description=desc,
                file=clean_file,
                line=parsed_line,
                recommendation=str(rec) if rec else None,
            )
        )

    return valid, dropped


def _desc_keywords(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9_]+", text.lower()) if len(w) > 2}


def merge_and_deduplicate_findings(
    static_findings: list[ReviewFinding],
    llm_findings: list[ReviewFinding],
) -> list[ReviewFinding]:
    """
    Merge deterministic static findings with LLM review findings and deduplicate.
    Static findings take precedence when another finding cites the same file:line
    with the same category or overlapping description keywords.
    """
    merged: list[ReviewFinding] = []
    seen_ids: set[str] = set()

    def _is_duplicate(cand: ReviewFinding) -> bool:
        c_file, c_line = _normalize_finding_file_and_line(cand.file, cand.line)
        c_cat = cand.category.strip().lower()
        c_words = _desc_keywords(cand.description)
        for existing in merged:
            e_file, e_line = _normalize_finding_file_and_line(existing.file, existing.line)
            if c_file != e_file or c_line != e_line:
                continue
            if (
                c_cat == existing.category.strip().lower()
                and c_file is not None
                and c_line is not None
            ):
                # Same file:line and same severity/category or overlapping keywords
                e_words = _desc_keywords(existing.description)
                overlap = len(c_words & e_words)
                if (
                    cand.severity.lower() == existing.severity.lower()
                    or overlap >= 2
                    or not c_words
                ):
                    return True
            e_words = _desc_keywords(existing.description)
            if c_words and e_words:
                jaccard = len(c_words & e_words) / max(1, len(c_words | e_words))
                if jaccard >= 0.45:
                    return True
        return False

    for finding in list(static_findings) + list(llm_findings):
        norm_file, norm_line = _normalize_finding_file_and_line(finding.file, finding.line)
        normalized = ReviewFinding(
            id=finding.id,
            severity=finding.severity,
            category=finding.category,
            description=finding.description,
            file=norm_file if norm_file is not None else finding.file,
            line=norm_line if norm_line is not None else finding.line,
            recommendation=finding.recommendation,
        )
        if _is_duplicate(normalized):
            continue
        base_id = normalized.id or "REV"
        unique_id = base_id
        suffix = 2
        while unique_id in seen_ids:
            unique_id = f"{base_id}-{suffix}"
            suffix += 1
        seen_ids.add(unique_id)
        normalized.id = unique_id
        merged.append(normalized)

    return merged


def generate_review_markdown(report: ReviewReport) -> str:
    """Format ReviewReport into human-readable review.md document."""
    lines = [
        "# DevFactory Code Review Report",
        "",
        f"**Verdict**: `{report.verdict.upper()}`",
        f"**Total Findings**: {len(report.findings)}",
        "",
        "## Executive Summary",
        report.summary or "Comprehensive review of application source code and test architecture.",
        "",
        "## Findings Summary Table",
        "| ID | Severity | Category | File | Line | Description |",
        "|---|---|---|---|---|---|",
    ]

    if not report.findings:
        lines.append(
            "| - | NONE | - | - | - | Zero review violations detected. Code meets all quality standards. |"
        )
    else:
        for f in report.findings:
            f_line = str(f.line) if f.line else "-"
            f_file = f.file or "-"
            f_desc = f.description.replace("|", "/")
            lines.append(
                f"| {f.id} | **{f.severity.upper()}** | {f.category} | `{f_file}` | {f_line} | {f_desc} |"
            )

    lines.extend(["", "## Detailed Recommendations", ""])

    for f in report.findings:
        if f.recommendation:
            lines.append(f"### [{f.id}] {f.severity.upper()}: {f.description}")
            lines.append(f"- **Location**: `{f.file}:{f.line}`")
            lines.append(f"- **Recommendation**: {f.recommendation}")
            lines.append("")

    return "\n".join(lines)


def create_reviewer_agent(model: str = DEFAULT_MODEL) -> "ReviewerAgent":
    """Factory creating a read-only Code Reviewer Agent."""
    spec = AgentSpec(
        name="ReviewerAgent",
        system_prompt_path="devfactory/prompts/reviewer.md",
        allowed_tools=["read_file", "list_files", "search_files"],
        writable_dirs=[],  # Read-only! ArtifactStore writes artifacts
        model=model,
        max_iterations=12,
        expected_artifact_type="review",
    )
    return ReviewerAgent(spec)


class ReviewerAgent(BaseAgent):
    """
    Autonomous code review agent combining deterministic static analysis
    with an LLM read-only review pass citing file:line for every finding.
    """

    def run(self, ctx: Union[AgentContext, dict[str, Any]]) -> AgentOutcome:
        """
        Execute static analysis + optional LLM read-only review pass, merge & deduplicate,
        save review.json & review.md, and evaluate Gate G5.
        """
        if isinstance(ctx, dict):
            store = ctx.get("store") or ArtifactStore(run_id=ctx.get("run_id", "default_run"))
            context = AgentContext(
                run_id=ctx.get("run_id", "default_run"),
                task=ctx.get("task", ""),
                store=store,
                stage=ctx.get("stage", "review"),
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
        artifacts_dir = context.store.artifacts_dir

        if context.event_logger:
            context.event_logger.log(
                stage=context.stage,
                agent=self.spec.name,
                event_type="review_start",
                details={
                    "provider": resolve_provider_label(context.llm_client),
                    "model": self.spec.model,
                    "project_dir": str(project_dir),
                },
            )

        # 1. Deterministic static code analysis
        static_findings = perform_static_code_review(project_dir, artifacts_dir=artifacts_dir)

        # 2. LLM read-only review pass (when llm_client is provided)
        llm_findings: list[ReviewFinding] = []
        dropped_uncited: list[str] = []
        ran_llm = False
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_tokens = 0
        total_iterations = 1
        total_tool_calls = 0
        tool_calls_by_tool: dict[str, int] = {}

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

            src_files = [
                str(p.relative_to(project_dir)).replace("\\", "/")
                for p in _iter_src_py_files(project_dir / "src")
            ]
            test_files = [
                str(p.relative_to(project_dir)).replace("\\", "/")
                for p in _iter_src_py_files(project_dir / "tests")
            ]
            req_txt_file = project_dir / "requirements.txt"
            deps_summary = (
                req_txt_file.read_text(encoding="utf-8", errors="replace").strip()
                if req_txt_file.is_file()
                else ""
            )
            req_summary = ""
            req_data = _load_requirements_for_review(project_dir, artifacts_dir=artifacts_dir)
            if req_data:
                req_items = list(req_data.get("requirements", []) or [])
                req_ids_line = "; ".join(
                    f"{r.get('id', '')}: {r.get('title', '')}"
                    for r in req_items[:8]
                    if isinstance(r, dict)
                )
                req_summary = f"\nRequirements Summary: {req_data.get('summary', '')}"
                if req_ids_line:
                    req_summary += f"\nRequirements Coverage Targets: {req_ids_line}"

            manifest_summary = ""
            man_path = artifacts_dir / "manifest.json"
            if man_path.exists():
                try:
                    mdata = json.loads(man_path.read_text(encoding="utf-8"))
                    if isinstance(mdata, dict):
                        manifest_summary = (
                            f"\nDesign Manifest Modules: {mdata.get('modules', [])}"
                            f"\nDesign Manifest Files: {mdata.get('files', [])}"
                        )
                except Exception:
                    manifest_summary = ""

            deps_block = f"\nDependencies (requirements.txt):\n{deps_summary}" if deps_summary else ""
            tests_block = f"\nTest Files: {test_files}" if test_files else ""
            idea_header = f"Project Idea: {project_idea}\n" if project_idea else ""
            review_task = (
                f"{idea_header}"
                f"Perform a read-only correctness, security, maintainability, dependency, test-quality, and requirements-coverage review of src/ files: {src_files}."
                f"{tests_block}{deps_block}{req_summary}{manifest_summary}\n\n"
                f"Instructions:\n"
                f"1. Use ONLY read-only tools ('list_files', 'read_file', 'search_files') to inspect source files and tests.\n"
                f"2. Identify hardcoded secrets/env fallbacks, SQL f-strings, weak password hashing, missing route auth, "
                f"Depends(lambda ...), datetime.utcnow, bare except, correctness bugs, weak dependencies, and unimplemented requirements.\n"
                f"3. Every finding MUST cite a valid repository-relative 'file' and 1-based integer 'line' (file:line).\n"
                f"4. Return valid JSON matching ReviewReport (`verdict`, `summary`, `findings`)."
            )

            reviewer_inner = DevFactoryCodeMateAgent(
                system_prompt=system_prompt,
                config=agent_config,
                registry=scoped_registry,
                llm_client=context.llm_client,
                auto_approve=True,
            )
            res = reviewer_inner.run(review_task, max_iterations=self.spec.max_iterations)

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

            llm_findings, dropped_uncited = _parse_llm_review_findings(
                getattr(res, "final_response", "") or ""
            )

        # 3. Include any caller-injected simulated/extra findings and merge + deduplicate
        extra_list: list[ReviewFinding] = []
        for ef in context.state.get("extra_findings", []) or []:
            if isinstance(ef, dict):
                extra_list.append(ReviewFinding.from_dict(ef))
            elif isinstance(ef, ReviewFinding):
                extra_list.append(ef)

        merged_findings = merge_and_deduplicate_findings(static_findings, llm_findings + extra_list)

        # Determine verdict
        has_critical = any(f.severity.lower() == "critical" for f in merged_findings)
        has_major = any(f.severity.lower() == "major" for f in merged_findings)
        verdict = "fail" if has_critical else ("needs_revision" if has_major else "pass")

        crit_n = sum(1 for f in merged_findings if f.severity.lower() == "critical")
        maj_n = sum(1 for f in merged_findings if f.severity.lower() == "major")
        min_n = sum(1 for f in merged_findings if f.severity.lower() == "minor")

        summary = (
            f"Code review completed with verdict '{verdict.upper()}'. "
            f"Total findings: {len(merged_findings)} "
            f"({crit_n} critical, {maj_n} major, {min_n} minor)."
        )

        report = ReviewReport(
            verdict=verdict,
            summary=summary,
            findings=merged_findings,
        )

        # 4. Save artifacts: review.json and review.md
        context.store.save_json("review.json", report.to_dict())
        review_md = generate_review_markdown(report)
        context.store.save_markdown("review", review_md)

        # 5. Evaluate Gate G5
        g5: GateResult = evaluate_gate_g5(report)

        elapsed = (
            compute_honest_duration(start_time, total_tokens)
            if ran_llm
            else round(time.perf_counter() - start_time, 4)
        )

        if context.event_logger:
            context.event_logger.log(
                stage=context.stage,
                agent=self.spec.name,
                event_type="review_finish",
                details={
                    "verdict": verdict,
                    "findings_count": len(merged_findings),
                    "static_findings_count": len(static_findings),
                    "llm_findings_count": len(llm_findings),
                    "dropped_uncited_llm_findings": len(dropped_uncited),
                    "critical_count": crit_n,
                    "major_count": maj_n,
                    "minor_count": min_n,
                    "gate_g5_passed": g5.passed,
                    "llm_review_used": ran_llm,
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
            success=g5.passed,
            artifacts={
                "review_report": report.to_dict(),
                "review_markdown": review_md,
                "gate_g5": g5.to_dict(),
                "deterministic": not ran_llm,
                "static_findings_count": len(static_findings),
                "llm_findings_count": len(llm_findings),
                "dropped_uncited_llm_findings": dropped_uncited,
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
