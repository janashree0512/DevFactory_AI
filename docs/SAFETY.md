# Safety Model & Known Limits

## 1. Threat Model

DevFactory AI and CodeMate AI are **local autonomous agents** that read and write files on the host machine, execute Python code in subprocesses, and call an external LLM API. The principal threats are:

| Threat | Category | Mitigated? |
|:-------|:---------|:-----------|
| Path traversal (read/write outside workspace) | Filesystem | ✅ Yes — `resolve_safe_path()` |
| Model-injected malicious commands | Prompt injection | ✅ Partial — AST scan + shell allowlist |
| Credential leakage in logs/reports | Secret exposure | ✅ Yes — `redact_secrets()` |
| Infinite loop or resource exhaustion | Resource abuse | ✅ Yes — iteration budget + subprocess timeout |
| Overwriting arbitrary files | Destructive write | ✅ Yes — `require_user_approval` gate + model trust boundary |
| Agent writing outside its assigned directory | Privilege escalation | ✅ Yes — `writable_dirs` enforcement in `BaseAgent` |
| Dependency confusion (pip install) | Supply chain | ✅ Partial — `run_shell` only permits plain package names; no VCS or index overrides |

## 2. Controls in Detail

### 2.1 Workspace Jail

All file tool operations call `resolve_safe_path(target, workspace_dir)` before any I/O.

```python
resolved_target.relative_to(resolved_workspace)   # raises ValueError → PermissionError
```

**Bypass path**: An attacker would need to place a symlink inside `workspace_dir` pointing outside it. This is **not** defended against at the Python level; filesystem-level sandboxing (e.g., Docker) is recommended for untrusted inputs.

### 2.2 Approval Gate

`require_user_approval=True` causes `create_file` and `edit_file` to block destructive operations unless `approved=True`. This flag is **always set by the agent controller**, never read from model-supplied arguments:

```python
# agent/agent.py
args["approved"] = self._auto_approve or self._approval_callback(name, args)
```

### 2.3 AST Security Scanner

Before executing any Python file, the execution tool walks the AST:

```python
for node in ast.walk(tree):
    if isinstance(node, ast.Call):
        if func_name in DANGEROUS_CALLS:
            raise SecurityError(...)
```

**Known gaps**:
- Dynamic attribute access (`getattr(builtins, 'eval')`) is not caught.
- Code loaded from strings (`compile(src, ...)`) with safe literals may still be unsafe at runtime.
- Base64-encoded payloads are not decoded and checked.

### 2.4 Shell Allowlist

`run_shell` matches the command against `ALLOWED_SHELL_COMMANDS`:

```
py_compile -c <file>
pip install <package>      (plain name only, no --index-url or VCS prefixes)
ruff check <path>
pytest <path>
```

Anything not matching raises `PermissionError`. The regex anchors the command at start-of-string.

### 2.5 Secret Redaction

The `redact_secrets()` function is applied to all log messages and to the full text of `RUN_REPORT.md` before writing to disk. The pattern covers:
- Groq API keys: `gsk_[A-Za-z0-9]{10,}` → `gsk_...xxxx`
- Bearer tokens: `Bearer\s+[A-Za-z0-9\-_]{20,}` → `Bearer ...xxxx`

API keys are never read into agent conversation history (the `Config` object holds the key; it is passed to the Groq SDK constructor once, never serialized).

## 3. Known Limits (Honest)

1. **No network isolation** — The agent runs in-process and can make arbitrary network calls via `requests`, `urllib`, etc., if the model writes and executes such code. The AST scan does not block network imports.

2. **Symlink escape** — `resolve_safe_path()` follows symlinks during resolution. A symlink inside `workspace/` pointing to `/etc/passwd` would be treated as a valid target after resolution (Python's `Path.resolve()` follows symlinks). Deploy inside a container for untrusted workloads.

3. **Subprocess environment** — Child processes inherit the parent's environment variables, including `GROQ_API_KEY`. Code executed in a subprocess could read and exfiltrate this key. Consider clearing the environment for subprocess calls in high-security contexts.

4. **AST scan bypasses** — See §2.3 above. The scan is a heuristic, not a formal verifier.

5. **Model trust** — All decisions (which file to edit, what code to write) are made by the LLM. A compromised or misbehaving model endpoint can cause undesirable outputs. The quality gates and approval system mitigate but do not eliminate this.

6. **No authentication on the Streamlit dashboard** — The dashboard runs on `localhost` with no login. It should not be exposed on a public network.

## 4. Reporting Security Issues

See [SECURITY.md](../SECURITY.md).
