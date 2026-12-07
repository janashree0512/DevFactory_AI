"""
CodeMate AI - Sandboxed File Management Tools
=============================================

This module provides file operations strictly confined to the sandboxed 'workspace/'
directory. It prevents path traversal vulnerabilities, rejects absolute paths outside
the workspace, enforces approval gates for destructive operations (overwrites and deletes),
and returns structured tool response dictionaries.

Security Model:
- Path Jail: All operations resolve paths against Config.workspace_dir.
- Traversal Guard: Prevents directory escapes such as '../../'.
- Absolute Path Rejection: Disallows absolute filesystem paths.
- Confirmation Guard: Overwriting or deleting existing files requires explicit approval.
"""

import ast
from pathlib import Path
from typing import Any

from config import Config, load_config


def _normalize_python_content(filename: str, content: str) -> str:
    """
    Unescape double-escaped literal newlines (e.g. '\\n') in single-line Python
    content emitted by tool calls only when raw content fails AST parsing and
    the unescaped version parses cleanly.
    """
    if not filename.strip().lower().endswith(".py"):
        return content
    if "\n" in content or "\\n" not in content:
        return content
    try:
        ast.parse(content)
        return content
    except SyntaxError:
        pass

    candidate = content.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "\t")
    try:
        ast.parse(candidate)
        return candidate
    except SyntaxError:
        pass

    candidate_quotes = candidate.replace('\\"', '"').replace("\\'", "'")
    try:
        ast.parse(candidate_quotes)
        return candidate_quotes
    except SyntaxError:
        return candidate


def resolve_safe_path(target_path: str, workspace_dir: Path) -> Path:
    """
    Resolve and validate that target_path is relative and resides strictly inside workspace_dir.

    Raises:
        PermissionError: If target_path is absolute or resolves outside workspace_dir.
        ValueError: If target_path is empty.
    """
    if not isinstance(target_path, str) or not target_path.strip():
        raise ValueError("File path cannot be empty.")
    if "\x00" in target_path:
        raise ValueError("File path contains invalid null byte.")

    clean_target = Path(target_path.strip())
    resolved_workspace = workspace_dir.resolve()

    # Reject absolute paths upfront
    if clean_target.is_absolute():
        raise PermissionError(
            f"Security rejection: Absolute path '{target_path}' is forbidden. "
            "All paths must be relative to the sandboxed workspace."
        )

    resolved_target = (resolved_workspace / clean_target).resolve()

    # Enforce directory jail: resolved_target must be relative to resolved_workspace
    try:
        resolved_target.relative_to(resolved_workspace)
    except ValueError as exc:
        raise PermissionError(
            f"Path traversal detected: Path '{target_path}' resolves outside "
            f"sandboxed workspace '{resolved_workspace}'."
        ) from exc

    return resolved_target


def create_file(
    filename: str,
    content: str,
    overwrite: bool = False,
    approved: bool = False,
    config: Config | None = None,
) -> dict[str, Any]:
    """
    Create a text file in the sandboxed workspace.

    Args:
        filename: Relative path of the file to create inside workspace.
        content: Text content to write.
        overwrite: Set to True if intending to replace an existing file.
        approved: User approval flag required when overwrite=True on an existing file.
        config: Optional configuration instance (defaults to load_config()).

    Returns:
        Structured response dictionary.
    """
    cfg = config or load_config(strict_api_key=False)
    try:
        if not isinstance(content, str):
            return {
                "success": False,
                "filename": str(filename),
                "error": "Invalid 'content' argument: expected a UTF-8 string.",
            }
        if "\x00" in content:
            return {
                "success": False,
                "filename": str(filename),
                "error": "Invalid 'content' argument: contains null byte.",
            }
        target = resolve_safe_path(filename, cfg.workspace_dir)
        if target == cfg.workspace_dir.resolve() or (target.exists() and target.is_dir()):
            return {
                "success": False,
                "filename": filename,
                "error": f"Path '{filename}' resolves to a directory, not a file.",
            }

        # Check if file already exists
        if target.exists():
            if not overwrite:
                return {
                    "success": False,
                    "filename": filename,
                    "error": (
                        f"File '{filename}' already exists. "
                        "Set overwrite=True and obtain user approval to replace it."
                    ),
                    "approval_required": False,
                }
            if cfg.require_user_approval and not approved:
                return {
                    "success": False,
                    "filename": filename,
                    "error": f"Overwriting existing file '{filename}' requires explicit user approval.",
                    "approval_required": True,
                }
        else:
            if cfg.require_user_approval and not approved:
                return {
                    "success": False,
                    "filename": filename,
                    "error": f"Creating file '{filename}' requires explicit user approval.",
                    "approval_required": True,
                }

        # Ensure parent directories exist
        target.parent.mkdir(parents=True, exist_ok=True)

        content = _normalize_python_content(filename, content)

        # Write file contents explicitly with UTF-8 encoding and verify written byte length
        with open(target, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
        bytes_written = len(content.encode("utf-8"))
        actual_size = target.stat().st_size
        if actual_size != bytes_written:
            return {
                "success": False,
                "filename": filename,
                "error": (
                    f"Write verification mismatch for '{filename}': "
                    f"expected {bytes_written} bytes, wrote {actual_size} bytes."
                ),
            }

        return {
            "success": True,
            "filename": filename,
            "bytes_written": bytes_written,
            "message": f"File '{filename}' created successfully ({bytes_written} bytes).",
        }

    except (PermissionError, ValueError) as err:
        return {"success": False, "filename": filename, "error": str(err)}
    except OSError as err:
        return {"success": False, "filename": filename, "error": f"OS error writing file: {err}"}


def append_file(
    filename: str,
    content: str,
    approved: bool = False,
    config: Config | None = None,
) -> dict[str, Any]:
    """
    Safely append a chunk of text to an existing workspace file using UTF-8 encoding.
    Intended for bounded multi-chunk code generation so large modules avoid oversized JSON payloads.
    """
    cfg = config or load_config(strict_api_key=False)
    try:
        if not isinstance(content, str) or not content.strip():
            return {
                "success": False,
                "filename": str(filename),
                "error": "Invalid 'content' argument: append_file requires a non-empty string.",
            }
        if "\x00" in content:
            return {
                "success": False,
                "filename": str(filename),
                "error": "Invalid 'content' argument: contains null byte.",
            }
        target = resolve_safe_path(filename, cfg.workspace_dir)
        if not target.exists():
            return {
                "success": False,
                "filename": filename,
                "error": f"Cannot append to '{filename}': file does not exist. Call create_file first.",
            }
        if target.is_dir():
            return {
                "success": False,
                "filename": filename,
                "error": f"Path '{filename}' is a directory, not a file.",
            }
        if cfg.require_user_approval and not approved:
            return {
                "success": False,
                "filename": filename,
                "error": f"Appending to existing file '{filename}' requires explicit user approval.",
                "approval_required": True,
            }

        existing = target.read_text(encoding="utf-8")
        chunk = _normalize_python_content(filename, content)
        separator = "\n" if existing and not existing.endswith("\n") and not chunk.startswith("\n") else ""
        updated = f"{existing}{separator}{chunk}"
        with open(target, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(updated)
        expected_total = len(updated.encode("utf-8"))
        actual_total = target.stat().st_size
        if actual_total != expected_total:
            return {
                "success": False,
                "filename": filename,
                "error": (
                    f"Append verification mismatch for '{filename}': "
                    f"expected {expected_total} bytes, wrote {actual_total} bytes."
                ),
            }
        chunk_bytes = len(chunk.encode("utf-8"))
        return {
            "success": True,
            "filename": filename,
            "bytes_written": chunk_bytes,
            "total_bytes": actual_total,
            "message": f"Appended {chunk_bytes} bytes to '{filename}' ({actual_total} bytes total).",
        }
    except (PermissionError, ValueError) as err:
        return {"success": False, "filename": filename, "error": str(err)}
    except OSError as err:
        return {"success": False, "filename": filename, "error": f"OS error appending file: {err}"}


def read_file(
    filename: str,
    line_start: int | None = None,
    line_end: int | None = None,
    config: Config | None = None,
) -> dict[str, Any]:
    """
    Read the contents of a text file inside the sandboxed workspace.

    Args:
        filename: Relative path of the file inside workspace.
        line_start: Optional 1-based start line number to slice.
        line_end: Optional 1-based end line number (inclusive) to slice.
        config: Optional configuration instance.

    Returns:
        Structured response dictionary containing content and metadata.
    """
    cfg = config or load_config(strict_api_key=False)
    try:
        target = resolve_safe_path(filename, cfg.workspace_dir)

        if not target.exists():
            return {
                "success": False,
                "filename": filename,
                "error": f"File not found: '{filename}'",
            }

        if target.is_dir():
            return {
                "success": False,
                "filename": filename,
                "error": f"Path '{filename}' is a directory, not a readable file.",
            }

        content = target.read_text(encoding="utf-8")
        lines = content.splitlines()
        total_lines = len(lines)

        if line_start is not None or line_end is not None:
            s_idx = max(0, line_start - 1) if line_start is not None and line_start > 0 else 0
            e_idx = (
                min(total_lines, line_end) if line_end is not None and line_end > 0 else total_lines
            )
            lines = lines[s_idx:e_idx]
            content = "\n".join(lines)

        return {
            "success": True,
            "filename": filename,
            "content": content,
            "line_count": len(lines),
            "total_lines": total_lines,
            "size_bytes": len(content.encode("utf-8")),
        }

    except (PermissionError, ValueError) as err:
        return {"success": False, "filename": filename, "error": str(err)}
    except OSError as err:
        return {"success": False, "filename": filename, "error": f"OS error reading file: {err}"}


def list_files(directory: str = "", config: Config | None = None) -> dict[str, Any]:
    """
    List files and directories inside the sandboxed workspace.

    Args:
        directory: Relative subfolder inside workspace (empty string for root).
        config: Optional configuration instance.

    Returns:
        Structured response dictionary with list of entries.
    """
    cfg = config or load_config(strict_api_key=False)
    try:
        target_dir = resolve_safe_path(directory if directory else ".", cfg.workspace_dir)

        if not target_dir.exists():
            return {
                "success": False,
                "directory": directory,
                "error": f"Directory not found: '{directory}'",
            }

        if not target_dir.is_dir():
            return {
                "success": False,
                "directory": directory,
                "error": f"Path '{directory}' is a file, not a directory.",
            }

        entries = []
        for item in sorted(target_dir.iterdir()):
            rel_item = item.relative_to(cfg.workspace_dir.resolve())
            is_file = item.is_file()
            size = item.stat().st_size if is_file else 0

            entries.append(
                {
                    "name": item.name,
                    "path": str(rel_item).replace("\\", "/"),
                    "is_dir": item.is_dir(),
                    "size_bytes": size,
                }
            )

        return {
            "success": True,
            "directory": directory,
            "total_items": len(entries),
            "entries": entries,
        }

    except (PermissionError, ValueError) as err:
        return {"success": False, "directory": directory, "error": str(err)}
    except OSError as err:
        return {"success": False, "directory": directory, "error": f"OS error listing files: {err}"}


def delete_file(
    filename: str, approved: bool = False, config: Config | None = None
) -> dict[str, Any]:
    """
    Delete a file from the sandboxed workspace with mandatory user approval.

    Args:
        filename: Relative path of the file inside workspace.
        approved: Explicit user approval flag. If False, deletion is blocked.
        config: Optional configuration instance.

    Returns:
        Structured response dictionary.
    """
    cfg = config or load_config(strict_api_key=False)
    try:
        target = resolve_safe_path(filename, cfg.workspace_dir)

        if not target.exists():
            return {
                "success": False,
                "filename": filename,
                "error": f"Cannot delete nonexistent file: '{filename}'",
            }

        if target.is_dir():
            return {
                "success": False,
                "filename": filename,
                "error": f"Cannot delete directory '{filename}' using delete_file.",
            }

        # Enforce human-in-the-loop approval gate
        if not approved:
            return {
                "success": False,
                "filename": filename,
                "error": f"Deleting '{filename}' is a destructive action and requires explicit user approval.",
                "approval_required": True,
            }

        target.unlink()

        return {
            "success": True,
            "filename": filename,
            "message": f"File '{filename}' successfully deleted.",
        }

    except (PermissionError, ValueError) as err:
        return {"success": False, "filename": filename, "error": str(err)}
    except OSError as err:
        return {"success": False, "filename": filename, "error": f"OS error deleting file: {err}"}


def edit_file(
    filename: str,
    old_text: str,
    new_text: str,
    approved: bool = False,
    config: Config | None = None,
) -> dict[str, Any]:
    """
    Replace exactly one occurrence of old_text with new_text in a workspace file.

    Args:
        filename: Relative path of the file in workspace.
        old_text: The exact text snippet to replace.
        new_text: The replacement text snippet.
        approved: User approval flag required when require_user_approval is enabled.
        config: Optional configuration instance.

    Returns:
        Structured response dictionary.
    """
    cfg = config or load_config(strict_api_key=False)
    try:
        target = resolve_safe_path(filename, cfg.workspace_dir)

        if not target.exists():
            return {
                "success": False,
                "filename": filename,
                "error": f"File not found: '{filename}'",
            }

        if target.is_dir():
            return {
                "success": False,
                "filename": filename,
                "error": f"Path '{filename}' is a directory, not a file.",
            }

        if not old_text:
            return {"success": False, "filename": filename, "error": "old_text cannot be empty."}

        # Enforce approval gate if configured
        if cfg.require_user_approval and not approved:
            return {
                "success": False,
                "filename": filename,
                "error": f"Editing '{filename}' modifies workspace code and requires explicit user approval.",
                "approval_required": True,
            }

        content = target.read_text(encoding="utf-8")
        occurrences = content.count(old_text)

        if occurrences == 0:
            return {
                "success": False,
                "filename": filename,
                "error": f"old_text not found in '{filename}'. Ensure the exact snippet matches.",
            }

        if occurrences > 1:
            return {
                "success": False,
                "filename": filename,
                "error": (
                    f"old_text found {occurrences} times in '{filename}'. "
                    "edit_file requires exactly one match. Provide more surrounding context."
                ),
            }

        updated_content = content.replace(old_text, new_text, 1)
        target.write_text(updated_content, encoding="utf-8")

        return {
            "success": True,
            "filename": filename,
            "occurrences_replaced": 1,
            "message": f"Successfully updated '{filename}'.",
        }

    except (PermissionError, ValueError) as err:
        return {"success": False, "filename": filename, "error": str(err)}
    except OSError as err:
        return {"success": False, "filename": filename, "error": f"OS error editing file: {err}"}


def search_files(pattern: str, directory: str = "", config: Config | None = None) -> dict[str, Any]:
    """
    Grep-like search for a text pattern across workspace files.

    Args:
        pattern: Substring or text pattern to search for.
        directory: Relative subfolder inside workspace to search within (default: entire workspace).
        config: Optional configuration instance.

    Returns:
        Structured response dictionary with list of matches (capped at 50).
    """
    cfg = config or load_config(strict_api_key=False)
    try:
        if not pattern:
            return {
                "success": False,
                "pattern": pattern,
                "error": "Search pattern cannot be empty.",
            }

        target_dir = resolve_safe_path(directory if directory else ".", cfg.workspace_dir)

        if not target_dir.exists():
            return {
                "success": False,
                "directory": directory,
                "error": f"Directory not found: '{directory}'",
            }

        if not target_dir.is_dir():
            return {
                "success": False,
                "directory": directory,
                "error": f"Path '{directory}' is a file, not a directory.",
            }

        matches = []
        resolved_workspace = cfg.workspace_dir.resolve()
        max_matches = 50

        # Recursively search all files under target_dir
        for file_path in sorted(target_dir.rglob("*")):
            if not file_path.is_file():
                continue

            rel_path = file_path.relative_to(resolved_workspace).as_posix()

            try:
                content = file_path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue

            for line_no, line in enumerate(content.splitlines(), start=1):
                if pattern in line:
                    matches.append({"filename": rel_path, "line_number": line_no, "line": line})
                    if len(matches) >= max_matches:
                        break
            if len(matches) >= max_matches:
                break

        return {
            "success": True,
            "pattern": pattern,
            "total_matches": len(matches),
            "capped": len(matches) >= max_matches,
            "matches": matches,
        }

    except (PermissionError, ValueError) as err:
        return {"success": False, "pattern": pattern, "error": str(err)}
    except OSError as err:
        return {"success": False, "pattern": pattern, "error": f"OS error searching files: {err}"}
