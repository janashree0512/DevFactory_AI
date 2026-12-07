"""
CodeMate AI - Central Tool Registry Module (tools/tool_registry.py)
===================================================================

Centralized registry for managing, validating, inspecting, and dispatching
all agent tools.

Key Responsibilities:
- Central Registration: Store tool functions, metadata, and signatures.
- Groq Schema Generation: Automatically convert tools into standard OpenAI/Groq
  tool-calling JSON schemas with property types and required fields.
- Argument Validation: Inspect incoming arguments against function signatures,
  detect missing required parameters, and catch type mismatches before invocation.
- Safe Dispatching: Catch runtime errors and return structured response dictionaries.
"""

import inspect
import types
import typing
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from config import Config
from tools.execution_tool import execute_python, run_shell, run_tests
from tools.file_tools import (
    append_file,
    create_file,
    delete_file,
    edit_file,
    list_files,
    read_file,
    search_files,
)


@dataclass
class ToolDefinition:
    """Stores metadata, signature, and callable handler for a registered tool."""

    name: str
    description: str
    func: Callable[..., Dict[str, Any]]
    signature: inspect.Signature


class ToolRegistry:
    """
    Central repository for registering, validating, introspecting, and dispatching agent tools.
    """

    def __init__(self):
        self._tools: Dict[str, ToolDefinition] = {}

    def register(self, name: str, description: str, func: Callable[..., Dict[str, Any]]) -> None:
        """
        Register a tool callable with a unique name and description.

        Args:
            name: Unique identifier for the tool.
            description: Human-readable purpose of the tool (exposed to the LLM).
            func: Python callable executing the tool logic.
        """
        if not name or not name.strip():
            raise ValueError("Tool name cannot be empty.")
        if not callable(func):
            raise TypeError(f"Tool handler for '{name}' must be callable.")

        clean_name = name.strip()
        sig = inspect.signature(func)
        self._tools[clean_name] = ToolDefinition(
            name=clean_name, description=description.strip(), func=func, signature=sig
        )

    def get_tool(self, name: str) -> Optional[ToolDefinition]:
        """Retrieve tool metadata by name, or None if not found."""
        return self._tools.get(name)

    def list_tools(self) -> List[Dict[str, Any]]:
        """Return a summary of all registered tools and their accepted parameters."""
        tool_list = []
        for name, tool_def in self._tools.items():
            params = [
                param_name
                for param_name in tool_def.signature.parameters.keys()
                if param_name != "config"
            ]
            tool_list.append(
                {"name": name, "description": tool_def.description, "parameters": params}
            )
        return tool_list

    def get_groq_schemas(self) -> List[Dict[str, Any]]:
        """
        Generate standard JSON function-calling schemas compatible with Groq models.
        """
        schemas: List[Dict[str, Any]] = []
        for name, tool_def in self._tools.items():
            properties: Dict[str, Any] = {}
            required: List[str] = []

            for param_name, param in tool_def.signature.parameters.items():
                if param_name in {"config", "approved"}:
                    continue

                ann = self._unwrap_optional_annotation(param.annotation)
                origin = typing.get_origin(ann)

                if ann is int:
                    prop = {"type": "integer", "description": f"Parameter: {param_name}"}
                elif ann is bool:
                    prop = {"type": "boolean", "description": f"Parameter: {param_name}"}
                elif ann is float:
                    prop = {"type": "number", "description": f"Parameter: {param_name}"}
                elif ann is list or origin in (list, typing.List, typing.Sequence):
                    args = typing.get_args(ann)
                    item_type = "string"
                    if args and args[0] is int:
                        item_type = "integer"
                    elif args and args[0] is bool:
                        item_type = "boolean"
                    elif args and args[0] is float:
                        item_type = "number"
                    prop = {
                        "type": "array",
                        "items": {"type": item_type},
                        "description": f"Parameter: {param_name}",
                    }
                else:
                    prop = {"type": "string", "description": f"Parameter: {param_name}"}

                properties[param_name] = prop
                if param.default is inspect.Parameter.empty:
                    required.append(param_name)

            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": tool_def.description,
                        "parameters": {
                            "type": "object",
                            "properties": properties,
                            "required": required,
                        },
                    },
                }
            )
        return schemas

    @staticmethod
    def _unwrap_optional_annotation(ann: Any) -> Any:
        """Return underlying annotation if Optional[T] / T | None, else ann."""
        origin = typing.get_origin(ann)
        is_union = origin is typing.Union or isinstance(ann, types.UnionType)
        if is_union:
            non_none = [a for a in typing.get_args(ann) if a is not type(None)]
            if len(non_none) == 1:
                return non_none[0]
        return ann

    @staticmethod
    def _allows_none(param: inspect.Parameter) -> bool:
        """True if parameter defaults to None or has Optional / Union[..., None] annotation."""
        if param.default is None:
            return True
        ann = param.annotation
        origin = typing.get_origin(ann)
        if origin is typing.Union or isinstance(ann, types.UnionType):
            return type(None) in typing.get_args(ann)
        return False

    def validate_arguments(self, tool_def: ToolDefinition, kwargs: Dict[str, Any]) -> Optional[str]:
        """
        Validate incoming arguments against the tool's signature and parameter types.
        Returns an error string if validation fails, or None if valid.
        """
        sig = tool_def.signature
        # Check for missing required arguments
        for param_name, param in sig.parameters.items():
            if param_name == "config":
                continue
            if param.default is inspect.Parameter.empty and param_name not in kwargs:
                return f"Missing required argument '{param_name}' for tool '{tool_def.name}'."

        # Check for unexpected arguments
        accepted_params = set(sig.parameters.keys())
        for arg_name in kwargs.keys():
            if arg_name not in accepted_params:
                return f"Unexpected argument '{arg_name}' passed to tool '{tool_def.name}'."

        # Check types and non-empty string constraints for provided arguments
        for arg_name, arg_val in kwargs.items():
            if arg_name == "config" or arg_name not in sig.parameters:
                continue
            param = sig.parameters[arg_name]
            if arg_val is None:
                if self._allows_none(param):
                    continue
                return f"Argument '{arg_name}' for tool '{tool_def.name}' cannot be None."

            expected = self._unwrap_optional_annotation(param.annotation)
            origin = typing.get_origin(expected)
            if expected is str:
                if not isinstance(arg_val, str):
                    return (
                        f"Argument '{arg_name}' for tool '{tool_def.name}' must be a string, "
                        f"got {type(arg_val).__name__}."
                    )
                if arg_name in {"filename", "command", "pattern"} and not arg_val.strip():
                    return f"Argument '{arg_name}' for tool '{tool_def.name}' cannot be empty."
            elif expected is bool:
                if not isinstance(arg_val, bool):
                    return (
                        f"Argument '{arg_name}' for tool '{tool_def.name}' must be a boolean, "
                        f"got {type(arg_val).__name__}."
                    )
            elif expected is int:
                if not isinstance(arg_val, int) or isinstance(arg_val, bool):
                    return (
                        f"Argument '{arg_name}' for tool '{tool_def.name}' must be an integer, "
                        f"got {type(arg_val).__name__}."
                    )
            elif expected is float:
                if not isinstance(arg_val, (int, float)) or isinstance(arg_val, bool):
                    return (
                        f"Argument '{arg_name}' for tool '{tool_def.name}' must be a number, "
                        f"got {type(arg_val).__name__}."
                    )
            elif expected is list or origin in (list, typing.List, typing.Sequence):
                if not isinstance(arg_val, list):
                    return (
                        f"Argument '{arg_name}' for tool '{tool_def.name}' must be a list, "
                        f"got {type(arg_val).__name__}."
                    )

        return None

    def dispatch(self, tool_name: str, **kwargs: Any) -> Dict[str, Any]:
        """
        Safely validate and execute a tool by name with keyword arguments.

        Returns:
            Structured dictionary with execution result or explicit error message.
        """
        tool_def = self.get_tool(tool_name)
        if not tool_def:
            available = list(self._tools.keys())
            return {
                "success": False,
                "tool_name": tool_name,
                "error": f"Tool '{tool_name}' not found. Available tools: {available}",
            }

        # Validate arguments before execution
        val_error = self.validate_arguments(tool_def, kwargs)
        if val_error:
            return {
                "success": False,
                "tool_name": tool_name,
                "error": f"Invalid arguments supplied for tool '{tool_name}': {val_error}",
            }

        try:
            # Execute the tool callable
            result = tool_def.func(**kwargs)
            return result
        except TypeError as err:
            return {
                "success": False,
                "tool_name": tool_name,
                "error": f"Argument type error in tool '{tool_name}': {err}",
            }
        except Exception as err:
            return {
                "success": False,
                "tool_name": tool_name,
                "error": f"Unexpected error while executing tool '{tool_name}': {err}",
            }


# Global store for standalone / fallback plan when not running under CodeMateAgent instance
_STANDALONE_PLAN: List[str] = []


def update_plan(steps: List[str]) -> Dict[str, Any]:
    """Fallback plan update when called outside an active agent session."""
    global _STANDALONE_PLAN
    if not isinstance(steps, list):
        return {"success": False, "error": "steps must be a list of strings."}
    _STANDALONE_PLAN = [str(s).strip() for s in steps if str(s).strip()]
    return {
        "success": True,
        "message": f"Plan updated with {len(_STANDALONE_PLAN)} steps.",
        "plan": list(_STANDALONE_PLAN),
    }


def show_plan() -> Dict[str, Any]:
    """Fallback plan view when called outside an active agent session."""
    return {"success": True, "plan": list(_STANDALONE_PLAN), "total_steps": len(_STANDALONE_PLAN)}


def create_default_registry(config: Optional[Config] = None) -> ToolRegistry:
    """
    Factory function initializing the default registry pre-loaded with
    CodeMate AI tools:
    - create_file, read_file, edit_file, delete_file, list_files, search_files
    - execute_python, run_shell, run_tests
    - update_plan, show_plan
    """
    registry = ToolRegistry()

    # Bind config to tools if provided
    def _create_file(
        filename: str, content: str, overwrite: bool = False, approved: bool = False
    ) -> Dict[str, Any]:
        return create_file(
            filename=filename,
            content=content,
            overwrite=overwrite,
            approved=approved,
            config=config,
        )

    def _append_file(
        filename: str, content: str, approved: bool = False
    ) -> Dict[str, Any]:
        return append_file(
            filename=filename,
            content=content,
            approved=approved,
            config=config,
        )

    def _read_file(filename: str) -> Dict[str, Any]:
        return read_file(filename=filename, config=config)

    def _edit_file(
        filename: str, old_text: str, new_text: str, approved: bool = False
    ) -> Dict[str, Any]:
        return edit_file(
            filename=filename,
            old_text=old_text,
            new_text=new_text,
            approved=approved,
            config=config,
        )

    def _list_files(directory: str = "") -> Dict[str, Any]:
        return list_files(directory=directory, config=config)

    def _delete_file(filename: str, approved: bool = False) -> Dict[str, Any]:
        return delete_file(filename=filename, approved=approved, config=config)

    def _search_files(pattern: str, directory: str = "") -> Dict[str, Any]:
        return search_files(pattern=pattern, directory=directory, config=config)

    def _execute_python(
        filename: str, approved: bool = False, timeout: Optional[int] = None
    ) -> Dict[str, Any]:
        return execute_python(filename=filename, approved=approved, timeout=timeout, config=config)

    def _run_shell(
        command: str, approved: bool = False, timeout: Optional[int] = None
    ) -> Dict[str, Any]:
        return run_shell(command=command, approved=approved, timeout=timeout, config=config)

    def _run_tests(
        path: str = "", approved: bool = False, timeout: Optional[int] = None
    ) -> Dict[str, Any]:
        return run_tests(path=path, approved=approved, timeout=timeout, config=config)

    registry.register(
        name="create_file",
        description="Create a new text file inside the sandboxed workspace. Requires approved=True if overwrite=True on an existing file.",
        func=_create_file,
    )
    registry.register(
        name="append_file",
        description="Append a chunk of code or text to an existing workspace file (use with create_file for large modules).",
        func=_append_file,
    )
    registry.register(
        name="read_file",
        description="Read the text content of a file located within the sandboxed workspace.",
        func=_read_file,
    )
    registry.register(
        name="edit_file",
        description="Replace exactly one occurrence of old_text with new_text in a workspace file. Preferred over rewriting whole files.",
        func=_edit_file,
    )
    registry.register(
        name="list_files",
        description="List files and subfolders located inside the sandboxed workspace.",
        func=_list_files,
    )
    registry.register(
        name="search_files",
        description="Grep-like text pattern search across files in the workspace. Returns filename, line number, and line content.",
        func=_search_files,
    )
    registry.register(
        name="delete_file",
        description="Delete a file from the sandboxed workspace. Mandatory approval required (approved=True).",
        func=_delete_file,
    )
    registry.register(
        name="execute_python",
        description="Execute a Python script located within the sandboxed workspace with strict timeout and sanitized environment. Mandatory approval required (approved=True).",
        func=_execute_python,
    )
    registry.register(
        name="run_shell",
        description="Run an allowlisted command (pytest, python, pip install, ls, cat) in the workspace sandbox without shell=True. Approval required (approved=True).",
        func=_run_shell,
    )
    registry.register(
        name="run_tests",
        description="Run pytest inside the sandboxed workspace and return a compact pass/fail summary plus failing test names. Approval required (approved=True).",
        func=_run_tests,
    )
    registry.register(
        name="update_plan",
        description="Store or update a numbered step-by-step task plan. Call this first for multi-step tasks.",
        func=update_plan,
    )
    registry.register(
        name="show_plan", description="View the current numbered task plan.", func=show_plan
    )

    return registry
