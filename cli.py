"""
CodeMate AI - Interactive Terminal CLI (cli.py)
================================================
A direct terminal chat loop for CodeMate AI reusing CodeMateAgent.

Features:
- Commands: /help, /clear, /files, /quit, /plan
- Displays execution steps, active plan, tool calls, and results in the terminal.
- Human-in-the-Loop approval: When approval is needed, prompts "Approve <tool> <args>? [y/n]"
- Reuses CodeMateAgent without duplicating logic.
"""

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from agent.agent import AgentResult, CodeMateAgent, ToolExecutionRecord
from config import Config, ConfigurationError, load_config
from tools.tool_registry import create_default_registry


def print_banner():
    print("=" * 65)
    print("           CodeMate AI - Autonomous Coding Assistant (CLI)")
    print("=" * 65)
    print(" Type your programming task or use one of the commands below:")
    print("   /help   - Show this help message")
    print("   /files  - List current files in the sandboxed workspace")
    print("   /clear  - Clear screen")
    print("   /quit   - Exit CodeMate AI")
    print("=" * 65)


def list_workspace_files(config: Config):
    print(f"\n[Workspace Files: {config.workspace_dir}]")
    if not config.workspace_dir.exists():
        print("  (Workspace directory does not exist)")
        return
    files = list(config.workspace_dir.glob("**/*"))
    if not files:
        print("  (Workspace is empty)")
        return
    for f in sorted(files):
        if f.is_file():
            rel = f.relative_to(config.workspace_dir)
            size = f.stat().st_size
            print(f"  - {rel.as_posix():<35} ({size} bytes)")
    print()


class CLIApprovalAgent(CodeMateAgent):
    """
    Subclass of CodeMateAgent that intercepts tools requiring approval
    and prompts the user interactively in the terminal.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.approval_callback is None:
            self.approval_callback = self._prompt_user_approval

    def _prompt_user_approval(self, tool_name: str, args: Dict[str, Any]) -> bool:
        tool_def = self.registry.get_tool(tool_name)
        if (
            self.config.require_user_approval
            and tool_def
            and "approved" in tool_def.signature.parameters
        ):
            if not self.auto_approve:
                print("\n[APPROVAL REQUIRED]")
                print(f"  Tool: {tool_name}")
                print(f"  Arguments: {json.dumps(args, indent=2)}")
                try:
                    ans = input("  Approve this action? [y/N]: ").strip().lower()
                    return ans in ("y", "yes")
                except (EOFError, KeyboardInterrupt):
                    print("\n  [Aborted by user]")
                    return False
            return True
        return True

    def _execute_tool_call(self, tool_call, iteration: int) -> ToolExecutionRecord:
        record = super()._execute_tool_call(tool_call, iteration)
        # Print step progress to terminal
        status_tag = "[OK]" if record.success else "[FAILED]"
        print(f"  -> {status_tag} {record.tool_name}")
        if not record.success and "error" in record.result:
            print(f"     Error: {record.result['error']}")
        return record


def run_cli():
    # Load configuration
    try:
        config = load_config(strict_api_key=False)
    except ConfigurationError as exc:
        print(f"Error loading configuration: {exc}")
        sys.exit(1)

    print_banner()

    # Inform user about API key status with specific diagnostics
    target_env = config.project_root / ".env"
    if not target_env.exists():
        print(f"\n[CONFIG ERROR] .env not found at {target_env.resolve()}\n")
    elif not config.groq_api_key or config.groq_api_key == "your_groq_api_key_here":
        print("\n[CONFIG ERROR] GROQ_API_KEY is empty or still the placeholder in .env\n")
    elif not config.groq_api_key.startswith("gsk_"):
        masked = (
            f"{config.groq_api_key[:4]}...{config.groq_api_key[-4:]}"
            if len(config.groq_api_key) > 8
            else "[INVALID]"
        )
        print(
            f"\n[CONFIG WARNING] Key should start with gsk_ (check for a copy/paste mistake; found {masked})\n"
        )
    else:
        masked = f"{config.groq_api_key[:4]}...{config.groq_api_key[-4:]}"
        print(f"\n[CONFIG OK] GROQ_API_KEY configured ({masked})\n")

    registry = create_default_registry(config=config)
    # By default, auto_approve matches require_user_approval
    agent = CLIApprovalAgent(
        config=config, registry=registry, auto_approve=not config.require_user_approval
    )

    while True:
        try:
            user_input = input("\nCodeMate> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        cmd = user_input.lower()
        if cmd in ("/quit", "/exit", "exit", "quit"):
            print("Goodbye!")
            break
        elif cmd == "/help":
            print_banner()
            continue
        elif cmd == "/files":
            list_workspace_files(config)
            continue
        elif cmd == "/clear":
            os.system("cls" if os.name == "nt" else "clear")
            print_banner()
            continue

        # Run agent on task
        print(f"\n[Running Agent on Task with model '{config.model_name}']: {user_input}")
        print("-" * 65)

        try:
            result: AgentResult = agent.run(task=user_input)

            print("-" * 65)
            print("\n[Execution Summary]")
            print(f"  Status: {'SUCCESS' if result.success else 'FAILED'}")
            print(f"  Model: {config.model_name}")
            print(f"  Iterations: {result.iterations} / {result.max_iterations}")
            print(f"  Termination Reason: {result.termination_reason}")
            print(f"  Correction Attempts: {result.correction_attempts}")
            print(f"  Total Tokens: {result.total_tokens}")

            if result.plan:
                print("\n  Task Plan:")
                for i, step in enumerate(result.plan, 1):
                    print(f"    {i}. {step}")

            print(f"\n[Final Response]:\n{result.final_response}\n")

        except Exception as err:
            print(f"\n[Error executing task]: {err}")


if __name__ == "__main__":
    run_cli()
