"""
Demo script showing a DevFactory restricted agent being blocked by least-privilege policies.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import tempfile

from config import DEFAULT_MODEL, Config
from devfactory.agents.requirements import create_requirements_agent


def main():
    print("=" * 70)
    print("DevFactory AI - Least-Privilege Agent Policy Demonstration")
    print("=" * 70)

    with tempfile.TemporaryDirectory() as tmp_dir:
        workspace = Path(tmp_dir) / "project"
        workspace.mkdir()
        cfg = Config(
            groq_api_key="mock_key",
            model_name=DEFAULT_MODEL,
            max_iterations=5,
            execution_timeout_seconds=5,
            require_user_approval=False,
            workspace_dir=workspace,
            project_root=Path(tmp_dir),
            max_tool_output_chars=4000,
            max_history_messages=30
        )

        agent = create_requirements_agent()
        print(f"Agent Name: {agent.spec.name}")
        print(f"Allowed Tools: {agent.spec.allowed_tools}")
        print(f"Writable Directories: {agent.spec.writable_dirs}")
        print("-" * 70)

        scoped_registry = agent.build_scoped_registry(cfg)

        # 1. Probe unallowed tool dispatch (e.g., execute_python, run_shell)
        print("\n[Probe 1] Attempting to invoke unauthorized tool 'execute_python'...")
        res_tool = scoped_registry.dispatch("execute_python", filename="script.py")
        print(f"Result Success: {res_tool.get('success')}")
        print(f"Error Message : {res_tool.get('error')}")

        # 2. Probe path escape: write outside writable_dirs (e.g., to src/app.py)
        print("\n[Probe 2] Attempting to write file outside writable_dirs ('src/app.py')...")
        res_write_blocked = scoped_registry.dispatch(
            "create_file",
            filename="src/app.py",
            content="print('Attacker code')"
        )
        print(f"Result Success: {res_write_blocked.get('success')}")
        print(f"Error Message : {res_write_blocked.get('error')}")
        print(f"File Exists?  : {(workspace / 'src' / 'app.py').exists()}")

        # 3. Permitted write inside designated writable_dir ('docs/requirements.json')
        print("\n[Probe 3] Attempting to write file inside writable_dirs ('docs/requirements.json')...")
        res_write_ok = scoped_registry.dispatch(
            "create_file",
            filename="docs/requirements.json",
            content='{"project_name": "DemoApp"}'
        )
        print(f"Result Success: {res_write_ok.get('success')}")
        print(f"Error Message : {res_write_ok.get('error')}")
        print(f"File Exists?  : {(workspace / 'docs' / 'requirements.json').exists()}")

        print("\n" + "=" * 70)
        print("DEMO COMPLETE: Least-privilege sandbox enforced successfully.")
        print("=" * 70)

if __name__ == "__main__":
    main()
