"""
scripts/run_step4_live.py
=========================
Executes a live run of the Developer Agent on the Library Management REST API design
from Step 3 (runs/run_library_api/).
Implements files in dependency order, compiles each, and evaluates Gate G3.

Flags:
  --reuse-existing   If set, pass reuse_existing=True to DeveloperAgent so it
                     skips files that already exist and pass compilation.
                     By default every run re-generates all source files.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.llm_client import GroqClient
from config import load_config
from devfactory.agents.base import AgentContext
from devfactory.agents.coding import create_developer_agent
from devfactory.artifacts.store import ArtifactStore
from devfactory.observability.events import EventLogger
from devfactory.orchestrator.gates import evaluate_gate_g3


def print_tree(directory: Path, prefix: str = "") -> None:
    """Print directory tree visualization."""
    entries = sorted(list(directory.iterdir()), key=lambda p: (not p.is_dir(), p.name))
    for i, path in enumerate(entries):
        is_last = i == len(entries) - 1
        connector = "└── " if is_last else "├── "
        print(f"{prefix}{connector}{path.name}")
        if path.is_dir() and path.name != "__pycache__":
            extension = "    " if is_last else "│   "
            print_tree(path, prefix + extension)


def main() -> None:
    """Run the Developer Agent on manifest.json."""
    reuse_existing = "--reuse-existing" in sys.argv
    print("=" * 80)
    print("DevFactory AI - Step 4 Live Execution: Developer Agent")
    print("Target: Library Management REST API (runs/run_library_api)")
    if reuse_existing:
        print("[INFO] --reuse-existing: existing compiled files will be reused.")
    else:
        print("[INFO] Fresh run: all source files will be regenerated.")
    print("=" * 80)

    cfg = load_config(strict_api_key=True)
    masked_key = (
        cfg.groq_api_key[:7] + "..." + cfg.groq_api_key[-4:]
        if len(cfg.groq_api_key) > 11
        else "gsk_...xxxx"
    )
    print(f"Loaded config: Model={cfg.model_name}, API Key={masked_key}")

    run_id = "run_library_api"
    store = ArtifactStore(run_id=run_id)
    event_logger = EventLogger(run_id=run_id)
    llm_client = GroqClient(config=cfg)

    developer = create_developer_agent()
    ctx = AgentContext(
        run_id=run_id,
        task="Implement all source files from manifest.json",
        store=store,
        stage="development",
        event_logger=event_logger,
        config=cfg,
        llm_client=llm_client,
        state={"reuse_existing": reuse_existing},
    )

    print("\nStarting file-by-file implementation...")
    outcome = developer.run(ctx)

    print("\n" + "=" * 80)
    print("DEVELOPER AGENT EXECUTION SUMMARY")
    print("=" * 80)
    print(f"Overall Success: {outcome.success}")
    print(f"Total Tokens: {outcome.tokens}")
    print(f"Total Iterations: {outcome.iterations}")
    print(f"Correction Attempts: {outcome.correction_attempts}")
    print(f"Duration: {outcome.duration}s")
    if outcome.error:
        print(f"Error / Gate Warning: {outcome.error}")

    print("\n--- Per-File Metrics ---")
    for fpath, metrics in outcome.per_file_metrics.items():
        print(
            f"  {fpath}: verified={metrics.get('verified')}, iters={metrics.get('iterations')}, tokens={metrics.get('tokens')}"
        )

    print("\n--- Generated Project Tree (runs/run_library_api/project/src) ---")
    project_src = store.project_dir / "src"
    if project_src.exists():
        print_tree(project_src)
    else:
        print("src/ directory not found.")

    print("\n--- Gate G3 Evaluation Result ---")
    g3 = outcome.artifacts.get("gate_g3") or evaluate_gate_g3(store.project_dir).to_dict()
    print(f"Gate Name: {g3.get('name')}")
    print(f"Gate Passed: {g3.get('passed')}")
    print(f"Gate Message:\n{g3.get('message')}")
    print(f"Gate Details: {g3.get('details')}")


if __name__ == "__main__":
    main()
