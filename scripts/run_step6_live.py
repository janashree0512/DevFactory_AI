"""
scripts/run_step6_live.py
=========================
Executes a live run of Reviewer Agent and Documenter Agent on the Library Management REST API:
1. Reviewer performs static security & maintainability review on src/.
2. Generates review.json and review.md artifacts, and evaluates Gate G5.
3. Documenter authors README.md and docs/ARCHITECTURE.md, and evaluates Gate G6.
4. Displays review.md and the generated README.md.
"""

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import load_config
from devfactory.agents.base import AgentContext
from devfactory.agents.documenter import create_documenter_agent
from devfactory.agents.review import create_reviewer_agent
from devfactory.artifacts.store import ArtifactStore
from devfactory.observability.events import EventLogger


def main():
    print("=" * 80)
    print("DevFactory AI - Step 6 Live Execution: Reviewer and Documenter Agents")
    print("Target: Library Management REST API (runs/run_library_api)")
    print("=" * 80)

    base_cfg = load_config(strict_api_key=False)
    run_id = "run_library_api"
    store = ArtifactStore(run_id=run_id)
    event_logger = EventLogger(run_id=run_id)

    cfg = replace(
        base_cfg,
        workspace_dir=store.project_dir,
        require_user_approval=False
    )

    ctx = AgentContext(
        run_id=run_id,
        task="Review codebase and generate documentation",
        store=store,
        stage="review",
        event_logger=event_logger,
        config=cfg
    )

    # 1. Execute Reviewer Agent
    print("\n--- STEP 1: Code Reviewer Agent Execution ---")
    reviewer = create_reviewer_agent()
    review_outcome = reviewer.run(ctx)

    print(f"Review Success: {review_outcome.success}")
    print(f"Review Artifacts Generated: {list(review_outcome.artifacts.keys())}")
    g5 = review_outcome.artifacts.get("gate_g5", {})
    print(f"Gate G5 Passed: {g5.get('passed')}")
    print(f"Gate G5 Message: {g5.get('message')}")
    print(f"Gate G5 Details: {g5.get('details')}")

    # 2. Execute Documenter Agent
    print("\n--- STEP 2: Documenter Agent Execution ---")
    documenter = create_documenter_agent()
    doc_ctx = replace(ctx, stage="documentation")
    doc_outcome = documenter.run(doc_ctx)

    print(f"Documenter Success: {doc_outcome.success}")
    print(f"Documenter Artifacts: {list(doc_outcome.artifacts.keys())}")
    g6 = doc_outcome.artifacts.get("gate_g6", {})
    print(f"Gate G6 Passed: {g6.get('passed')}")
    print(f"Gate G6 Message: {g6.get('message')}")
    print(f"Gate G6 Details: {g6.get('details')}")

    # 3. Display review.md
    print("\n" + "=" * 80)
    print("REVIEW.MD ARTIFACT (runs/run_library_api/review.md)")
    print("=" * 80)
    review_md_path = store.artifacts_dir / "review.md"
    if review_md_path.exists():
        print(review_md_path.read_text(encoding="utf-8"))
    else:
        print(review_outcome.artifacts.get("review_markdown", "No review markdown generated."))

    # 4. Display generated README.md
    print("\n" + "=" * 80)
    print("GENERATED README.MD (runs/run_library_api/project/README.md)")
    print("=" * 80)
    readme_path = store.project_dir / "README.md"
    if readme_path.exists():
        print(readme_path.read_text(encoding="utf-8"))
    else:
        print("README.md not found.")

    # 5. Display generated docs/ARCHITECTURE.md
    print("\n" + "=" * 80)
    print("GENERATED DOCS/ARCHITECTURE.MD (runs/run_library_api/project/docs/ARCHITECTURE.md)")
    print("=" * 80)
    arch_path = store.project_dir / "docs" / "ARCHITECTURE.md"
    if arch_path.exists():
        print(arch_path.read_text(encoding="utf-8"))
    else:
        print("docs/ARCHITECTURE.md not found.")


if __name__ == "__main__":
    main()
