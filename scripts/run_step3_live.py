"""
scripts/run_step3_live.py
=========================
Executes a live run of the Requirements Analyst and System Architect agents
using the live Groq client for the idea: "Build a library management REST API".

Saves artifacts into runs/run_library_api/artifacts/.
Prints the generated requirements.md, design.md, and manifest.json.

Flags:
  --reuse-existing   If set, skip running the agent when valid artifacts
                     already exist on disk. By default every run invokes
                     the agent freshly.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.llm_client import GroqClient
from config import load_config
from devfactory.agents.base import AgentContext
from devfactory.agents.design import create_design_agent
from devfactory.agents.requirements import create_requirements_agent
from devfactory.artifacts.store import ArtifactStore
from devfactory.artifacts.validators import validate_design_manifest, validate_requirements_doc
from devfactory.observability.events import EventLogger


def main():
    """Run Requirements Analyst and System Architect live agents."""
    reuse_existing = "--reuse-existing" in sys.argv

    print("=" * 80)
    print("DevFactory AI - Step 3 Live Execution: Requirements & Architect Agents")
    print("Idea: 'Build a library management REST API'")
    if reuse_existing:
        print("[INFO] --reuse-existing flag set: agents skipped when valid artifacts exist.")
    else:
        print("[INFO] Fresh run: agents always invoked (pass --reuse-existing to skip).")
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

    # Stage 1: Requirements Analyst Agent
    print("\n" + "#" * 70)
    print("STAGE 1: Requirements Analyst Agent Verification...")
    print("#" * 70)

    req_md_path = store.artifacts_dir / "requirements.md"
    req_json_path = store.artifacts_dir / "requirements.json"

    run_analyst = True
    if reuse_existing and req_md_path.exists() and req_json_path.exists():
        req_data = json.loads(req_json_path.read_text(encoding="utf-8"))
        is_valid, err = validate_requirements_doc(req_data)
        if is_valid:
            print(
                f"[Analyst] Reusing existing artifacts: {len(req_data.get('requirements', []))} requirements."
            )
            run_analyst = False
        else:
            print(f"[Analyst] Existing artifacts invalid ({err}). Re-running agent.")

    if run_analyst:
        analyst = create_requirements_agent()
        analyst_task = (
            "Product Idea: Build a library management REST API.\n\n"
            "Instructions:\n"
            "1. Produce 'artifacts/requirements.md' with product summary, assumptions, functional "
            "and non-functional requirements with testable acceptance criteria (Given/When/Then style).\n"
            "2. Produce 'artifacts/requirements.json' with requirement IDs formatted as R-001, R-002, etc., "
            "priorities (P0, P1, P2), assumptions, and at least one acceptance criterion per requirement.\n"
            "3. Output the final valid JSON document."
        )
        analyst_ctx = AgentContext(
            run_id=run_id,
            task=analyst_task,
            store=store,
            stage="requirements",
            event_logger=event_logger,
            config=cfg,
            llm_client=llm_client,
        )
        analyst_outcome = analyst.run(analyst_ctx)
        print(f"\n[Analyst Outcome] Success: {analyst_outcome.success}")
        print(
            f"[Analyst Outcome] Tokens: {analyst_outcome.tokens}, "
            f"Iterations: {analyst_outcome.iterations}, Duration: {analyst_outcome.duration}s"
        )
        if analyst_outcome.error:
            print(f"[Analyst Outcome] Error: {analyst_outcome.error}")

    print(f"requirements.md exists: {req_md_path.exists()}")
    print(f"requirements.json exists: {req_json_path.exists()}")

    # Stage 2: System Architect Agent
    print("\n" + "#" * 70)
    print("STAGE 2: Running System Architect Agent...")
    print("#" * 70)

    req_data = json.loads(req_json_path.read_text(encoding="utf-8"))
    all_req_ids = [
        r["id"]
        for r in req_data.get("requirements", []) + req_data.get("non_functional_requirements", [])
    ]

    design_md_path = store.artifacts_dir / "design.md"
    manifest_json_path = store.artifacts_dir / "manifest.json"

    run_architect = True
    if reuse_existing and design_md_path.exists() and manifest_json_path.exists():
        m_data = json.loads(manifest_json_path.read_text(encoding="utf-8"))
        is_m_valid, m_err = validate_design_manifest(m_data)
        if is_m_valid:
            print(
                f"[Architect] Reusing existing artifacts: {len(m_data.get('modules', []))} modules."
            )
            run_architect = False
        else:
            print(f"[Architect] Existing manifest invalid ({m_err}). Re-running agent.")

    if run_architect:
        architect = create_design_agent()
        architect_task = (
            "Task: Design the architecture for the Library Management REST API based on the requirements.\n\n"
            f"Requirements to implement ({len(all_req_ids)} total IDs): {', '.join(all_req_ids)}.\n\n"
            "Instructions:\n"
            "1. Call read_file('artifacts/requirements.json') once to review requirements.\n"
            "2. Choose a simple tested Python stack (standard library or Flask/FastAPI plus pytest).\n"
            "3. Call create_file to write 'artifacts/design.md' detailing technical design, modules, data models, and API endpoints.\n"
            "4. Call create_file to write 'artifacts/manifest.json' conforming strictly to DesignManifest schema:\n"
            "   - modules (list of module names)\n"
            "   - files (relative paths strictly inside src/ or tests/, no duplicate paths)\n"
            "   - endpoints (list of REST endpoints)\n"
            "   - data_models (list of model class signatures)\n"
            "   - requirement_map (mapping EVERY R-xxx requirement ID listed above to implementing modules/files)\n"
            "   - architecture_notes\n"
            "5. Conclude by outputting the final valid manifest.json."
        )
        architect_ctx = AgentContext(
            run_id=run_id,
            task=architect_task,
            store=store,
            stage="design",
            event_logger=event_logger,
            config=cfg,
            llm_client=llm_client,
        )
        architect_outcome = architect.run(architect_ctx)
        print(f"\n[Architect Outcome] Success: {architect_outcome.success}")
        print(
            f"[Architect Outcome] Tokens: {architect_outcome.tokens}, "
            f"Iterations: {architect_outcome.iterations}, Duration: {architect_outcome.duration}s"
        )
        if architect_outcome.error:
            print(f"[Architect Outcome] Error: {architect_outcome.error}")

    print(f"design.md exists: {design_md_path.exists()}")
    print(f"manifest.json exists: {manifest_json_path.exists()}")

    if manifest_json_path.exists():
        manifest_data = json.loads(manifest_json_path.read_text(encoding="utf-8"))
        is_m_valid, m_err = validate_design_manifest(manifest_data)
        print(f"manifest.json validation: is_valid={is_m_valid}, error={m_err}")

    print("\n" + "=" * 80)
    print("STEP 3 LIVE EXECUTION FINISHED - ARTIFACT CONTENTS")
    print("=" * 80)

    if req_md_path.exists():
        print("\n--- [ARTIFACT: requirements.md] ---")
        print(req_md_path.read_text(encoding="utf-8"))

    if design_md_path.exists():
        print("\n--- [ARTIFACT: design.md] ---")
        print(design_md_path.read_text(encoding="utf-8"))

    if manifest_json_path.exists():
        print("\n--- [ARTIFACT: manifest.json] ---")
        print(manifest_json_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
