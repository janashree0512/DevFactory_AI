"""
scripts/run_step7_live.py
=========================
Executes a live run of the full FactoryPipeline on the Library Management REST API idea:
1. Runs all 7 canonical stages across the SDLC state machine.
2. Evaluates Quality Gates G1 through G6.
3. Builds end-to-end Traceability Matrix (traceability.json & traceability.md).
4. Persists state.json.
5. Displays final state.json and the traceability table.

Flags:
  --resume       Resume from the last completed stage (uses existing artifacts in runs/run_library_api).
                 By default a NEW timestamped run folder is created each time.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from devfactory.artifacts.store import ArtifactStore
from devfactory.orchestrator import FactoryPipeline, PipelineConfig, build_traceability_matrix


def main() -> None:
    """Execute full FactoryPipeline live or resume an existing run."""
    resume = "--resume" in sys.argv

    print("=" * 80)
    print("DevFactory AI - Step 7 Live Execution: Full Pipeline Orchestrator")
    print("Idea: 'Build a library management REST API'")
    if resume:
        print("[INFO] --resume: continuing from last completed stage in runs/run_library_api.")
        run_id = "run_library_api"
    else:
        run_id = f"run_library_api_{int(time.time())}"
        print(f"[INFO] Fresh run: new run folder 'runs/{run_id}'.")
    print("=" * 80)

    idea = "Build a library management REST API"
    store = ArtifactStore(run_id=run_id)

    p_cfg = PipelineConfig(
        idea=idea,
        run_id=run_id,
        resume=resume,
        approve_stages=True,
        interactive=False,
        global_max_tokens=500000,
        min_test_coverage=70.0,
    )

    pipeline = FactoryPipeline(config=p_cfg, store=store)

    print("\nStarting factory pipeline execution across SDLC stages...")
    final_state = pipeline.run()

    print("\n" + "=" * 80)
    print("PIPELINE EXECUTION SUMMARY")
    print("=" * 80)
    print(f"Run ID: {final_state.run_id}")
    print(f"Overall Status: {final_state.status}")
    print(f"Total Tokens: {final_state.total_tokens}")
    print(f"Total Iterations: {final_state.total_iterations}")
    print(f"Total Duration: {final_state.total_duration}s")
    if final_state.stop_reason:
        print(f"Stop Reason: {final_state.stop_reason}")

    _, md_table = build_traceability_matrix(store)

    print("\n" + "=" * 80)
    print(f"FINAL STATE.JSON (runs/{run_id}/state.json)")
    print("=" * 80)
    state_file = store.run_dir / "state.json"
    if state_file.exists():
        print(state_file.read_text(encoding="utf-8"))
    else:
        print("state.json not found.")

    print("\n" + "=" * 80)
    print(f"TRACEABILITY MATRIX (runs/{run_id}/traceability.md)")
    print("=" * 80)
    print(md_table)


if __name__ == "__main__":
    main()
