"""
factory.py - DevFactory AI Command-Line Interface
=================================================

CLI entrypoint for running the DevFactory SDLC multi-agent pipeline,
listing execution history, and generating comprehensive run reports.

Commands:
    python factory.py run "idea" [--approve-stages] [--model M] [--max-tokens N] [--resume RUN_ID]
    python factory.py list [--base-dir runs]
    python factory.py report RUN_ID [--base-dir runs]
    python factory.py test-groq [--model M]
"""

import argparse
import json
import os
import sys
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any

from config import (
    DEFAULT_MODEL,
    STAGE_MODEL_ROUTING,
    SUPPORTED_MODELS,
    ConfigurationError,
    get_stage_model_map,
    load_config,
    parse_stage_model_overrides,
)
from devfactory.artifacts.store import ArtifactStore
from devfactory.observability.cost_estimator import estimate_run_token_range, evaluate_quota_warning
from devfactory.observability.metrics import collect_run_metrics, save_run_metrics
from devfactory.observability.redaction import redact_secrets
from devfactory.observability.report import generate_run_report
from devfactory.orchestrator.pipeline import FactoryPipeline, PipelineConfig
from devfactory.orchestrator.state import STAGES

# ---------------------------------------------------------------------------
# ANSI Terminal Colors
# ---------------------------------------------------------------------------


class TermColor:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN = "\033[96m"
    WHITE = "\033[97m"

    @classmethod
    def enabled(cls) -> bool:
        """Check if terminal supports colors (enabled on Windows 10+ and standard tty)."""
        if os.name == "nt":
            # Enable Windows virtual terminal processing
            try:
                import ctypes

                kernel32 = ctypes.windll.kernel32
                kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 7)
                return True
            except Exception:
                pass
        return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()

    @classmethod
    def c(cls, text: str, color: str) -> str:
        if cls.enabled():
            return f"{color}{text}{cls.RESET}"
        return text


# Stage titles and agent mappings derived directly from canonical STAGES constant
_STAGE_TITLES_AGENTS = {
    "requirements": ("Requirements", "RequirementsAgent"),
    "design": ("Architecture & Design", "DesignAgent"),
    "development": ("Development", "DeveloperAgent"),
    "testing": ("Testing", "TesterAgent"),
    "debugging": ("Debugging Loop", "DebuggerAgent"),
    "review": ("Code Review", "ReviewerAgent"),
    "documentation": ("Documentation", "DocumenterAgent"),
}
STAGE_DISPLAY_META = {
    stg: (f"{idx}/{len(STAGES)}", _STAGE_TITLES_AGENTS[stg][0], _STAGE_TITLES_AGENTS[stg][1])
    for idx, stg in enumerate(STAGES, start=1)
}


# ---------------------------------------------------------------------------
# Subcommand Handlers
# ---------------------------------------------------------------------------


def handle_list_command(base_dir: str | None = None) -> int:
    """List all previous and active DevFactory runs with colored status indicators."""
    runs_dir = Path(base_dir) if base_dir else Path("runs")
    if not runs_dir.exists():
        print(TermColor.c("No runs directory found.", TermColor.YELLOW))
        return 0

    run_dirs = [d for d in runs_dir.iterdir() if d.is_dir() and (d / "state.json").exists()]
    if not run_dirs:
        print(TermColor.c("No runs found in runs/ directory.", TermColor.YELLOW))
        return 0

    run_dirs.sort(key=lambda d: (d / "state.json").stat().st_mtime, reverse=True)

    print()
    print(
        TermColor.c(
            "==========================================================================================",
            TermColor.CYAN,
        )
    )
    print(TermColor.c(" DevFactory AI - Execution Run History", TermColor.BOLD + TermColor.CYAN))
    print(
        TermColor.c(
            "==========================================================================================",
            TermColor.CYAN,
        )
    )
    print(
        f"{'STATUS':<14} {'RUN ID':<26} {'STAGE':<18} {'TOKENS':<10} {'TIME':<8} {'PRODUCT IDEA'}"
    )
    print("-" * 90)

    for rdir in run_dirs:
        state_file = rdir / "state.json"
        try:
            with open(state_file, encoding="utf-8") as f:
                sdata = json.load(f)
        except Exception:
            continue

        run_id = sdata.get("run_id", rdir.name)
        status_raw = sdata.get("status", "unknown").upper()
        stage_raw = sdata.get("current_stage", "completed")
        tokens = sdata.get("total_tokens", 0)
        dur = float(sdata.get("total_duration", 0.0))
        idea = sdata.get("idea", "")
        idea_snippet = (idea[:30] + "...") if len(idea) > 33 else idea

        if status_raw == "COMPLETED":
            status_badge = TermColor.c("[✓ COMPLETED]", TermColor.GREEN)
        elif status_raw in {"FAILED", "STOPPED_BUDGET"}:
            status_badge = TermColor.c("[✗ FAILED]", TermColor.RED)
        elif status_raw == "STOPPED_APPROVAL":
            status_badge = TermColor.c("[⏸ PAUSED]", TermColor.YELLOW)
        else:
            status_badge = TermColor.c(f"[{status_raw}]", TermColor.YELLOW)

        tokens_str = f"{tokens:,}" if tokens else "-"
        dur_str = f"{dur:.1f}s"

        print(
            f"{status_badge:<23} {run_id:<26} {stage_raw:<18} {tokens_str:<10} {dur_str:<8} {idea_snippet}"
        )

    print("-" * 90)
    print(
        f"Total: {len(run_dirs)} run(s) found. Use 'python factory.py report <RUN_ID>' to view a report.\n"
    )
    return 0


def handle_report_command(run_id: str, base_dir: str | None = None) -> int:
    """Generate and display the RUN_REPORT.md for a given run."""
    run_path = (Path(base_dir) if base_dir else Path("runs")) / run_id
    if not run_path.exists():
        print(
            TermColor.c(f"Error: Run directory not found: {run_path}", TermColor.RED),
            file=sys.stderr,
        )
        return 1

    print(TermColor.c(f"Generating run report for '{run_id}'...", TermColor.CYAN))
    store = ArtifactStore(run_id=run_id, base_dir=Path(base_dir) if base_dir else Path("runs"))
    metrics = collect_run_metrics(run_id=run_id, store=store)
    save_run_metrics(metrics, store=store)
    report_md = generate_run_report(run_id=run_id, store=store)

    report_path = run_path / "RUN_REPORT.md"
    print(
        TermColor.c(
            f"\nReport successfully generated at: {report_path.resolve()}\n", TermColor.GREEN
        )
    )
    print(TermColor.c("=" * 80, TermColor.CYAN))
    print(report_md)
    print(TermColor.c("=" * 80, TermColor.CYAN))
    return 0


def handle_run_command(
    idea: str,
    run_id: str | None = None,
    approve_stages: bool = False,
    model: str | None = None,
    max_tokens: int = 500000,
    resume: str | None = None,
    interactive: bool = False,
    base_dir: str | None = None,
    stage_models: dict[str, str] | str | None = None,
    use_stage_routing: bool | None = None,
) -> int:
    """Execute the multi-agent pipeline for a product idea with colored stage output."""
    runs_root = Path(base_dir) if base_dir else Path("runs")
    base_cfg = load_config(strict_api_key=False)

    parsed_overrides = (
        parse_stage_model_overrides(stage_models)
        if isinstance(stage_models, str)
        else dict(stage_models or {})
    )
    if use_stage_routing is not None:
        routing_enabled = use_stage_routing
    elif model is not None:
        routing_enabled = False
    else:
        routing_enabled = True

    effective_model = model or base_cfg.model_name or DEFAULT_MODEL
    resolved_stage_map = get_stage_model_map(
        default_model=effective_model,
        stage_overrides=parsed_overrides,
        use_stage_routing=routing_enabled,
    )
    estimate = estimate_run_token_range(
        stage_routing_enabled=routing_enabled,
        stage_models=resolved_stage_map,
    )

    # Validate Groq API key upfront on live CLI runs or whenever a non-empty/invalid key is configured
    # (preserving offline unit tests that patch FactoryPipeline under PYTEST_CURRENT_TEST with no key).
    if base_cfg.groq_api_key or "PYTEST_CURRENT_TEST" not in os.environ:
        try:
            base_cfg.validate_api_key()
        except ConfigurationError as exc:
            print(
                TermColor.c(f"Configuration error: {redact_secrets(str(exc))}", TermColor.RED),
                file=sys.stderr,
            )
            return 1

    if resume:
        target_run_id = resume
        is_resuming = True
        saved_state_file = runs_root / target_run_id / "state.json"
        if not idea and saved_state_file.is_file():
            try:
                saved_state = json.loads(saved_state_file.read_text(encoding="utf-8"))
                if isinstance(saved_state, dict) and isinstance(saved_state.get("idea"), str):
                    idea = saved_state["idea"]
            except Exception:
                pass
    else:
        # Always generate a NEW unique timestamped run folder -- never reuse an existing one.
        is_resuming = False
        slug = "".join(c if c.isalnum() else "_" for c in idea.lower()[:24]).strip("_") or "project"
        ts = int(time.time())
        if run_id:
            base = run_id.rstrip("_")
            target_run_id = f"{base}_{ts}"
        else:
            target_run_id = f"run_{slug}_{ts}"
        # Guarantee uniqueness even across back-to-back runs within the same second
        if (runs_root / target_run_id).exists():
            target_run_id = f"{target_run_id}_{uuid.uuid4().hex[:6]}"

    # Print executive launch header
    print()
    print(
        TermColor.c(
            "======================================================================", TermColor.CYAN
        )
    )
    print(
        TermColor.c(
            " DevFactory AI - Multi-Agent Software Factory Execution",
            TermColor.BOLD + TermColor.CYAN,
        )
    )
    print(
        TermColor.c(
            "======================================================================", TermColor.CYAN
        )
    )
    print(f" {TermColor.c('Run ID:', TermColor.BOLD)}      {target_run_id}")
    if idea:
        print(f" {TermColor.c('Product Idea:', TermColor.BOLD)} {idea}")
    if routing_enabled or parsed_overrides:
        small_stgs = [s for s in STAGES if resolved_stage_map.get(s) != effective_model]
        print(
            f" {TermColor.c('Model:', TermColor.BOLD)}        {effective_model} (stage routing active; small: {', '.join(small_stgs) or 'none'})"
        )
    else:
        print(f" {TermColor.c('Model:', TermColor.BOLD)}        {effective_model}")
    if estimate.get("has_benchmark"):
        print(
            f" {TermColor.c('Est. Tokens:', TermColor.BOLD)}  ~{estimate['low']:,}–{estimate['high']:,} "
            f"(benchmark: {estimate['benchmark_tokens']:,})"
        )
    print(f" {TermColor.c('Token Budget:', TermColor.BOLD)} {max_tokens:,}")
    print(
        f" {TermColor.c('Approvals:', TermColor.BOLD)}   {'Enabled (--approve-stages)' if approve_stages else 'Disabled (Autonomous)'}"
    )
    print(f" {TermColor.c('Reuse Existing:', TermColor.BOLD)} Disabled (fresh generation)")
    print(f" {TermColor.c('Provider:', TermColor.BOLD)}     Groq (live)")
    print(
        f" {TermColor.c('Mode:', TermColor.BOLD)}        {TermColor.c('LIVE AGENT RUN (no mock mode)', TermColor.GREEN)}"
    )
    print(
        TermColor.c(
            "----------------------------------------------------------------------", TermColor.CYAN
        )
    )
    print()

    store = ArtifactStore(run_id=target_run_id, base_dir=runs_root)
    app_cfg = replace(base_cfg, model_name=effective_model, stage_models=resolved_stage_map)
    from agent.llm_client import GroqClient

    live_llm = GroqClient(app_cfg)
    if app_cfg.groq_api_key and not str(app_cfg.groq_api_key).startswith("mock"):
        quota_headers = live_llm.fetch_rate_limit_headers(effective_model)
        quota_warn = evaluate_quota_warning(estimate, quota_headers)
        if quota_warn:
            print(f"  {TermColor.c('⚠️  ' + quota_warn, TermColor.YELLOW)}\n")

    # Live progress reporter callback
    def live_stage_callback(stage_name: str, event_action: str, details: dict[str, Any]):
        num, title, agent = STAGE_DISPLAY_META.get(stage_name, ("-", stage_name.title(), "Agent"))
        prefix = f"[{num}] {TermColor.c(title, TermColor.BOLD)} ({agent})"

        if event_action == "start":
            prov = details.get("provider", "groq")
            mdl = details.get("model", effective_model)
            print(
                f"  {TermColor.c('⏳', TermColor.YELLOW)} {prefix} [{prov}: {mdl}] ... {TermColor.c('RUNNING', TermColor.YELLOW)}"
            )
        elif event_action == "completed":
            dur = details.get("duration", 0.0)
            toks = details.get("tokens", 0)
            invoked = details.get("agent_invoked", True)
            gate = details.get("gate_name") or "Gate"
            msg = details.get("gate_message", "")
            msg_snip = f" — {msg[:60]}" if msg else ""
            if not invoked:
                status_str = TermColor.c("DETERMINISTIC", TermColor.CYAN)
            else:
                status_str = TermColor.c("PASSED", TermColor.GREEN)
            print(
                f"  {TermColor.c('✓', TermColor.GREEN)} {prefix} ... {status_str} ({gate}, {toks:,} tokens, {dur:.2f}s){msg_snip}"
            )
        elif event_action == "skipped":
            print(
                f"  {TermColor.c('↷', TermColor.BLUE)} {prefix} ... {TermColor.c('SKIPPED (0 defects)', TermColor.BLUE)}"
            )
        elif event_action == "reused":
            print(
                f"  {TermColor.c('↻', TermColor.BLUE)} {prefix} ... {TermColor.c('REUSED (--resume)', TermColor.BLUE)}"
            )
        elif event_action == "failed":
            err = details.get("error", "Gate evaluation failed")
            print(
                f"  {TermColor.c('✗', TermColor.RED)} {prefix} ... {TermColor.c('FAILED', TermColor.RED)}: {err}"
            )
        elif event_action == "stopped_budget":
            reason = details.get("reason", "Budget exceeded")
            print(
                f"  {TermColor.c('⏸', TermColor.YELLOW)} {prefix} ... {TermColor.c('STOPPED (BUDGET)', TermColor.YELLOW)}: {reason}"
            )
        elif event_action == "paused_quota":
            reason = details.get("error", "Daily token quota exceeded")
            print(
                f"  {TermColor.c('⏸', TermColor.YELLOW)} {prefix} ... {TermColor.c('PAUSED (DAILY QUOTA)', TermColor.YELLOW)}: {reason}"
            )
        elif event_action == "fallback_model_attempt":
            fm = details.get("from_model", "")
            tm = details.get("to_model", "")
            print(
                f"  {TermColor.c('🔄', TermColor.YELLOW)} {prefix} ... {TermColor.c(f'FALLBACK ({fm} -> {tm})', TermColor.YELLOW)}"
            )

    config = PipelineConfig(
        idea=idea,
        run_id=target_run_id,
        resume=is_resuming,
        approve_stages=approve_stages,
        interactive=interactive,
        global_max_tokens=max_tokens,
        reuse_existing=False,
        model_name=effective_model,
        use_stage_routing=routing_enabled,
        stage_models=parsed_overrides,
        llm_provider="groq",
        enforce_live_provider=True,
        stage_callback=live_stage_callback,
    )

    pipeline = FactoryPipeline(config=config, store=store, app_config=app_cfg, llm_client=live_llm)
    state = pipeline.run()

    print()
    print(
        TermColor.c(
            "======================================================================", TermColor.CYAN
        )
    )
    if state.status == "completed":
        print(
            f"  {TermColor.c('🎉 FACTORY PIPELINE COMPLETED SUCCESSFULLY', TermColor.BOLD + TermColor.GREEN)}"
        )
    elif state.status == "paused_quota":
        print(
            f"  {TermColor.c('⏸  PIPELINE PAUSED — GROQ DAILY TOKEN QUOTA REACHED', TermColor.BOLD + TermColor.YELLOW)}"
        )
        if state.stop_reason:
            print(f"  Reason: {TermColor.c(redact_secrets(state.stop_reason), TermColor.YELLOW)}")
        print(f"  Resume later or switch model: python factory.py run --resume {target_run_id}")
    else:
        print(
            f"  {TermColor.c(f'❌ PIPELINE TERMINATED WITH STATUS: {state.status.upper()}', TermColor.BOLD + TermColor.RED)}"
        )
        if state.stop_reason:
            print(f"  Reason: {TermColor.c(redact_secrets(state.stop_reason), TermColor.RED)}")

    print(
        TermColor.c(
            "======================================================================", TermColor.CYAN
        )
    )

    # Summary table
    print(f" Total Duration:   {state.total_duration:.2f}s")
    print(f" Total Tokens:     {state.total_tokens:,}")
    print(f" Total Iterations: {state.total_iterations}")

    report_file = store.run_dir / "RUN_REPORT.md"
    if report_file.exists():
        print(
            f"\n {TermColor.c('Detailed run report available at:', TermColor.BOLD)} {report_file.resolve()}"
        )
    print()

    return 0 if state.status == "completed" else 1


def handle_test_groq_command(model: str | None = None) -> int:
    """
    Perform a single minimal live Groq API connectivity check using GroqClient.
    Never creates a run folder, never executes the pipeline, never falls back to mocks,
    and never exposes API keys or authorization headers.
    """
    from agent.llm_client import (
        DailyQuotaExceededError,
        GroqClient,
        LLMAuthenticationError,
        LLMClientError,
        LLMConnectionError,
        LLMRateLimitError,
    )

    try:
        base_cfg = load_config(strict_api_key=False)
        base_cfg.validate_api_key()
    except ConfigurationError as exc:
        err_msg = redact_secrets(str(exc))
        print("Connection Status: FAILED", file=sys.stderr)
        print("API Response:      No", file=sys.stderr)
        print(f"Error:             {err_msg}", file=sys.stderr)
        return 1

    if model is not None and model.strip():
        target_model = model.strip()
        if target_model not in SUPPORTED_MODELS:
            print("Connection Status: FAILED", file=sys.stderr)
            print(f"Configured Model:  {target_model}", file=sys.stderr)
            print("API Response:      No", file=sys.stderr)
            print(
                f"Error:             Model override '{target_model}' is not supported. "
                f"Supported models: {', '.join(SUPPORTED_MODELS)}",
                file=sys.stderr,
            )
            return 1
    else:
        target_model = base_cfg.model_name or DEFAULT_MODEL

    test_cfg = replace(base_cfg, model_name=target_model)
    client = GroqClient(config=test_cfg)

    try:
        resp = client.chat(
            messages=[{"role": "user", "content": "Reply with exactly: GROQ_CONNECTION_OK"}],
            tools=None,
            temperature=0.0,
            max_tokens=128,
        )
    except (
        LLMAuthenticationError,
        DailyQuotaExceededError,
        LLMRateLimitError,
        LLMConnectionError,
        LLMClientError,
    ) as exc:
        err_msg = redact_secrets(str(exc))
        print("Connection Status: FAILED", file=sys.stderr)
        print(f"Configured Model:  {target_model}", file=sys.stderr)
        print("API Response:      No", file=sys.stderr)
        print(f"Error:             {err_msg}", file=sys.stderr)
        return 1
    except Exception as exc:
        err_msg = redact_secrets(str(exc))
        print("Connection Status: FAILED", file=sys.stderr)
        print(f"Configured Model:  {target_model}", file=sys.stderr)
        print("API Response:      No", file=sys.stderr)
        print(f"Error:             Unexpected error during Groq check: {err_msg}", file=sys.stderr)
        return 1

    raw_text = (resp.content or "").strip()
    has_real_response = bool(raw_text and raw_text != "(no response)")
    preview = redact_secrets(raw_text).replace("\r", " ").replace("\n", " ")[:120]
    used_model = resp.model or target_model

    if not has_real_response:
        print("Connection Status: FAILED", file=sys.stderr)
        print(f"Configured Model:  {used_model}", file=sys.stderr)
        print("API Response:      No", file=sys.stderr)
        print(f"Response Preview:  {preview or '(empty)'}", file=sys.stderr)
        return 1

    print("Connection Status: SUCCESS")
    print(f"Configured Model:  {used_model}")
    print("API Response:      Yes")
    print(f"Response Preview:  {preview}")
    return 0


def main(args: list[str] | None = None) -> int:
    if args is None:
        args = sys.argv[1:]

    parser = argparse.ArgumentParser(
        prog="factory.py",
        description="DevFactory AI - Agentic Software Factory CLI",
    )
    subparsers = parser.add_subparsers(dest="subcommand", help="Command to execute")

    # 1. run command
    run_parser = subparsers.add_parser("run", help="Run the SDLC pipeline for a product idea")
    run_parser.add_argument("idea", nargs="?", default="", help="One-line product idea")
    run_parser.add_argument(
        "--approve-stages", action="store_true", help="Pause for stage gate approvals"
    )
    run_parser.add_argument(
        "--model",
        default=None,
        help=f"Override model for all stages (default strong model: {DEFAULT_MODEL})",
    )
    run_parser.add_argument(
        "--stage-models",
        default=None,
        help=f"Per-stage model overrides (e.g. 'requirements=openai/gpt-oss-120b,documentation=openai/gpt-oss-20b'; default routing: {STAGE_MODEL_ROUTING})",
    )
    run_parser.add_argument(
        "--no-stage-routing",
        action="store_true",
        help="Disable default per-stage model routing and run every stage on --model",
    )
    run_parser.add_argument(
        "--max-tokens", type=int, default=500000, help="Maximum token budget (default: 500000)"
    )
    run_parser.add_argument(
        "--resume",
        nargs="?",
        const="__USE_RUN_ID__",
        default=None,
        metavar="RUN_ID",
        help="Resume an existing run from last completed stage (use --resume RUN_ID or --resume --run-id RUN_ID)",
    )
    run_parser.add_argument("--run-id", default=None, help="Custom run ID")
    run_parser.add_argument("--interactive", action="store_true", help="Interactive terminal mode")
    run_parser.add_argument(
        "--base-dir", default="runs", help="Base runs directory (default: runs)"
    )

    # 2. list command
    list_parser = subparsers.add_parser("list", help="List execution history and runs in runs/")
    list_parser.add_argument(
        "--base-dir", default="runs", help="Base runs directory (default: runs)"
    )

    # 3. report command
    report_parser = subparsers.add_parser(
        "report", help="Generate and display RUN_REPORT.md for a run"
    )
    report_parser.add_argument("run_id", help="The target run ID (e.g. run_library_api)")
    report_parser.add_argument(
        "--base-dir", default="runs", help="Base runs directory (default: runs)"
    )

    # 4. test-groq command
    test_groq_parser = subparsers.add_parser(
        "test-groq",
        help="Send one minimal opt-in request to verify live Groq API connectivity",
    )
    test_groq_parser.add_argument(
        "--model",
        default=None,
        help=f"Optional supported model override ({', '.join(SUPPORTED_MODELS)})",
    )

    if not args:
        parser.print_help()
        return 0

    # Backwards compatibility: if first arg is not a known subcommand or help flag, route via 'run'
    if args[0] not in {"run", "list", "report", "test-groq", "-h", "--help"}:
        args = ["run", *args]

    parsed = parser.parse_args(args)
    if parsed.subcommand == "run":
        resume_target = parsed.resume
        if resume_target == "__USE_RUN_ID__":
            resume_target = parsed.run_id
            if not resume_target:
                print(
                    "Error: --resume requires a RUN_ID (e.g. 'factory.py run --resume <RUN_ID>' "
                    "or 'factory.py --resume --run-id <RUN_ID>').",
                    file=sys.stderr,
                )
                return 1
        if not parsed.idea and not resume_target:
            print("Error: Product idea or --resume RUN_ID is required for 'run'.", file=sys.stderr)
            return 1
        return handle_run_command(
            idea=parsed.idea,
            run_id=parsed.run_id,
            approve_stages=parsed.approve_stages,
            model=parsed.model,
            max_tokens=parsed.max_tokens,
            resume=resume_target,
            interactive=parsed.interactive,
            base_dir=parsed.base_dir,
            stage_models=parsed.stage_models,
            use_stage_routing=False if parsed.no_stage_routing else None,
        )
    elif parsed.subcommand == "list":
        return handle_list_command(base_dir=parsed.base_dir)
    elif parsed.subcommand == "report":
        return handle_report_command(run_id=parsed.run_id, base_dir=parsed.base_dir)
    elif parsed.subcommand == "test-groq":
        return handle_test_groq_command(model=parsed.model)

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
