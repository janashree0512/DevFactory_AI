"""
devfactory/observability/metrics.py
===================================

Run metrics aggregation: token costs, duration, pass rates, iterations,
tool calls, and gate results across SDLC stages and agents.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Union

from devfactory.artifacts.store import ArtifactStore
from devfactory.observability.redaction import sanitize_data
from devfactory.orchestrator.state import STAGES

STAGE_AGENT_MAP = {
    "requirements": "RequirementsAgent",
    "design": "DesignAgent",
    "development": "DeveloperAgent",
    "testing": "TesterAgent",
    "debugging": "DebuggerAgent",
    "review": "ReviewerAgent",
    "documentation": "DocumenterAgent",
}

CORRECTION_EVENT_TYPES = {
    "repair_retry",
    "validation_failure",
    "compile_failure",
    "stage_exception_retry",
    "dispute_raised",
    "fix_attempt",
    "lint_failure",
}


@dataclass
class StageMetrics:
    """Metrics recorded for a single SDLC stage."""

    stage: str
    agent: str = ""
    status: str = "pending"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    duration: float = 0.0
    iterations: int = 0
    correction_attempts: int = 0
    tool_calls: int = 0
    tool_calls_by_tool: dict[str, int] = field(default_factory=dict)
    gate_name: str | None = None
    gate_passed: bool | None = None
    gate_message: str | None = None
    error: str | None = None
    attempts: int = 1
    agent_invoked: bool = False
    reused: bool = False
    model: str = ""
    artifact_status: str = "none"
    draft_artifacts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StageMetrics":
        return cls(
            stage=data.get("stage", ""),
            agent=data.get("agent", ""),
            status=data.get("status", "pending"),
            prompt_tokens=int(data.get("prompt_tokens", 0)),
            completion_tokens=int(data.get("completion_tokens", 0)),
            total_tokens=int(data.get("total_tokens", 0)),
            duration=float(data.get("duration", 0.0)),
            iterations=int(data.get("iterations", 0)),
            correction_attempts=int(data.get("correction_attempts", 0)),
            tool_calls=int(data.get("tool_calls", 0)),
            tool_calls_by_tool=dict(data.get("tool_calls_by_tool", {})),
            gate_name=data.get("gate_name"),
            gate_passed=data.get("gate_passed"),
            gate_message=data.get("gate_message"),
            error=data.get("error"),
            attempts=int(data.get("attempts", 1)),
            agent_invoked=bool(data.get("agent_invoked", False)),
            reused=bool(data.get("reused", False)),
            model=str(data.get("model", "") or ""),
            artifact_status=str(data.get("artifact_status", "none") or "none"),
            draft_artifacts=list(data.get("draft_artifacts", []) or []),
        )


@dataclass
class AgentMetrics:
    """Metrics accumulated for a specific agent across stages."""

    agent: str
    stages: list[str] = field(default_factory=list)
    models: list[str] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    duration: float = 0.0
    iterations: int = 0
    correction_attempts: int = 0
    tool_calls: int = 0
    tool_calls_by_tool: dict[str, int] = field(default_factory=dict)
    errors: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RunMetrics:
    """Consolidated metrics summary for an entire DevFactory execution run."""

    run_id: str
    idea: str = ""
    status: str = "unknown"
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    total_duration: float = 0.0
    total_iterations: int = 0
    total_correction_attempts: int = 0
    total_tool_calls: int = 0
    model_routing: dict[str, str] = field(default_factory=dict)
    stages: dict[str, StageMetrics] = field(default_factory=dict)
    agents: dict[str, AgentMetrics] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "idea": self.idea,
            "status": self.status,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_tokens,
            "total_duration": round(self.total_duration, 4),
            "total_iterations": self.total_iterations,
            "total_correction_attempts": self.total_correction_attempts,
            "total_tool_calls": self.total_tool_calls,
            "model_routing": dict(self.model_routing),
            "stages": {k: v.to_dict() for k, v in self.stages.items()},
            "agents": {k: v.to_dict() for k, v in self.agents.items()},
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


def collect_run_metrics(
    run_id: str,
    store: ArtifactStore | None = None,
    base_dir: Union[str, Path] | None = None,
) -> RunMetrics:
    """
    Aggregate metrics from state.json (single source of truth) and events.jsonl
    for the specified run. Only canonical STAGES appear; pseudo-stages are ignored.
    """
    if store is not None:
        run_dir = store.base_dir / run_id
    elif base_dir is not None:
        run_dir = Path(base_dir).resolve() / run_id
    else:
        run_dir = Path("runs").resolve() / run_id

    events_file = run_dir / "events.jsonl"
    state_file = run_dir / "state.json"

    # Initialise only the 7 canonical stages (removes pseudo/phantom entries)
    stages: dict[str, StageMetrics] = {
        stg: StageMetrics(stage=stg, agent=STAGE_AGENT_MAP.get(stg, "agent")) for stg in STAGES
    }

    # 1. Parse events.jsonl strictly for canonical stages into per-stage event accumulators
    ev_acc: dict[str, dict[str, Any]] = {
        stg: {
            "seen": False,
            "tool_calls": 0,
            "tool_calls_by_tool": {},
            "finish_tool_calls": 0,
            "finish_tool_calls_by_tool": {},
            "corrections": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "iterations": 0,
            "duration": 0.0,
            "errors": 0,
            "has_developer_finish": False,
            "file_finish_prompt": 0,
            "file_finish_comp": 0,
            "file_finish_tokens": 0,
            "file_finish_iters": 0,
            "file_finish_dur": 0.0,
        }
        for stg in STAGES
    }

    if events_file.exists():
        with open(events_file, encoding="utf-8") as f:
            for line in f:
                line_str = line.strip()
                if not line_str:
                    continue
                try:
                    event = json.loads(line_str)
                except Exception:
                    continue

                stg = str(event.get("stage", "")).strip()
                if stg not in STAGES:
                    continue

                ev_type = str(event.get("event_type", "")).strip()
                details = event.get("details", {}) or {}
                acc = ev_acc[stg]
                acc["seen"] = True

                if ev_type in {"tool_call", "tool_executed", "tool_execution"}:
                    tool_name = details.get("tool_name") or details.get("tool") or "unknown_tool"
                    acc["tool_calls"] += 1
                    tmap = acc["tool_calls_by_tool"]
                    tmap[tool_name] = tmap.get(tool_name, 0) + 1

                if ev_type in CORRECTION_EVENT_TYPES:
                    acc["corrections"] += 1

                if details.get("error"):
                    acc["errors"] += 1

                p_tokens = (
                    int(details.get("prompt_tokens", 0))
                    if isinstance(details.get("prompt_tokens"), (int, float))
                    else 0
                )
                c_tokens = (
                    int(details.get("completion_tokens", 0))
                    if isinstance(details.get("completion_tokens"), (int, float))
                    else 0
                )
                t_tokens = (
                    int(details.get("tokens", 0))
                    if isinstance(details.get("tokens"), (int, float))
                    else 0
                )
                iters = (
                    int(details.get("iterations", 0))
                    if isinstance(details.get("iterations"), (int, float))
                    else 0
                )
                dur = (
                    float(details.get("duration", 0.0))
                    if isinstance(details.get("duration"), (int, float))
                    else 0.0
                )
                fin_tc = (
                    int(details.get("tool_calls", 0))
                    if isinstance(details.get("tool_calls"), (int, float))
                    else 0
                )
                fin_tmap = (
                    details.get("tool_calls_by_tool")
                    if isinstance(details.get("tool_calls_by_tool"), dict)
                    else {}
                )

                if ev_type == "file_finish":
                    acc["file_finish_prompt"] += p_tokens
                    acc["file_finish_comp"] += c_tokens
                    acc["file_finish_tokens"] += t_tokens if t_tokens > 0 else (p_tokens + c_tokens)
                    acc["file_finish_iters"] += iters
                    acc["file_finish_dur"] += dur
                    continue

                if ev_type == "developer_finish":
                    acc["has_developer_finish"] = True

                if ev_type in {
                    "agent_finish",
                    "developer_finish",
                    "test_run_complete",
                    "debugger_finish",
                    "review_finish",
                    "documenter_finish",
                }:
                    if fin_tc > 0:
                        acc["finish_tool_calls"] += fin_tc
                    for tn, tv in fin_tmap.items():
                        acc["finish_tool_calls_by_tool"][tn] = acc["finish_tool_calls_by_tool"].get(
                            tn, 0
                        ) + int(tv)

                if t_tokens > 0 or (p_tokens + c_tokens) > 0:
                    acc["prompt_tokens"] += p_tokens
                    acc["completion_tokens"] += c_tokens
                    acc["total_tokens"] += t_tokens if t_tokens > 0 else (p_tokens + c_tokens)

                if iters > 0:
                    acc["iterations"] += iters
                if dur > 0.0:
                    acc["duration"] += dur

    # Finalize event-based fallback totals (use file_finish only if developer_finish absent)
    for stg in STAGES:
        acc = ev_acc[stg]
        if not acc["has_developer_finish"] and acc["file_finish_tokens"] > 0:
            acc["prompt_tokens"] += acc["file_finish_prompt"]
            acc["completion_tokens"] += acc["file_finish_comp"]
            acc["total_tokens"] += acc["file_finish_tokens"]
            acc["iterations"] += acc["file_finish_iters"]
            acc["duration"] += acc["file_finish_dur"]
        if acc["tool_calls"] == 0 and acc["finish_tool_calls"] > 0:
            acc["tool_calls"] = acc["finish_tool_calls"]
            acc["tool_calls_by_tool"] = dict(acc["finish_tool_calls_by_tool"])

    # 2. Reconcile with state.json (single source of truth when present)
    run_idea = ""
    run_status = "unknown"
    run_model_routing: dict[str, str] = {}
    has_state_file = False

    if state_file.exists():
        try:
            with open(state_file, encoding="utf-8") as f:
                state_data = json.load(f)
            has_state_file = True
            run_idea = state_data.get("idea", "")
            run_status = state_data.get("status", "unknown")
            if isinstance(state_data.get("model_routing"), dict):
                run_model_routing = {str(k): str(v) for k, v in state_data["model_routing"].items()}

            state_stages = state_data.get("stages", {})
            for stg_key in STAGES:
                acc = ev_acc[stg_key]
                sm = stages[stg_key]
                sdata = state_stages.get(stg_key)
                if not isinstance(sdata, dict):
                    # Legacy state.json missing canonical stage -> enrich tool_calls/corrections only if events exist
                    sm.tool_calls = acc["tool_calls"]
                    sm.tool_calls_by_tool = dict(acc["tool_calls_by_tool"])
                    sm.correction_attempts = acc["corrections"]
                    continue

                sm.status = sdata.get("status", sm.status)
                sm.attempts = int(sdata.get("attempts", 0))
                sm.gate_name = sdata.get("gate_name") or sm.gate_name
                sm.gate_passed = sdata.get("gate_passed")
                sm.gate_message = sdata.get("gate_message") or sm.gate_message
                sm.error = sdata.get("error") or sm.error
                sm.agent_invoked = bool(sdata.get("agent_invoked", False))
                sm.reused = bool(sdata.get("reused", False))
                sm.model = str(sdata.get("model", "") or "")
                sm.artifact_status = str(sdata.get("artifact_status", "none") or "none")
                sm.draft_artifacts = list(sdata.get("draft_artifacts", []) or [])

                # Stage totals from state.json (single source of truth)
                sm.total_tokens = int(sdata.get("tokens", 0))
                sm.iterations = int(sdata.get("iterations", 0))
                sm.duration = round(float(sdata.get("duration", 0.0)), 4)
                if sm.duration <= 0.0 and acc["duration"] > 0.0:
                    sm.duration = round(acc["duration"], 4)

                sm.prompt_tokens = (
                    int(sdata["prompt_tokens"])
                    if "prompt_tokens" in sdata
                    else acc["prompt_tokens"]
                )
                sm.completion_tokens = (
                    int(sdata["completion_tokens"])
                    if "completion_tokens" in sdata
                    else acc["completion_tokens"]
                )
                sm.correction_attempts = (
                    int(sdata["correction_attempts"])
                    if "correction_attempts" in sdata
                    else acc["corrections"]
                )
                if "tool_calls" in sdata:
                    sm.tool_calls = int(sdata["tool_calls"])
                    sm.tool_calls_by_tool = dict(sdata.get("tool_calls_by_tool", {}))
                else:
                    sm.tool_calls = acc["tool_calls"]
                    sm.tool_calls_by_tool = dict(acc["tool_calls_by_tool"])
        except Exception:
            has_state_file = False

    if not has_state_file:
        for stg_key in STAGES:
            acc = ev_acc[stg_key]
            sm = stages[stg_key]
            sm.prompt_tokens = acc["prompt_tokens"]
            sm.completion_tokens = acc["completion_tokens"]
            sm.total_tokens = acc["total_tokens"]
            sm.iterations = acc["iterations"]
            sm.correction_attempts = acc["corrections"]
            sm.tool_calls = acc["tool_calls"]
            sm.tool_calls_by_tool = dict(acc["tool_calls_by_tool"])
            sm.duration = round(acc["duration"], 4)

    # 3. Build canonical per-agent breakdown directly from canonical stages
    agents: dict[str, AgentMetrics] = {}
    for stg_key in STAGES:
        sm = stages[stg_key]
        acc = ev_acc[stg_key]
        if (
            sm.agent_invoked
            or sm.total_tokens > 0
            or sm.iterations > 0
            or sm.tool_calls > 0
            or sm.correction_attempts > 0
            or sm.duration > 0.0
            or sm.status in {"completed", "failed", "paused_quota"}
            or acc["seen"]
        ):
            ag_name = sm.agent or STAGE_AGENT_MAP.get(stg_key, "agent")
            if ag_name not in agents:
                agents[ag_name] = AgentMetrics(agent=ag_name)
            am = agents[ag_name]
            if stg_key not in am.stages:
                am.stages.append(stg_key)
            if sm.model and sm.model not in am.models:
                am.models.append(sm.model)
            am.prompt_tokens += sm.prompt_tokens
            am.completion_tokens += sm.completion_tokens
            am.total_tokens += sm.total_tokens
            am.duration = round(am.duration + sm.duration, 4)
            am.iterations += sm.iterations
            am.correction_attempts += sm.correction_attempts
            am.tool_calls += sm.tool_calls
            for tn, tv in sm.tool_calls_by_tool.items():
                am.tool_calls_by_tool[tn] = am.tool_calls_by_tool.get(tn, 0) + tv
            am.errors += acc["errors"]

    # 4. Calculate run totals strictly as sums over canonical stages (equal to state.json totals)
    total_prompt = sum(s.prompt_tokens for s in stages.values())
    total_comp = sum(s.completion_tokens for s in stages.values())
    total_toks = sum(s.total_tokens for s in stages.values())
    total_dur = round(sum(s.duration for s in stages.values()), 4)
    total_iters = sum(s.iterations for s in stages.values())
    total_corrections = sum(s.correction_attempts for s in stages.values())
    total_tools = sum(s.tool_calls for s in stages.values())

    metrics = RunMetrics(
        run_id=run_id,
        idea=run_idea,
        status=run_status,
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_comp,
        total_tokens=total_toks,
        total_duration=total_dur,
        total_iterations=total_iters,
        total_correction_attempts=total_corrections,
        total_tool_calls=total_tools,
        model_routing=run_model_routing,
        stages=stages,
        agents=agents,
    )
    return metrics


def save_run_metrics(
    metrics: RunMetrics,
    store: ArtifactStore | None = None,
    base_dir: Union[str, Path] | None = None,
) -> Path:
    """
    Save the collected RunMetrics to runs/<run_id>/metrics.json with secrets sanitized.
    """
    if store is not None:
        out_dir = store.base_dir / metrics.run_id
    elif base_dir is not None:
        out_dir = Path(base_dir).resolve() / metrics.run_id
    else:
        out_dir = Path("runs").resolve() / metrics.run_id

    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "metrics.json"

    data = sanitize_data(metrics.to_dict())
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    return out_file
