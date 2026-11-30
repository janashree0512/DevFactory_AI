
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
        )


@dataclass
class AgentMetrics:
    """Metrics accumulated for a specific agent across stages."""
    agent: str
    stages: list[str] = field(default_factory=list)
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
            "total_duration": round(self.total_duration, 3),
            "total_iterations": self.total_iterations,
            "total_correction_attempts": self.total_correction_attempts,
            "total_tool_calls": self.total_tool_calls,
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
    Aggregate metrics from both events.jsonl and state.json for the specified run.
    """
    if store is not None:
        run_dir = store.base_dir / run_id
    elif base_dir is not None:
        run_dir = Path(base_dir).resolve() / run_id
    else:
        run_dir = Path("runs").resolve() / run_id

    events_file = run_dir / "events.jsonl"
    state_file = run_dir / "state.json"

    # Initialise only the 7 canonical stages (removes phantom entries)
    stages: dict[str, StageMetrics] = {
        stg: StageMetrics(stage=stg, agent=STAGE_AGENT_MAP.get(stg, "agent"))
        for stg in STAGES
    }
    agents: dict[str, AgentMetrics] = {}

    def get_or_create_stage(stage_name: str, agent_name: str = "") -> StageMetrics:
        if stage_name not in stages:
            resolved_agent = agent_name or STAGE_AGENT_MAP.get(stage_name, "agent")
            stages[stage_name] = StageMetrics(stage=stage_name, agent=resolved_agent)
        elif agent_name and not stages[stage_name].agent:
            stages[stage_name].agent = agent_name
        return stages[stage_name]

    def get_or_create_agent(agent_name: str) -> AgentMetrics:
        if agent_name not in agents:
            agents[agent_name] = AgentMetrics(agent=agent_name)
        return agents[agent_name]

    # 1. Initialise only canonical stages so phantom stages never appear
    for stg_name in STAGES:
        get_or_create_stage(stg_name, STAGE_AGENT_MAP.get(stg_name, "agent"))

    # 2. Process events.jsonl (skip events whose stage is not canonical)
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
                # Skip orchestrator-internal / phantom stages
                if stg not in STAGES:
                    continue

                ag = str(event.get("agent", "")).strip() or STAGE_AGENT_MAP.get(stg, "agent")
                ev_type = str(event.get("event_type", "")).strip()
                details = event.get("details", {}) or {}

                sm = get_or_create_stage(stg, ag)
                am = get_or_create_agent(ag)
                if stg not in am.stages:
                    am.stages.append(stg)

                # Tool call counting
                if ev_type in {"tool_call", "tool_executed", "tool_execution"}:
                    tool_name = details.get("tool_name") or details.get("tool") or "unknown_tool"
                    sm.tool_calls += 1
                    sm.tool_calls_by_tool[tool_name] = sm.tool_calls_by_tool.get(tool_name, 0) + 1
                    am.tool_calls += 1
                    am.tool_calls_by_tool[tool_name] = am.tool_calls_by_tool.get(tool_name, 0) + 1

                # Correction attempts
                if ev_type in CORRECTION_EVENT_TYPES:
                    sm.correction_attempts += 1
                    am.correction_attempts += 1

                # Token and iteration accumulations from completion events
                p_tokens = int(details.get("prompt_tokens", 0))
                c_tokens = int(details.get("completion_tokens", 0))
                t_tokens = int(details.get("tokens", 0))
                iters = int(details.get("iterations", 0))
                dur = float(details.get("duration", 0.0))

                if t_tokens > 0:
                    if p_tokens == 0 and c_tokens == 0:
                        sm.total_tokens += t_tokens
                        am.total_tokens += t_tokens
                    else:
                        sm.prompt_tokens += p_tokens
                        sm.completion_tokens += c_tokens
                        sm.total_tokens += (p_tokens + c_tokens)
                        am.prompt_tokens += p_tokens
                        am.completion_tokens += c_tokens
                        am.total_tokens += (p_tokens + c_tokens)

                if iters > 0:
                    sm.iterations += iters
                    am.iterations += iters

                if dur > 0.0:
                    sm.duration += dur
                    am.duration += dur

                if details.get("error"):
                    am.errors += 1

    # 3. Enrich and reconcile with state.json (single source of truth for status/gates)
    run_idea = ""
    run_status = "unknown"
    state_total_tokens = 0
    state_total_duration = 0.0
    state_total_iterations = 0

    if state_file.exists():
        try:
            with open(state_file, encoding="utf-8") as f:
                state_data = json.load(f)
            run_idea = state_data.get("idea", "")
            run_status = state_data.get("status", "unknown")
            state_total_tokens = int(state_data.get("total_tokens", 0))
            state_total_duration = float(state_data.get("total_duration", 0.0))
            state_total_iterations = int(state_data.get("total_iterations", 0))

            state_stages = state_data.get("stages", {})
            for stg_key, sdata in state_stages.items():
                # Only reconcile canonical stages
                if stg_key not in STAGES:
                    continue
                sm = get_or_create_stage(stg_key)
                sm.status = sdata.get("status", sm.status)
                sm.attempts = max(sm.attempts, int(sdata.get("attempts", 1)))
                sm.gate_name = sdata.get("gate_name") or sm.gate_name
                sm.gate_passed = sdata.get("gate_passed")
                sm.gate_message = sdata.get("gate_message") or sm.gate_message
                sm.error = sdata.get("error") or sm.error
                st_tokens = int(sdata.get("tokens", 0))
                if st_tokens > sm.total_tokens:
                    sm.total_tokens = st_tokens

                # Pull honesty fields directly from state.json (never infer from tokens)
                sm.agent_invoked = bool(sdata.get("agent_invoked", False))
                sm.reused = bool(sdata.get("reused", False))

                st_iters = int(sdata.get("iterations", 0))
                if st_iters > sm.iterations:
                    sm.iterations = st_iters

                st_dur = float(sdata.get("duration", 0.0))
                if st_dur > sm.duration:
                    sm.duration = st_dur

                ag_name = sm.agent or STAGE_AGENT_MAP.get(stg_key, "agent")
                am = get_or_create_agent(ag_name)
                if sm.total_tokens > am.total_tokens:
                    am.total_tokens = sm.total_tokens
                if sm.iterations > am.iterations:
                    am.iterations = sm.iterations
                if sm.duration > am.duration:
                    am.duration = sm.duration
        except Exception:
            pass

    # 3. Calculate Totals
    total_prompt = sum(s.prompt_tokens for s in stages.values())
    total_comp = sum(s.completion_tokens for s in stages.values())
    total_toks = max(sum(s.total_tokens for s in stages.values()), state_total_tokens)
    total_dur = max(sum(s.duration for s in stages.values()), state_total_duration)
    total_iters = max(sum(s.iterations for s in stages.values()), state_total_iterations)
    total_corrections = sum(s.correction_attempts for s in stages.values())
    total_tools = sum(s.tool_calls for s in stages.values())

    metrics = RunMetrics(
        run_id=run_id,
        idea=run_idea,
        status=run_status,
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_comp,
        total_tokens=total_toks,
        total_duration=round(total_dur, 3),
        total_iterations=total_iters,
        total_correction_attempts=total_corrections,
        total_tool_calls=total_tools,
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
