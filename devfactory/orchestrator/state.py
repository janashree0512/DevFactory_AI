"""
devfactory/orchestrator/state.py
================================

Run-level state and stage transition tracking for DevFactory AI.
Maintains state.json per run containing:
- Stage statuses (pending, in_progress, completed, failed, skipped)
- Stage attempt counts, token usage, iteration counts, and durations
- Gate evaluation results and messages
- Support for resuming runs from the last completed stage
"""

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from devfactory.artifacts.store import ArtifactStore

# Single source of truth for all pipeline stages (used by state, report, UI, CLI)
STAGES: tuple[str, ...] = (
    "requirements",
    "design",
    "development",
    "testing",
    "debugging",
    "review",
    "documentation",
)
PIPELINE_STAGES: list[str] = list(STAGES)


@dataclass
class StageState:
    """State tracking for a single pipeline stage."""
    name: str
    status: str = "pending"  # "pending", "in_progress", "completed", "failed", "skipped"
    attempts: int = 0
    tokens: int = 0
    iterations: int = 0
    duration: float = 0.0
    gate_name: str | None = None
    gate_passed: bool | None = None
    gate_message: str | None = None
    error: str | None = None
    agent_invoked: bool = False
    reused: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "attempts": self.attempts,
            "tokens": self.tokens,
            "iterations": self.iterations,
            "duration": round(self.duration, 4),
            "gate_name": self.gate_name,
            "gate_passed": self.gate_passed,
            "gate_message": self.gate_message,
            "error": self.error,
            "agent_invoked": self.agent_invoked,
            "reused": self.reused,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StageState":
        return cls(
            name=str(data.get("name", "")),
            status=str(data.get("status", "pending")),
            attempts=int(data.get("attempts", 0)),
            tokens=int(data.get("tokens", 0)),
            iterations=int(data.get("iterations", 0)),
            duration=float(data.get("duration", 0.0)),
            gate_name=data.get("gate_name"),
            gate_passed=data.get("gate_passed"),
            gate_message=data.get("gate_message"),
            error=data.get("error"),
            agent_invoked=bool(data.get("agent_invoked", False)),
            reused=bool(data.get("reused", False)),
        )


@dataclass
class PipelineState:
    """Global execution state for a factory run."""
    run_id: str
    idea: str
    status: str = "in_progress"  # "in_progress", "completed", "failed", "stopped_budget", "stopped_approval"
    current_stage: str = "requirements"
    stages: dict[str, StageState] = field(default_factory=dict)
    total_tokens: int = 0
    total_iterations: int = 0
    total_duration: float = 0.0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    stop_reason: str | None = None

    def __post_init__(self):
        if not self.stages:
            for stg in PIPELINE_STAGES:
                self.stages[stg] = StageState(name=stg)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "idea": self.idea,
            "status": self.status,
            "current_stage": self.current_stage,
            "total_tokens": self.total_tokens,
            "total_iterations": self.total_iterations,
            "total_duration": round(self.total_duration, 2),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "stop_reason": self.stop_reason,
            "stages": {k: v.to_dict() for k, v in self.stages.items()}
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PipelineState":
        raw_stages = data.get("stages", {})
        parsed_stages = {
            k: StageState.from_dict(v) if isinstance(v, dict) else v
            for k, v in raw_stages.items()
        }
        return cls(
            run_id=str(data.get("run_id", "")),
            idea=str(data.get("idea", "")),
            status=str(data.get("status", "in_progress")),
            current_stage=str(data.get("current_stage", "requirements")),
            stages=parsed_stages,
            total_tokens=int(data.get("total_tokens", 0)),
            total_iterations=int(data.get("total_iterations", 0)),
            total_duration=float(data.get("total_duration", 0.0)),
            created_at=float(data.get("created_at", time.time())),
            updated_at=float(data.get("updated_at", time.time())),
            stop_reason=data.get("stop_reason")
        )

    def save(self, store: ArtifactStore) -> Path:
        """Persist state.json into the run folder."""
        self.updated_at = time.time()
        store.run_dir.mkdir(parents=True, exist_ok=True)
        target_path = store.run_dir / "state.json"
        target_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target_path

    @classmethod
    def load(cls, store: ArtifactStore) -> Optional["PipelineState"]:
        """Load state.json from run folder if it exists."""
        target_path = store.run_dir / "state.json"
        if target_path.exists():
            try:
                data = json.loads(target_path.read_text(encoding="utf-8"))
                return cls.from_dict(data)
            except Exception:
                return None
        return None

    def mark_stage_start(self, stage_name: str) -> None:
        """Record beginning of stage execution."""
        if stage_name not in self.stages:
            self.stages[stage_name] = StageState(name=stage_name)
        stg = self.stages[stage_name]
        stg.status = "in_progress"
        stg.attempts += 1
        self.current_stage = stage_name
        self.updated_at = time.time()

    def mark_stage_completed(
        self,
        stage_name: str,
        tokens: int,
        iterations: int,
        duration: float,
        gate_name: str | None = None,
        gate_passed: bool | None = None,
        gate_message: str | None = None,
        agent_invoked: bool = True,
        reused: bool = False,
    ) -> None:
        """Record successful completion of a stage and its quality gate."""
        if stage_name not in self.stages:
            self.stages[stage_name] = StageState(name=stage_name)
        stg = self.stages[stage_name]
        stg.status = "completed"
        stg.tokens += tokens
        stg.iterations += iterations
        stg.duration += duration
        stg.gate_name = gate_name
        stg.gate_passed = gate_passed
        stg.gate_message = gate_message
        stg.error = None
        stg.agent_invoked = agent_invoked
        stg.reused = reused

        self.total_tokens += tokens
        self.total_iterations += iterations
        self.total_duration += duration
        self.updated_at = time.time()

    def mark_stage_skipped(
        self,
        stage_name: str,
        reason: str,
        gate_name: str | None = None,
        gate_passed: bool | None = None,
        gate_message: str | None = None,
        reused: bool = False,
    ) -> None:
        """Record a skipped stage (e.g. debugging when zero test failures exist)."""
        if stage_name not in self.stages:
            self.stages[stage_name] = StageState(name=stage_name)
        stg = self.stages[stage_name]
        stg.status = "skipped"
        stg.agent_invoked = False
        stg.reused = reused
        stg.gate_name = gate_name
        stg.gate_passed = gate_passed
        stg.gate_message = gate_message or reason
        stg.error = None
        self.updated_at = time.time()

    def mark_stage_reused(
        self,
        stage_name: str,
        gate_name: str | None = None,
        gate_passed: bool | None = None,
        gate_message: str | None = None,
    ) -> None:
        """Record a stage reused from a previous run under --resume."""
        if stage_name not in self.stages:
            self.stages[stage_name] = StageState(name=stage_name)
        stg = self.stages[stage_name]
        stg.status = "completed"
        stg.reused = True
        stg.agent_invoked = False
        if gate_name:
            stg.gate_name = gate_name
        if gate_passed is not None:
            stg.gate_passed = gate_passed
        if gate_message:
            stg.gate_message = gate_message
        stg.error = None
        self.updated_at = time.time()

    def mark_stage_failed(
        self,
        stage_name: str,
        error: str,
        tokens: int = 0,
        iterations: int = 0,
        duration: float = 0.0,
        gate_name: str | None = None,
        gate_message: str | None = None,
        agent_invoked: bool | None = None,
    ) -> None:
        """Record failure of a stage or its quality gate."""
        if stage_name not in self.stages:
            self.stages[stage_name] = StageState(name=stage_name)
        stg = self.stages[stage_name]
        stg.status = "failed"
        stg.tokens += tokens
        stg.iterations += iterations
        stg.duration += duration
        stg.error = error
        stg.gate_name = gate_name
        stg.gate_passed = False
        stg.gate_message = gate_message
        if agent_invoked is not None:
            stg.agent_invoked = agent_invoked

        self.total_tokens += tokens
        self.total_iterations += iterations
        self.total_duration += duration
        self.current_stage = stage_name
        self.status = "failed"
        self.stop_reason = f"Stage '{stage_name}' failed: {error}"
        self.updated_at = time.time()

    def is_stage_completed(self, stage_name: str) -> bool:
        """Check if given stage has already completed successfully."""
        stg = self.stages.get(stage_name)
        return stg is not None and stg.status == "completed"
