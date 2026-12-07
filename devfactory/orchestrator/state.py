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
from typing import Any, Optional, Union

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


def _merge_tool_counts(dst: dict[str, int], src: dict[str, int] | None) -> None:
    """Merge tool call counts from src into dst in place."""
    if not src:
        return
    for name, count in src.items():
        dst[name] = dst.get(name, 0) + int(count)


_STAGE_ARTIFACT_FILES: dict[str, tuple[str, ...]] = {
    "requirements": ("artifacts/requirements.md", "artifacts/requirements.json"),
    "design": ("artifacts/design.md", "artifacts/manifest.json"),
    "development": ("project/requirements.txt",),
    "testing": ("artifacts/test_report.json",),
    "debugging": ("artifacts/test_report.json", "artifacts/disputes.json"),
    "review": ("artifacts/review.json", "artifacts/review.md"),
    "documentation": ("project/README.md",),
}

_STAGE_ARTIFACT_DIRS: dict[str, tuple[str, ...]] = {
    "development": ("project/src",),
    "testing": ("project/tests",),
    "debugging": ("project/src",),
    "documentation": ("project/docs",),
}


def collect_stage_artifact_paths(run_dir: Path, stage_name: str) -> list[str]:
    """Return existing relative artifact/output paths produced for a stage."""
    found: list[str] = []
    seen: set[str] = set()
    for rel in _STAGE_ARTIFACT_FILES.get(stage_name, ()):
        if (run_dir / rel).is_file() and rel not in seen:
            seen.add(rel)
            found.append(rel)
    for dir_rel in _STAGE_ARTIFACT_DIRS.get(stage_name, ()):
        target_dir = run_dir / dir_rel
        if target_dir.is_dir():
            for child in sorted(target_dir.rglob("*")):
                if not child.is_file():
                    continue
                if any(
                    part in {".venv", "venv", "__pycache__", ".pytest_cache"}
                    for part in child.parts
                ):
                    continue
                rel = str(child.relative_to(run_dir)).replace("\\", "/")
                if rel not in seen:
                    seen.add(rel)
                    found.append(rel)
    return found


@dataclass
class StageState:
    """State tracking for a single pipeline stage."""

    name: str
    status: str = (
        "pending"  # "pending", "in_progress", "completed", "failed", "skipped", "paused_quota"
    )
    attempts: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tokens: int = 0
    iterations: int = 0
    correction_attempts: int = 0
    tool_calls: int = 0
    tool_calls_by_tool: dict[str, int] = field(default_factory=dict)
    duration: float = 0.0
    gate_name: str | None = None
    gate_passed: bool | None = None
    gate_message: str | None = None
    error: str | None = None
    agent_invoked: bool = False
    reused: bool = False
    model: str = ""
    artifact_status: str = "none"  # "none", "draft", "passed"
    draft_artifacts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "attempts": self.attempts,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "tokens": self.tokens,
            "iterations": self.iterations,
            "correction_attempts": self.correction_attempts,
            "tool_calls": self.tool_calls,
            "tool_calls_by_tool": dict(self.tool_calls_by_tool),
            "duration": round(self.duration, 4),
            "gate_name": self.gate_name,
            "gate_passed": self.gate_passed,
            "gate_message": self.gate_message,
            "error": self.error,
            "agent_invoked": self.agent_invoked,
            "reused": self.reused,
            "model": self.model,
            "artifact_status": self.artifact_status,
            "draft_artifacts": list(self.draft_artifacts),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StageState":
        return cls(
            name=str(data.get("name", "")),
            status=str(data.get("status", "pending")),
            attempts=int(data.get("attempts", 0)),
            prompt_tokens=int(data.get("prompt_tokens", 0)),
            completion_tokens=int(data.get("completion_tokens", 0)),
            tokens=int(data.get("tokens", 0)),
            iterations=int(data.get("iterations", 0)),
            correction_attempts=int(data.get("correction_attempts", 0)),
            tool_calls=int(data.get("tool_calls", 0)),
            tool_calls_by_tool=dict(data.get("tool_calls_by_tool", {})),
            duration=float(data.get("duration", 0.0)),
            gate_name=data.get("gate_name"),
            gate_passed=data.get("gate_passed"),
            gate_message=data.get("gate_message"),
            error=data.get("error"),
            agent_invoked=bool(data.get("agent_invoked", False)),
            reused=bool(data.get("reused", False)),
            model=str(data.get("model", "") or ""),
            artifact_status=str(data.get("artifact_status", "none") or "none"),
            draft_artifacts=list(data.get("draft_artifacts", []) or []),
        )


def compute_validation_status(
    state_source: Union[dict[str, Any], "PipelineState"],
) -> dict[str, Any]:
    """
    Distinguish clearly between artifact creation, startup verification, test passing,
    and full end-to-end validation so unverified files are never reported as working.
    """
    if isinstance(state_source, PipelineState):
        status = str(state_source.status).lower()
        stages_map: dict[str, Any] = {k: v.to_dict() for k, v in state_source.stages.items()}
    elif isinstance(state_source, dict):
        status = str(state_source.get("status", "")).lower()
        stages_map = dict(state_source.get("stages", {}) or {})
    else:
        status = ""
        stages_map = {}

    def _stg(name: str) -> dict[str, Any]:
        val = stages_map.get(name, {})
        return val if isinstance(val, dict) else {}

    req_s = _stg("requirements")
    des_s = _stg("design")
    dev_s = _stg("development")
    tst_s = _stg("testing")
    dbg_s = _stg("debugging")
    rev_s = _stg("review")
    doc_s = _stg("documentation")

    artifacts_generated = any(
        s.get("status") == "completed" or bool(s.get("draft_artifacts"))
        for s in (req_s, des_s, dev_s, tst_s, dbg_s, rev_s, doc_s)
    )
    startup_verified = dev_s.get("status") == "completed" and dev_s.get("gate_passed") is True
    tests_passed = (tst_s.get("status") == "completed" and tst_s.get("gate_passed") is True) or (
        dbg_s.get("status") == "completed" and dbg_s.get("gate_passed") is True
    )
    review_ok = rev_s.get("status") == "completed" and rev_s.get("gate_passed") is True
    docs_ok = doc_s.get("status") == "completed" and doc_s.get("gate_passed") is True
    fully_validated = bool(
        status == "completed"
        and req_s.get("gate_passed") is True
        and des_s.get("gate_passed") is True
        and startup_verified
        and tests_passed
        and review_ok
        and docs_ok
    )

    if fully_validated:
        verdict = "FULLY VALIDATED"
    elif tests_passed:
        verdict = "TESTS PASSED"
    elif startup_verified:
        verdict = "STARTUP VERIFIED"
    elif artifacts_generated:
        verdict = "ARTIFACTS GENERATED (UNVALIDATED)"
    else:
        verdict = "NOT VALIDATED"

    return {
        "artifacts_generated": artifacts_generated,
        "startup_verified": startup_verified,
        "tests_passed": tests_passed,
        "fully_validated": fully_validated,
        "verdict_label": verdict,
    }


@dataclass
class PipelineState:
    """Global execution state for a factory run."""

    run_id: str
    idea: str
    status: str = "in_progress"  # "in_progress", "completed", "failed", "stopped_budget", "stopped_approval", "paused_quota", "interrupted", "cancelled"
    current_stage: str = "requirements"
    stages: dict[str, StageState] = field(default_factory=dict)
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    total_iterations: int = 0
    total_correction_attempts: int = 0
    total_tool_calls: int = 0
    total_duration: float = 0.0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    heartbeat_at: float = field(default_factory=time.time)
    stop_reason: str | None = None
    model_routing: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        normalized: dict[str, StageState] = {}
        for stg in PIPELINE_STAGES:
            if stg in self.stages and isinstance(self.stages[stg], StageState):
                normalized[stg] = self.stages[stg]
            else:
                normalized[stg] = StageState(name=stg)
        self.stages = normalized

    def recompute_totals(self) -> None:
        """Recompute run-wide totals strictly from canonical STAGES."""
        canonical = [self.stages[stg] for stg in STAGES if stg in self.stages]
        self.total_prompt_tokens = sum(s.prompt_tokens for s in canonical)
        self.total_completion_tokens = sum(s.completion_tokens for s in canonical)
        self.total_tokens = sum(s.tokens for s in canonical)
        self.total_iterations = sum(s.iterations for s in canonical)
        self.total_correction_attempts = sum(s.correction_attempts for s in canonical)
        self.total_tool_calls = sum(s.tool_calls for s in canonical)
        self.total_duration = round(sum(s.duration for s in canonical), 4)

    def get_validation_status(self) -> dict[str, Any]:
        """Return explicit milestone booleans distinguishing artifacts, startup, tests, and full validation."""
        return compute_validation_status(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "idea": self.idea,
            "status": self.status,
            "current_stage": self.current_stage,
            "validation_status": self.get_validation_status(),
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_tokens,
            "total_iterations": self.total_iterations,
            "total_correction_attempts": self.total_correction_attempts,
            "total_tool_calls": self.total_tool_calls,
            "total_duration": round(self.total_duration, 4),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "heartbeat_at": self.heartbeat_at,
            "stop_reason": self.stop_reason,
            "model_routing": dict(self.model_routing),
            "stages": {k: v.to_dict() for k, v in self.stages.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PipelineState":
        raw_stages = data.get("stages", {})
        parsed_stages = {
            k: StageState.from_dict({**v, "name": v.get("name") or k}) if isinstance(v, dict) else v
            for k, v in raw_stages.items()
            if k in STAGES
        }
        # Migrate legacy merged 'testing_debugging' gate/status metadata cleanly without inventing tokens
        if "testing_debugging" in raw_stages and "testing" not in parsed_stages:
            td = raw_stages["testing_debugging"]
            if isinstance(td, dict):
                parsed_stages["testing"] = StageState.from_dict({**td, "name": "testing"})
                if td.get("gate_passed") is True and "debugging" not in parsed_stages:
                    parsed_stages["debugging"] = StageState(
                        name="debugging",
                        status="skipped",
                        gate_name=td.get("gate_name") or "G4",
                        gate_passed=True,
                        gate_message="Debugging skipped: zero test failures",
                        agent_invoked=False,
                    )
        return cls(
            run_id=str(data.get("run_id", "")),
            idea=str(data.get("idea", "")),
            status=str(data.get("status", "in_progress")),
            current_stage=str(data.get("current_stage", "requirements")),
            stages=parsed_stages,
            total_prompt_tokens=int(data.get("total_prompt_tokens", 0)),
            total_completion_tokens=int(data.get("total_completion_tokens", 0)),
            total_tokens=int(data.get("total_tokens", 0)),
            total_iterations=int(data.get("total_iterations", 0)),
            total_correction_attempts=int(data.get("total_correction_attempts", 0)),
            total_tool_calls=int(data.get("total_tool_calls", 0)),
            total_duration=float(data.get("total_duration", 0.0)),
            created_at=float(data.get("created_at", time.time())),
            updated_at=float(data.get("updated_at", time.time())),
            heartbeat_at=float(data.get("heartbeat_at", data.get("updated_at", time.time()))),
            stop_reason=data.get("stop_reason"),
            model_routing=dict(data.get("model_routing", {}) or {}),
        )

    def save(self, store: ArtifactStore) -> Path:
        """Persist state.json into the run folder."""
        self.recompute_totals()
        now = time.time()
        self.updated_at = now
        self.heartbeat_at = now
        store.run_dir.mkdir(parents=True, exist_ok=True)
        target_path = store.run_dir / "state.json"
        tmp_path = store.run_dir / "state.json.tmp"
        tmp_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        tmp_path.replace(target_path)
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

    def mark_stage_start(self, stage_name: str, model: str | None = None) -> None:
        """Record beginning of stage execution."""
        if stage_name not in self.stages:
            self.stages[stage_name] = StageState(name=stage_name)
        stg = self.stages[stage_name]
        stg.status = "in_progress"
        stg.attempts += 1
        stg.artifact_status = "none"
        stg.draft_artifacts = []
        if model:
            stg.model = model
        self.current_stage = stage_name
        self.updated_at = time.time()

    def add_partial_stage_metrics(
        self,
        stage_name: str,
        tokens: int = 0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        iterations: int = 0,
        correction_attempts: int = 0,
        tool_calls: int = 0,
        tool_calls_by_tool: dict[str, int] | None = None,
        duration: float = 0.0,
        agent_invoked: bool | None = None,
    ) -> None:
        """Accumulate partial metrics (e.g. from an interrupted stage attempt)."""
        if stage_name not in self.stages:
            self.stages[stage_name] = StageState(name=stage_name)
        stg = self.stages[stage_name]
        stg.prompt_tokens += prompt_tokens
        stg.completion_tokens += completion_tokens
        stg.tokens += tokens
        stg.iterations += iterations
        stg.correction_attempts += correction_attempts
        stg.tool_calls += tool_calls
        _merge_tool_counts(stg.tool_calls_by_tool, tool_calls_by_tool)
        stg.duration = round(stg.duration + duration, 4)
        if agent_invoked is not None:
            stg.agent_invoked = agent_invoked
        self.recompute_totals()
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
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        correction_attempts: int = 0,
        tool_calls: int = 0,
        tool_calls_by_tool: dict[str, int] | None = None,
        model: str | None = None,
    ) -> None:
        """Record successful completion of a stage and its quality gate."""
        if stage_name not in self.stages:
            self.stages[stage_name] = StageState(name=stage_name)
        stg = self.stages[stage_name]
        stg.status = "completed"
        stg.prompt_tokens += prompt_tokens
        stg.completion_tokens += completion_tokens
        stg.tokens += tokens
        stg.iterations += iterations
        stg.correction_attempts += correction_attempts
        stg.tool_calls += tool_calls
        _merge_tool_counts(stg.tool_calls_by_tool, tool_calls_by_tool)
        stg.duration = round(stg.duration + duration, 4)
        stg.gate_name = gate_name
        stg.gate_passed = gate_passed
        stg.gate_message = gate_message
        stg.error = None
        stg.agent_invoked = agent_invoked
        stg.reused = reused
        if model:
            stg.model = model
        if gate_passed is True:
            stg.artifact_status = "passed"
            stg.draft_artifacts = []

        self.recompute_totals()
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
        self.recompute_totals()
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
        self.recompute_totals()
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
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        correction_attempts: int = 0,
        tool_calls: int = 0,
        tool_calls_by_tool: dict[str, int] | None = None,
        model: str | None = None,
        draft_artifacts: list[str] | None = None,
    ) -> None:
        """Record failure of a stage or its quality gate."""
        if stage_name not in self.stages:
            self.stages[stage_name] = StageState(name=stage_name)
        stg = self.stages[stage_name]
        stg.status = "failed"
        stg.prompt_tokens += prompt_tokens
        stg.completion_tokens += completion_tokens
        stg.tokens += tokens
        stg.iterations += iterations
        stg.correction_attempts += correction_attempts
        stg.tool_calls += tool_calls
        _merge_tool_counts(stg.tool_calls_by_tool, tool_calls_by_tool)
        stg.duration = round(stg.duration + duration, 4)
        stg.error = error
        stg.gate_name = gate_name
        stg.gate_passed = False
        stg.gate_message = gate_message
        if agent_invoked is not None:
            stg.agent_invoked = agent_invoked
        if model:
            stg.model = model
        if draft_artifacts is not None:
            stg.draft_artifacts = list(draft_artifacts)
            stg.artifact_status = "draft" if stg.draft_artifacts else "none"

        self.recompute_totals()
        self.current_stage = stage_name
        self.status = "failed"
        self.stop_reason = f"Stage '{stage_name}' failed: {error}"
        self.updated_at = time.time()

    def mark_stage_paused_quota(
        self,
        stage_name: str,
        error: str,
        agent_invoked: bool | None = None,
        duration: float = 0.0,
        model: str | None = None,
        draft_artifacts: list[str] | None = None,
    ) -> None:
        """Record a recoverable pause due to Groq daily quota (TPD) exhaustion."""
        if stage_name not in self.stages:
            self.stages[stage_name] = StageState(name=stage_name)
        stg = self.stages[stage_name]
        stg.status = "paused_quota"
        stg.error = error
        if duration > 0.0:
            stg.duration = round(stg.duration + duration, 4)
        if stg.gate_passed is True:
            stg.gate_passed = False
        if agent_invoked is not None:
            stg.agent_invoked = agent_invoked
        if model:
            stg.model = model
        if draft_artifacts is not None:
            stg.draft_artifacts = list(draft_artifacts)
            stg.artifact_status = "draft" if stg.draft_artifacts else "none"

        self.recompute_totals()
        self.current_stage = stage_name
        self.status = "paused_quota"
        self.stop_reason = f"Stage '{stage_name}' paused (daily token quota): {error}"
        self.updated_at = time.time()

    def is_stage_completed(self, stage_name: str) -> bool:
        """Check if given stage has already completed successfully."""
        stg = self.stages.get(stage_name)
        return stg is not None and stg.status == "completed"
