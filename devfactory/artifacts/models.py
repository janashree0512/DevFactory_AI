"""
devfactory/artifacts/models.py
==============================

Structured dataclasses for DevFactory AI artifacts across the SDLC:
- RequirementsDoc & Requirement
- DesignManifest
- TestReport
- ReviewReport & ReviewFinding
- AgentOutcome

Includes JSON serialization/deserialization helpers for persistent artifact storage.
"""

import json
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Requirement:
    """A single atomic functional or non-functional software requirement."""

    id: str
    title: str
    description: str
    priority: str = "P1"  # "P0" (Critical), "P1" (High), "P2" (Nice-to-have)
    acceptance_criteria: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Requirement":
        return cls(
            id=str(data.get("id", "")),
            title=str(data.get("title", "")),
            description=str(data.get("description", "")),
            priority=str(data.get("priority", "P1")),
            acceptance_criteria=list(data.get("acceptance_criteria", [])),
        )


@dataclass
class RequirementsDoc:
    """Complete product specification produced by Requirements Agent."""

    project_name: str
    summary: str
    requirements: list[Requirement] = field(default_factory=list)
    non_functional_requirements: list[Requirement] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    target_audience: str | None = None
    constraints: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_name": self.project_name,
            "summary": self.summary,
            "target_audience": self.target_audience,
            "constraints": list(self.constraints),
            "assumptions": list(self.assumptions),
            "requirements": [r.to_dict() for r in self.requirements],
            "non_functional_requirements": [r.to_dict() for r in self.non_functional_requirements],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RequirementsDoc":
        raw_reqs = data.get("requirements", [])
        parsed_reqs = [Requirement.from_dict(r) if isinstance(r, dict) else r for r in raw_reqs]
        raw_nfr = data.get("non_functional_requirements", [])
        parsed_nfr = [Requirement.from_dict(r) if isinstance(r, dict) else r for r in raw_nfr]
        return cls(
            project_name=str(data.get("project_name", "")),
            summary=str(data.get("summary", "")),
            requirements=parsed_reqs,
            non_functional_requirements=parsed_nfr,
            assumptions=list(data.get("assumptions", [])),
            target_audience=data.get("target_audience"),
            constraints=list(data.get("constraints", [])),
        )

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, json_str: str) -> "RequirementsDoc":
        return cls.from_dict(json.loads(json_str))


@dataclass
class DesignManifest:
    """Architectural plan and technical design produced by Design Agent."""

    modules: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    endpoints: list[str] = field(default_factory=list)
    data_models: list[str] = field(default_factory=list)
    requirement_map: dict[str, list[str]] = field(default_factory=dict)
    architecture_notes: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "modules": list(self.modules),
            "files": list(self.files),
            "endpoints": list(self.endpoints),
            "data_models": list(self.data_models),
            "requirement_map": {k: list(v) for k, v in self.requirement_map.items()},
            "architecture_notes": self.architecture_notes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DesignManifest":
        raw_map = data.get("requirement_map", {})
        parsed_map = {
            str(k): list(v) if isinstance(v, list) else [str(v)] for k, v in raw_map.items()
        }
        return cls(
            modules=list(data.get("modules", [])),
            files=list(data.get("files", [])),
            endpoints=list(data.get("endpoints", [])),
            data_models=list(data.get("data_models", [])),
            requirement_map=parsed_map,
            architecture_notes=data.get("architecture_notes"),
        )

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, json_str: str) -> "DesignManifest":
        return cls.from_dict(json.loads(json_str))


@dataclass
class TestReport:
    """Test verification results produced by Testing / Quality Agent."""

    __test__ = False  # Prevent pytest from collecting this model as a test case

    total: int = 0
    passed: int = 0
    failed: int = 0
    skipped: int = 0
    failures: list[dict[str, Any]] = field(default_factory=list)
    coverage: float = 0.0
    summary: str = ""
    disputed_tests: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "failures": list(self.failures),
            "coverage": self.coverage,
            "summary": self.summary,
            "disputed_tests": list(self.disputed_tests),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TestReport":
        return cls(
            total=int(data.get("total", 0)),
            passed=int(data.get("passed", 0)),
            failed=int(data.get("failed", 0)),
            skipped=int(data.get("skipped", 0)),
            failures=list(data.get("failures", [])),
            coverage=float(data.get("coverage", 0.0)),
            summary=str(data.get("summary", "")),
            disputed_tests=list(data.get("disputed_tests", [])),
        )

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, json_str: str) -> "TestReport":
        return cls.from_dict(json.loads(json_str))


@dataclass
class ReviewFinding:
    """Individual code review feedback finding."""

    id: str
    severity: str  # "critical", "major", "minor", "info"
    category: str  # "security", "correctness", "performance", "style"
    description: str
    file: str | None = None
    line: int | None = None
    recommendation: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ReviewFinding":
        return cls(
            id=str(data.get("id", "")),
            severity=str(data.get("severity", "info")),
            category=str(data.get("category", "general")),
            description=str(data.get("description", "")),
            file=data.get("file"),
            line=data.get("line"),
            recommendation=data.get("recommendation"),
        )


@dataclass
class ReviewReport:
    """Code and architecture review report produced by Review Agent."""

    verdict: str = "pass"  # "pass", "fail", "needs_revision"
    summary: str = ""
    findings: list[ReviewFinding] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "summary": self.summary,
            "findings": [f.to_dict() for f in self.findings],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ReviewReport":
        raw_findings = data.get("findings", [])
        parsed_findings = [
            ReviewFinding.from_dict(f) if isinstance(f, dict) else f for f in raw_findings
        ]
        return cls(
            verdict=str(data.get("verdict", "pass")),
            summary=str(data.get("summary", "")),
            findings=parsed_findings,
        )

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, json_str: str) -> "ReviewReport":
        return cls.from_dict(json.loads(json_str))


@dataclass
class AgentOutcome:
    """Standard execution result returned by every DevFactory Agent."""

    success: bool
    artifacts: dict[str, Any] = field(default_factory=dict)
    tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    iterations: int = 0
    correction_attempts: int = 0
    tool_calls: int = 0
    tool_calls_by_tool: dict[str, int] = field(default_factory=dict)
    duration: float = 0.0
    error: str | None = None
    per_file_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "artifacts": self.artifacts,
            "tokens": self.tokens,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "iterations": self.iterations,
            "correction_attempts": self.correction_attempts,
            "tool_calls": self.tool_calls,
            "tool_calls_by_tool": dict(self.tool_calls_by_tool),
            "duration": self.duration,
            "error": self.error,
            "per_file_metrics": self.per_file_metrics,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AgentOutcome":
        return cls(
            success=bool(data.get("success", False)),
            artifacts=dict(data.get("artifacts", {})),
            tokens=int(data.get("tokens", 0)),
            prompt_tokens=int(data.get("prompt_tokens", 0)),
            completion_tokens=int(data.get("completion_tokens", 0)),
            iterations=int(data.get("iterations", 0)),
            correction_attempts=int(data.get("correction_attempts", 0)),
            tool_calls=int(data.get("tool_calls", 0)),
            tool_calls_by_tool=dict(data.get("tool_calls_by_tool", {})),
            duration=float(data.get("duration", 0.0)),
            error=data.get("error"),
            per_file_metrics=dict(data.get("per_file_metrics", {})),
        )
