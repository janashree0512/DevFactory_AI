"""
devfactory/orchestrator - Pipeline orchestration, quality gates, and state tracking.
"""

from devfactory.orchestrator.gates import (
    GateResult,
    evaluate_gate_g1,
    evaluate_gate_g2,
    evaluate_gate_g3,
    evaluate_gate_g4,
    evaluate_gate_g5,
    evaluate_gate_g6,
)
from devfactory.orchestrator.state import PIPELINE_STAGES, STAGES, PipelineState, StageState
from devfactory.orchestrator.traceability import build_traceability_matrix


def __getattr__(name: str):
    if name in {"FactoryPipeline", "PipelineConfig"}:
        from devfactory.orchestrator.pipeline import FactoryPipeline, PipelineConfig

        if name == "FactoryPipeline":
            return FactoryPipeline
        return PipelineConfig
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "GateResult",
    "evaluate_gate_g1",
    "evaluate_gate_g2",
    "evaluate_gate_g3",
    "evaluate_gate_g4",
    "evaluate_gate_g5",
    "evaluate_gate_g6",
    "PipelineState",
    "StageState",
    "STAGES",
    "PIPELINE_STAGES",
    "build_traceability_matrix",
    "FactoryPipeline",
    "PipelineConfig",
]
