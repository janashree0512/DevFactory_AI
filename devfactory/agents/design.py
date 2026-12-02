"""
devfactory/agents/design.py
===========================
System Architect Agent: converts requirements into architectural DesignManifest.
"""

from config import DEFAULT_MODEL
from devfactory.agents.base import AgentSpec, BaseAgent


def create_design_agent(model: str = DEFAULT_MODEL) -> BaseAgent:
    spec = AgentSpec(
        name="DesignAgent",
        system_prompt_path="devfactory/prompts/design.md",
        allowed_tools=["read_file", "create_file", "update_plan"],
        writable_dirs=["artifacts"],
        model=model,
        max_iterations=10,
        max_history_messages=16,
        expected_artifact_type="manifest"
    )
    return BaseAgent(spec)
