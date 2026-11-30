"""
devfactory/agents/requirements.py
=================================
Requirements Analyst Agent: transforms raw product goals into structured RequirementsDoc.
"""

from config import DEFAULT_MODEL
from devfactory.agents.base import AgentSpec, BaseAgent


def create_requirements_agent(model: str = DEFAULT_MODEL) -> BaseAgent:
    spec = AgentSpec(
        name="RequirementsAgent",
        system_prompt_path="devfactory/prompts/requirements.md",
        allowed_tools=["read_file", "create_file", "update_plan"],
        writable_dirs=["artifacts"],
        model=model,
        expected_artifact_type="requirements"
    )
    return BaseAgent(spec)
