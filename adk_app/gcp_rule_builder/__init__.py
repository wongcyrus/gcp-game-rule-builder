"""Google ADK Web entrypoint package for gcp-game-rule-builder."""
from . import agent
from .agent import root_agent

__all__ = ["agent", "root_agent"]
