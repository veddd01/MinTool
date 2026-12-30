"""Agents package: LLM client, trajectory logging, tool-use, and autonomous MCP builder agents."""

from agents.discovery import DiscoveryReport, ToolDiscoveryAgent, ToolMatch
from agents.gap_detector import CapabilitySpec, GapDecision, GapDetectorAgent, SmokeTestCase, ToolSpec
from agents.llm_client import LLMResponse, NormalizedToolCall, OpenAICompatLLMClient
from agents.orchestrator import BuilderOrchestrator, OrchestratorResult
from agents.server_builder import BuildArtifact, ServerBuilderAgent
from agents.tool_user import ChatClient, ToolUseAgent
from agents.trajectory import ToolCallRecord, Trajectory, TrajectoryLogger, redact_secrets
from agents.validator import ServerValidatorAgent, ValidationReport

__all__ = [
    "BuildArtifact",
    "BuilderOrchestrator",
    "CapabilitySpec",
    "ChatClient",
    "DiscoveryReport",
    "GapDecision",
    "GapDetectorAgent",
    "LLMResponse",
    "NormalizedToolCall",
    "OpenAICompatLLMClient",
    "OrchestratorResult",
    "ServerBuilderAgent",
    "ServerValidatorAgent",
    "SmokeTestCase",
    "ToolCallRecord",
    "ToolDiscoveryAgent",
    "ToolMatch",
    "ToolSpec",
    "ToolUseAgent",
    "Trajectory",
    "TrajectoryLogger",
    "ValidationReport",
    "redact_secrets",
]
