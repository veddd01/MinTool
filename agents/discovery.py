"""Tool Discovery Agent: finds relevant registered MCP tools for a given task."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from mcp_layer.manager import MCPManager, RegisteredTool

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "the",
        "this",
        "to",
        "use",
        "with",
    }
)


def _tokenize(text: str) -> set[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return {tok for tok in _TOKEN_RE.findall(spaced.lower()) if tok not in _STOPWORDS and len(tok) > 1}


@dataclass(frozen=True)
class ToolMatch:
    tool: RegisteredTool
    score: float
    reason: str


@dataclass
class DiscoveryReport:
    task: str
    matches: list[ToolMatch] = field(default_factory=list)
    available_servers: list[str] = field(default_factory=list)
    total_tools: int = 0

    def to_summary_list(self, limit: int = 12) -> list[dict[str, object]]:
        """Compact JSON-serializable view suitable for GapDetectorAgent prompts."""
        return [
            {
                "name": m.tool.public_name,
                "server": m.tool.server_name,
                "description": m.tool.description,
                "parameters": list((m.tool.input_schema.get("properties") or {}).keys()),
                "score": round(m.score, 3),
                "reason": m.reason,
            }
            for m in self.matches[:limit]
        ]


class ToolDiscoveryAgent:
    """Ranks registered MCP tools against a task using deterministic lexical/schema overlap."""

    def __init__(self, mcp_manager: MCPManager, *, top_k: int = 10) -> None:
        self.mcp_manager = mcp_manager
        self.top_k = top_k

    async def discover(self, task: str, *, refresh: bool = False) -> DiscoveryReport:
        tools = await self.mcp_manager.list_tools(refresh=refresh)
        task_tokens = _tokenize(task)
        matches: list[ToolMatch] = []

        for tool in tools:
            name_tokens = _tokenize(tool.public_name) | _tokenize(tool.server_name)
            desc_tokens = _tokenize(tool.description)
            param_names = " ".join((tool.input_schema.get("properties") or {}).keys())
            param_tokens = _tokenize(param_names)

            name_hits = task_tokens & name_tokens
            desc_hits = (task_tokens & desc_tokens) - name_hits
            param_hits = (task_tokens & param_tokens) - name_hits - desc_hits

            raw_score = len(name_hits) * 3.0 + len(desc_hits) * 1.5 + len(param_hits) * 1.0
            denom = max(len(task_tokens), 1)
            score = raw_score / denom

            hit_parts: list[str] = []
            if name_hits:
                hit_parts.append(f"name/server={sorted(name_hits)}")
            if desc_hits:
                hit_parts.append(f"desc={sorted(desc_hits)}")
            if param_hits:
                hit_parts.append(f"params={sorted(param_hits)}")
            reason = ", ".join(hit_parts) if hit_parts else "no direct keyword overlap"
            matches.append(ToolMatch(tool=tool, score=score, reason=reason))

        matches.sort(key=lambda m: (-m.score, m.tool.public_name))
        return DiscoveryReport(
            task=task,
            matches=matches[: self.top_k],
            available_servers=list(self.mcp_manager.servers),
            total_tools=len(tools),
        )
