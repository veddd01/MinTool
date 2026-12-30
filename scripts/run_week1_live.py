"""Run and score the Week 1 hand-written tasks against a configured live LLM endpoint.

Usage:
    python -m scripts.run_week1_live
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

from agents import OpenAICompatLLMClient, ToolUseAgent, TrajectoryLogger
from configs.loader import REPO_ROOT, load_config
from eval.runner import evaluate_agent, format_summary
from mcp_layer import MCPManager
from tasks.fixtures import seed_workspace
from tasks.schema import load_tasks


async def main() -> int:
    cfg = load_config()
    if not cfg.model.name:
        raise SystemExit(
            "MODEL_NAME is not configured. Copy .env.example to .env and set VLLM_BASE_URL / MODEL_NAME."
        )

    tasks = load_tasks(REPO_ROOT / "tasks" / "handwritten_week1.json")
    sandbox_dir = seed_workspace(cfg.sandbox.resolve_workspace_dir())
    llm = OpenAICompatLLMClient(cfg.model)
    logger = TrajectoryLogger(cfg.agent.trajectory_dir, cfg.logging)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report_path = REPO_ROOT / "eval" / "reports" / f"week1_live_{stamp}.json"

    print(f"Running {len(tasks)} Week 1 tasks against model={cfg.model.name} ({cfg.model.base_url})\n")
    async with MCPManager(sandbox_dir=sandbox_dir) as manager:
        await manager.start_all(cfg.mcp.servers)
        agent = ToolUseAgent(llm, manager, max_turns=cfg.agent.max_turns, trajectory_logger=logger)
        summary = await evaluate_agent(
            agent,
            tasks,
            workspace_dir=sandbox_dir,
            report_path=report_path,
            run_info={"model": cfg.model.name, "suite": "week1"},
        )

    print(format_summary(summary))
    print(f"\nReport saved to {report_path}")
    return 0 if summary.answer_passed == summary.total_tasks else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
