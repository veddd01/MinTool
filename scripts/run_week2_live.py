"""Run and score the Week 2 builder tasks against a live LLM endpoint. Requires Docker.

Usage:
    python -m scripts.run_week2_live
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

from agents import (
    BuilderOrchestrator,
    GapDetectorAgent,
    OpenAICompatLLMClient,
    ServerBuilderAgent,
    ServerValidatorAgent,
    ToolDiscoveryAgent,
    ToolUseAgent,
    TrajectoryLogger,
)
from configs.loader import REPO_ROOT, load_config
from eval.runner import evaluate_tasks, format_summary
from mcp_layer import MCPManager
from sandbox import docker_available
from tasks.fixtures import seed_workspace
from tasks.schema import load_tasks


async def main() -> int:
    cfg = load_config()
    if not cfg.model.name:
        raise SystemExit("MODEL_NAME is not configured. Set VLLM_BASE_URL / MODEL_NAME in .env.")
    if not docker_available():
        raise SystemExit("Docker is required: generated servers only run inside containers.")

    tasks = load_tasks(REPO_ROOT / "tasks" / "builder_week2.json")
    sandbox_dir = seed_workspace(cfg.sandbox.resolve_workspace_dir())
    llm = OpenAICompatLLMClient(cfg.model)
    # Specs and whole server files can exceed the default completion limit.
    builder_llm = OpenAICompatLLMClient(
        cfg.model.model_copy(update={"max_tokens": max(cfg.model.max_tokens, 4096)})
    )
    logger = TrajectoryLogger(cfg.agent.trajectory_dir, cfg.logging)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report_path = REPO_ROOT / "eval" / "reports" / f"week2_live_{stamp}.json"

    print(f"Running {len(tasks)} builder tasks against model={cfg.model.name}\n")
    async with MCPManager(sandbox_dir=sandbox_dir, docker_image=cfg.sandbox.docker_image) as manager:
        await manager.start_all(cfg.mcp.servers)
        orchestrator = BuilderOrchestrator(
            manager,
            ToolDiscoveryAgent(manager),
            GapDetectorAgent(builder_llm),
            ServerBuilderAgent(builder_llm, cfg.builder.resolve_generated_dir()),
            ServerValidatorAgent(
                docker_image=cfg.sandbox.docker_image,
                call_timeout_seconds=cfg.builder.validation_timeout_seconds,
            ),
            ToolUseAgent(llm, manager, max_turns=cfg.agent.max_turns, trajectory_logger=logger),
            max_repair_attempts=cfg.builder.max_repair_attempts,
        )
        summary = await evaluate_tasks(
            orchestrator,
            tasks,
            workspace_dir=sandbox_dir,
            report_path=report_path,
            run_info={"model": cfg.model.name, "suite": "week2_builder"},
        )

    print(format_summary(summary))
    print(f"\nReport saved to {report_path}")
    return 0 if summary.answer_passed == summary.total_tasks else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
