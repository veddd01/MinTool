# MinTool

[![Tests](https://github.com/veddd01/MinTool/actions/workflows/tests.yml/badge.svg)](https://github.com/veddd01/MinTool/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**MinTool is an MCP-based LLM tool-orchestration framework.** It connects an OpenAI-compatible language model to tools exposed by configured [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) servers. The current implementation discovers and validates server tools, exposes them through function calling, routes tool invocations, and records execution trajectories.

The longer-term goal is to let agents identify missing capabilities, build and validate new MCP servers, collaborate on tasks, and learn from evaluated trajectories. Those builder, multi-agent, and training capabilities are **planned work**, not part of the current implementation.

> **Current status:** Week 1 foundations and hardening are implemented. The test suite contains 63 tests, and the GitHub Actions workflow passed on Ubuntu and Windows for the current main-branch hardening commit. Docker runtime verification remains outstanding. See [status.md](status.md) for the development checklist.

## What is implemented

- **MCP tool management:** starts configured stdio MCP servers, discovers their tools, refreshes tool definitions, and supports registering an additional server at runtime.
- **LLM tool use:** runs a multi-turn tool-calling loop through an OpenAI-compatible Chat Completions endpoint.
- **Schema validation:** converts MCP input schemas to OpenAI function-tool definitions and validates arguments with JSON Schema before dispatch.
- **Error handling:** returns malformed-argument, schema-validation, and tool-execution errors to the model so it can attempt recovery.
- **Built-in tool servers:** calculator, filesystem, text, CSV, and read-only SQLite utilities.
- **Execution records:** saves task messages, tool calls, outcomes, latency, and summary metrics as JSON and JSONL; optional Weights & Biases logging is supported.
- **Execution hardening:** includes a Docker-based Python code runner, an AST lint-style checker, filesystem path confinement, input-size limits, regex timeouts, and best-effort secret redaction for saved trajectories.

## Architecture

```mermaid
flowchart TD
    U[User task] --> A[ToolUseAgent]
    A <--> L[OpenAI-compatible LLM]
    A --> M[MCPManager]
    M --> C[Calculator MCP server]
    M --> F[Files MCP server]
    M --> T[Text utilities MCP server]
    M --> CSV[CSV tools MCP server]
    M --> SQL[SQLite tools MCP server]
    A --> TL[TrajectoryLogger]
    R[DockerRunner] -. "separate code-execution component" .-> S[Isolated Python container]
```

The current request path is:

1. `MCPManager` starts the configured MCP servers and obtains their tool definitions.
2. `mcp_layer.schema` converts the input schemas into OpenAI-compatible function tools.
3. `ToolUseAgent` sends the task and tool catalogue to the configured LLM.
4. The agent validates tool-call arguments through `MCPManager`, dispatches calls to the owning server, and sends results back to the model.
5. `TrajectoryLogger` records the interaction and tool-call metrics.

**Important execution boundary:** `DockerRunner` is a separate component for executing Python code in a container. It is not currently the process-isolation layer for `MCPManager`; MCP server processes are still launched on the host.

## Built-in MCP tools

| Server | Tools | Purpose |
|---|---|---|
| `calculator` | `calculate`, `convert_units` | Safe AST-based arithmetic and unit conversions |
| `files` | `list_files`, `read_file`, `write_file` | UTF-8 file operations confined to the sandbox workspace |
| `text_utils` | `regex_search`, `word_count`, `convert_case` | Regex matching, text statistics, and case conversion |
| `csv_tools` | `csv_summary`, `column_stats`, `filter_rows`, `group_by_agg` | CSV inspection, filtering, statistics, and aggregation |
| `sqlite_tools` | `list_tables`, `describe_table`, `run_query` | SQLite schema inspection and read-only queries |

The filesystem and CSV tools enforce a 10 MiB file-size limit. Regex search runs in a separate Python process with input, match-output, and execution-time limits. SQLite connections use read-only mode and enable `query_only`.

## Repository layout

```text
.
├── agents/        # OpenAI-compatible client, tool-use agent, trajectories
├── api/           # Reserved for API entry points
├── configs/       # YAML configuration and environment overrides
├── eval/          # Evaluation reports (implementation planned)
├── mcp_layer/     # MCP server lifecycle, routing, schema conversion
├── rewards/       # Reward components (implementation planned)
├── sandbox/       # AST checks and Docker/trusted-subprocess runners
├── servers/       # Built-in MCP tool servers
├── tasks/         # Fixtures and initial hand-written tasks
├── tests/         # Unit and integration tests
└── training/      # Training pipeline (implementation planned)
```

## Requirements

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/) for dependency and environment management
- An OpenAI-compatible Chat Completions endpoint with tool/function-calling support to run the live agent
- Docker Engine only when using the Docker code-execution backend

## Setup

Clone the repository and install the project with its locked dependencies:

```bash
git clone https://github.com/veddd01/MinTool.git
cd MinTool
uv sync --locked --group dev
```

Create a local environment file:

**macOS / Linux**

```bash
cp .env.example .env
```

**Windows PowerShell**

```powershell
Copy-Item .env.example .env
```

Edit `.env` and configure the model endpoint:

```dotenv
VLLM_BASE_URL=http://localhost:8000/v1
MODEL_NAME=your-model-name
OPENAI_API_KEY=
SANDBOX_DIR=./sandbox_workspace
SANDBOX_BACKEND=auto
```

- `VLLM_BASE_URL` is the base URL of your OpenAI-compatible endpoint.
- `MODEL_NAME` is the model identifier expected by that endpoint.
- `OPENAI_API_KEY` is optional for local endpoints that do not require authentication. Set it when your provider requires a key.
- `SANDBOX_DIR` controls the workspace used by the filesystem and CSV tools.
- `SANDBOX_BACKEND` accepts `auto`, `docker`, or `subprocess`. See [Security](#security) before changing it.

The configuration loader reads `configs/default.yaml` and applies supported environment-variable overrides. The default MCP configuration starts all five built-in servers.

## Build the Docker code-execution image

This image is used by `DockerRunner`; it does **not** mean that MCP servers are currently launched inside Docker.

```bash
docker build -t mintool-sandbox:latest sandbox/
```

The Docker runner applies container restrictions including a non-root user, dropped Linux capabilities, no network access, a read-only root filesystem, resource limits, and a restricted temporary filesystem.

## Run the agent

The repository currently exposes the agent as Python components rather than a packaged command-line interface. The following is a minimal example you can save as `run_agent.py` in the repository root:

```python
import asyncio

from agents import OpenAICompatLLMClient, ToolUseAgent, TrajectoryLogger
from configs.loader import load_config
from mcp_layer import MCPManager


async def main() -> None:
    config = load_config()

    if not config.model.name:
        raise RuntimeError(
            "Set MODEL_NAME in .env or configs/default.yaml before running the agent."
        )

    llm = OpenAICompatLLMClient(config.model)
    trajectory_logger = TrajectoryLogger(
        config.agent.trajectory_dir,
        config.logging,
    )

    workspace = config.sandbox.resolve_workspace_dir()

    async with MCPManager(sandbox_dir=workspace) as manager:
        await manager.start_all(config.mcp.servers)

        agent = ToolUseAgent(
            llm,
            manager,
            max_turns=config.agent.max_turns,
            trajectory_logger=trajectory_logger,
        )

        trajectory = await agent.run(
            "Calculate sqrt(144) + 3.5 * 8, then convert 10 miles to kilometers."
        )
        print(trajectory.final_answer or "The agent did not return a final answer.")


if __name__ == "__main__":
    asyncio.run(main())
```

Run it with:

```bash
uv run python run_agent.py
```

The configured endpoint must support the tool/function-calling format used by the OpenAI-compatible Chat Completions API.

## Tests and CI

Run the test suite locally:

```bash
uv run pytest -v
```

The GitHub Actions workflow at [`.github/workflows/tests.yml`](.github/workflows/tests.yml) runs the test suite on:

- `ubuntu-latest`
- `windows-latest`
- Python 3.13

The current suite covers MCP server discovery and routing, schema validation, agent-loop behavior, trajectory logging and redaction, built-in tools, filesystem boundaries, regex timeouts, and sandbox-runner behavior.

The Docker runner tests currently use mocks for Docker CLI behavior. A successful CI run does not replace building the image and exercising a real Docker container.

## Security

MinTool includes several defense-in-depth measures, but it is not yet a secure host for arbitrary third-party MCP servers.

- **Untrusted Python code:** use the Docker backend. The `auto` backend fails closed when Docker is unavailable; it does not silently fall back to subprocess execution.
- **Trusted subprocess backend:** `backend="subprocess"` executes with the current user's operating-system permissions. It is for trusted code only and is **not a security sandbox**.
- **AST checker:** this is a conservative lint-style filter. AST checks can be bypassed and must not be treated as a security boundary.
- **MCP server processes:** `MCPManager` currently launches stdio MCP servers as host subprocesses. Do not register generated or untrusted third-party servers until process-level OS/container isolation is implemented.
- **Trajectory redaction:** saved trajectories receive best-effort secret redaction. Review recorded data before sharing it or using it for training; redaction is not a guarantee that every secret or personal datum is removed.
- **Credentials:** keep real credentials in `.env` or a secret manager, never commit them, and pass server-specific environment variables explicitly only when required.

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| Week 1 — Foundations | MCP manager, built-in servers, prompted tool-use loop, logging, tests, and initial hardening | Implemented; live LLM and real Docker verification remain separate checks |
| Week 2 — Tasks, Evaluation & Builder | Task generation/splits, evaluation harness, and autonomous MCP server generation and validation | Planned |
| Week 3 — Collaboration & SFT | Multi-agent coordination and supervised fine-tuning pipeline | Planned |
| Week 4 — RL & Release | Reward design, reinforcement-learning experiments (including GRPO), benchmarking, and release preparation | Planned |

## License

MinTool is released under the [MIT License](LICENSE).
