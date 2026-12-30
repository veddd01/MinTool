# MinTool

A team of LLM agents that discovers tools at runtime over MCP, builds new MCP servers when none fit, and improves through RL fine-tuning.

Status: Week 2 Autonomous MCP Tool Builder implemented (118 tests passing; 6 Docker integration tests marked `-m docker`); awaiting live LLM endpoint & Docker host verification. See [status.md](status.md).

## Setup

```bash
uv sync --group dev
cp .env.example .env   # set VLLM_BASE_URL and MODEL_NAME
docker build -t mintool-sandbox:latest sandbox/
uv run pytest
```

## Files for generated servers

Put task data in `sandbox_workspace/inputs/` and name it in the task's `input_files`. Only those files are mounted, read-only, at `/workspace/inputs/`. The one writable mount is `/workspace/outputs/`, stored under `sandbox_workspace/outputs/generated_server_results/`. A server with file access is unregistered when its task ends.

## Live evaluation

```bash
python -m scripts.run_week1_live   # tool-use tasks
python -m scripts.run_week2_live   # builder tasks, needs Docker
```

Reports are saved to `eval/reports/`. Answer checks match expected text and numbers, so review failures and borderline passes by hand.

## Security limitations

- The output folder has no disk quota and is world-writable on Linux so the container user can use it.
- Untrusted or LLM-generated code must run with the Docker backend. `auto` fails if Docker is unavailable.
- The `subprocess` backend is for trusted code only. It is not a sandbox.
- The AST checker is a lint-style filter, not a security boundary.
- MCP servers run on the host as your user. Do not register generated or third-party servers without OS-level isolation.
