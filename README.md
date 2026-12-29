# MinTool

A team of LLM agents that discovers tools at runtime over MCP, builds new MCP servers when none fit, and improves through RL fine-tuning.

Status: Week 1 core complete (63 tests passing); awaiting live LLM endpoint & Docker verification. See [status.md](status.md).

## Setup

```bash
uv sync --group dev
cp .env.example .env   # set VLLM_BASE_URL and MODEL_NAME
docker build -t mintool-sandbox:latest sandbox/
uv run pytest
```

## Security limitations

- Untrusted or LLM-generated code must run with the Docker backend. `auto` fails if Docker is unavailable.
- The `subprocess` backend is for trusted code only. It is not a sandbox.
- The AST checker is a lint-style filter, not a security boundary.
- MCP servers run on the host as your user. Do not register generated or third-party servers without OS-level isolation.
