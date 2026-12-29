# MinTool — Project Status

A team of LLM agents that discovers tools at runtime over MCP, builds new MCP servers when none fit, and improves through RL fine-tuning.

**Current phase:** Week 1 — Foundations (core implementation complete & tested; awaiting live LLM endpoint + Docker)
**Last updated:** 2026-12-29

## Environment Notes
- `uv 0.12.13`, `Python 3.13.3`, `.venv/` created with `uv sync --group dev` (`mcp 2.3.0` — uses `MCPServer`, `input_schema`, `is_error`).
- **No Docker installed** on this Windows host — `sandbox/runner.py` includes `DockerRunner` + `sandbox/Dockerfile` and a restricted local `SubprocessRunner` for trusted code only (`backend: subprocess`); `backend: auto` now requires Docker.
- **No local NVIDIA GPU** (AMD Radeon integrated graphics) — LLM inference targets any OpenAI-compatible endpoint via `VLLM_BASE_URL` / `MODEL_NAME` (e.g., remote vLLM on Colab/Kaggle/cloud, OpenRouter, etc.). Training (Weeks 3–4) should run on a cloud/Kaggle GPU.
- Note: Running `uv run pytest` briefly hit a Rust allocator error on this host; `.\.venv\Scripts\python.exe -m pytest -v` ran cleanly (**63 passed**).

## Week 1 — Foundations
### Day 1 — Setup
- [x] Repo structure, `pyproject.toml`, `uv.lock`, `configs/`, `.env.example`
- [x] Run `uv sync --group dev` to create `.venv`
- [x] Config loader (`configs/loader.py`) with YAML + `.env` overrides
- [ ] Configure `.env` with a live OpenAI-compatible LLM endpoint (`VLLM_BASE_URL`, `MODEL_NAME`, optional `OPENAI_API_KEY`) and verify function calling
- [x] Local JSON/JSONL trajectory logging configured (with optional W&B when `WANDB_API_KEY` is set)

### Day 2 — Sandbox
- [x] `sandbox/Dockerfile` (no network, non-root, CPU/memory limits)
- [x] `sandbox/ast_checker.py` (blocks unsafe imports, calls, qualified calls, dunder attrs)
- [x] `sandbox/runner.py` (`DockerRunner` + `SubprocessRunner` fallback)
- [x] Unit tests in `tests/test_sandbox.py`
- [ ] Build & test `sandbox/Dockerfile` on a machine with Docker

### Day 3 — MCP Servers (part 1)
- [x] `servers/calculator.py` — safe AST-evaluated arithmetic, unit conversion
- [x] `servers/files.py` — read, write, list (sandbox dir only via `servers/_sandbox_path.py`)
- [x] `servers/text_utils.py` — regex search, word count, case conversion
- [ ] Optional interactive check via `mcp dev servers/<name>.py`

### Day 4 — MCP Servers (part 2)
- [x] `servers/csv_tools.py` — summary, column stats, filter, group-by
- [x] `servers/sqlite_tools.py` — list tables, describe table, read-only queries (`mode=ro`, `query_only=ON`, SQL guard)

### Day 5 — MCP Manager
- [x] `mcp_layer/schema.py` — MCP-to-OpenAI conversion + `jsonschema` validation (supports MCP v2 `input_schema`)
- [x] `mcp_layer/manager.py` — start stdio servers, merge `list_tools`, route `call_tool`, dynamic `register_server` hook
- [x] Integration tests in `tests/test_mcp_manager.py`

### Day 6 — Prompted Tool-Use Agent
- [x] `agents/llm_client.py` — OpenAI-compatible async client wrapper
- [x] `agents/trajectory.py` — JSON/JSONL trajectory recorder + optional W&B
- [x] `agents/tool_user.py` — multi-turn tool-use agent loop with error recovery & dynamic tool refresh
- [x] `tasks/fixtures.py` — deterministic fixture seeder (`notes.txt`, `sales.csv`, `inventory.db`)
- [x] `tasks/handwritten_week1.json` — 10 hand-written tasks across all 5 servers
- [x] Mocked end-to-end tests in `tests/test_tool_user.py`
- [ ] Live run of the 10 hand-written tasks against a configured LLM endpoint

## Week 2 — Tasks, Evaluation & Builder
- [ ] Not started

## Week 3 — Collaboration & SFT
- [ ] Not started

## Week 4 — RL & Release
- [ ] Not started
