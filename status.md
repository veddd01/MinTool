# MinTool — Project Status

A team of LLM agents that discovers tools at runtime over MCP, builds new MCP servers when none fit, and improves through RL fine-tuning.

**Current phase:** Week 2 — Autonomous MCP Tool Builder (Week 1 CI verified on Ubuntu & Windows; Docker host & live LLM endpoint still pending)
**Last updated:** 2026-12-30

## Environment Notes
- `uv 0.12.13`, `Python 3.13.3`, `.venv/` created with `uv sync --group dev` (`mcp 2.3.0` — uses `MCPServer`, `input_schema`, `is_error`).
- **No Docker installed** on this Windows host — `sandbox/runner.py` includes `DockerRunner` + `sandbox/Dockerfile` and a restricted local `SubprocessRunner` for trusted code only (`backend: subprocess`); `backend: auto` now requires Docker.
- **No local NVIDIA GPU** (AMD Radeon integrated graphics) — LLM inference targets any OpenAI-compatible endpoint via `VLLM_BASE_URL` / `MODEL_NAME` (e.g., remote vLLM on Colab/Kaggle/cloud, OpenRouter, etc.). Training (Weeks 3–4) should run on a cloud/Kaggle GPU.
- Note: Running `uv run pytest` briefly hit a Rust allocator error on this host; `.\.venv\Scripts\python.exe -m pytest -v` ran cleanly (91 passed, 5 deselected, before the latest fixes). The current suite is 118 passed, 6 deselected on Linux (Python 3.11 and 3.13); not yet re-run on Windows.

## Week 1 — Foundations
### Day 1 — Setup
- [x] Repo structure, `pyproject.toml`, `uv.lock`, `configs/`, `.env.example`
- [x] Run `uv sync --group dev` to create `.venv`
- [x] Config loader (`configs/loader.py`) with YAML + `.env` overrides
- [ ] Configure `.env` with a live OpenAI-compatible LLM endpoint (`VLLM_BASE_URL`, `MODEL_NAME`, optional `OPENAI_API_KEY`) and verify function calling
- [x] Local JSON/JSONL trajectory logging configured (with optional W&B when `WANDB_API_KEY` is set)

### Day 2 — Sandbox
- [x] `sandbox/Dockerfile` (no network, non-root, CPU/memory limits)
- [x] `sandbox/ast_checker.py` (defense-in-depth AST filter: blocks unsafe imports incl. `sys`, calls incl. `getattr`/`setattr`/`delattr`, `open`/`pathlib`/`codecs.open`/`io.open` by default, bare refs, two-pass alias resolution)
- [x] `sandbox/runner.py` (`DockerRunner` hardened w/ `--cap-drop=ALL`, `--pids-limit=64`, `--user=65534:65534`, `finally` `docker rm -f` cleanup w/ timeout; `backend: auto` fails closed; `SubprocessRunner` explicit trusted-code only)
- [x] Unit tests in `tests/test_sandbox.py`
- [ ] Build & test `sandbox/Dockerfile` on a machine with Docker (`pytest -m docker`)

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
- [x] `agents/trajectory.py` — JSON/JSONL trajectory recorder with recursive secret redaction + optional W&B
- [x] `agents/tool_user.py` — multi-turn tool-use agent loop with error recovery & dynamic tool refresh
- [x] `tasks/fixtures.py` — deterministic fixture seeder (`notes.txt`, `sales.csv`, `inventory.db`)
- [x] `tasks/handwritten_week1.json` — 10 hand-written tasks across all 5 servers
- [x] Mocked end-to-end tests in `tests/test_tool_user.py`
- [x] Security hardening commit `e5e2689` (CI verified on Ubuntu & Windows: `manager.py` env isolation, file/CSV 10 MiB limits, regex worker timeout + span pre-check, trajectory redaction, `jsonschema` declared explicitly)
- [ ] Update GitHub repository description to match currently implemented capabilities
- [ ] Live run of the 10 hand-written tasks (`python -m scripts.run_week1_live`) against a configured LLM endpoint

## Week 2 — Tasks, Evaluation & Builder
- [x] `mcp_layer/docker_transport.py` — full Docker stdio MCP lifecycle (`open_docker_mcp_session()`, no TTY, hardened flags, bounded `remove_container` cleanup even on teardown error)
- [x] `mcp_layer/manager.py` — `isolation="host"|"docker"` (reusing `open_docker_mcp_session()`) + `register_generated_server()` (always Docker, fail-closed)
- [x] `agents/discovery.py` — `ToolDiscoveryAgent` (deterministic lexical/schema ranking)
- [x] `agents/gap_detector.py` — `GapDetectorAgent` (JSON-in-prompt + Pydantic validation + retry)
- [x] `agents/server_builder.py` — `ServerBuilderAgent` (generates & repairs MCPServer scripts inside `generated_servers/`)
- [x] `agents/validator.py` — `ServerValidatorAgent` (AST + containerized schema + smoke test validation; re-raises `SandboxUnavailableError`)
- [x] `agents/orchestrator.py` — `BuilderOrchestrator` (discover -> gap -> build/validate/repair -> register -> execute)
- [x] `tasks/schema.py`, `eval/scoring.py` & `eval/runner.py` — expected results per task; execution success, accuracy, tool-call success and builder pass rates
- [x] Scoped mounts (`mcp_layer/mounts.py`): selected inputs read-only, one output folder, file-access servers unregistered after the task
- [x] Validator requires a successful smoke test per tool and rejects undeclared tools; server name clashes return a controlled failure
- [x] Fixed `sandbox/Dockerfile` build order (not yet built with Docker) and the validator startup timeout on Python 3.11
- [x] `tests/test_docker_integration.py` (`@pytest.mark.docker`), `scripts/run_week1_live.py`, `scripts/run_week2_live.py`, `tasks/builder_week2.json`
- [x] Mocked and local-process tests (`118 passed, 6 deselected`)
- [ ] Verify the Docker CI job passes (added to `.github/workflows/tests.yml`, not yet run)
- [ ] Run both live scripts against a configured LLM endpoint and keep the reports

## Week 3 — Collaboration & SFT
- [ ] Not started

## Week 4 — RL & Release
- [ ] Not started
