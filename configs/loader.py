"""Configuration loader combining configs/default.yaml and environment variables."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"


class ModelConfig(BaseModel):
    name: str = ""
    base_url: str = "http://localhost:8000/v1"
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float = 0.0
    max_tokens: int = 1024
    timeout_seconds: float = 60.0

    def resolve_api_key(self) -> str:
        """Return the API key from the configured env var, or a vLLM placeholder."""
        return os.getenv(self.api_key_env) or os.getenv("VLLM_API_KEY") or "EMPTY"


class AgentConfig(BaseModel):
    max_turns: int = 10
    trajectory_dir: str = "outputs/trajectories"


class BuilderConfig(BaseModel):
    generated_dir: str = "generated_servers"
    max_repair_attempts: int = 3
    require_docker: bool = True
    validation_timeout_seconds: int = 15

    def resolve_generated_dir(self, root: Path = REPO_ROOT) -> Path:
        p = Path(self.generated_dir)
        return p if p.is_absolute() else (root / p).resolve()


class SandboxConfig(BaseModel):
    backend: Literal["auto", "docker", "subprocess"] = "auto"
    timeout_seconds: int = 30
    memory_limit: str = "512m"
    cpu_limit: float = 1.0
    workspace_dir: str = "sandbox_workspace"
    docker_image: str = "mintool-sandbox:latest"

    def resolve_workspace_dir(self, root: Path = REPO_ROOT) -> Path:
        p = Path(self.workspace_dir)
        return p if p.is_absolute() else (root / p).resolve()


class MCPServerConfig(BaseModel):
    script: str
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)


class MCPConfig(BaseModel):
    servers: dict[str, MCPServerConfig] = Field(default_factory=dict)


class LoggingConfig(BaseModel):
    backend: Literal["local", "wandb"] = "local"
    project: str = "mintool"


class AppConfig(BaseModel):
    model: ModelConfig = Field(default_factory=ModelConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    builder: BuilderConfig = Field(default_factory=BuilderConfig)
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)
    mcp: MCPConfig = Field(default_factory=MCPConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)


def load_config(config_path: str | Path | None = None) -> AppConfig:
    """Load YAML configuration and apply .env / environment variable overrides."""
    load_dotenv(REPO_ROOT / ".env", override=False)

    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    raw: dict[str, Any] = {}
    if path.exists():
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            raw = loaded

    cfg = AppConfig.model_validate(raw)

    if env_url := os.getenv("VLLM_BASE_URL"):
        cfg.model.base_url = env_url
    if env_model := os.getenv("MODEL_NAME"):
        cfg.model.name = env_model
    if env_sandbox := os.getenv("SANDBOX_DIR"):
        cfg.sandbox.workspace_dir = env_sandbox
    if env_backend := os.getenv("SANDBOX_BACKEND"):
        if env_backend in ("auto", "docker", "subprocess"):
            cfg.sandbox.backend = env_backend  # type: ignore[assignment]

    return cfg
