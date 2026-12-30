"""Validation Agent: validates generated MCP servers via AST, schema, and isolated smoke tests."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from jsonschema import Draft202012Validator, SchemaError

from agents.gap_detector import CapabilitySpec
from mcp_layer.manager import MCPManager
from sandbox.ast_checker import check_code_ast
from sandbox.runner import SandboxUnavailableError

ValidationStage = Literal["spec", "ast", "docker_boot", "schema", "runtime_smoke", "build", "registration", "complete"]


@dataclass
class ValidationReport:
    ok: bool
    stage: ValidationStage
    errors: list[str] = field(default_factory=list)
    discovered_tools: list[str] = field(default_factory=list)
    smoke_results: list[dict[str, Any]] = field(default_factory=list)


def _default_manager_factory(docker_image: str) -> Any:
    return MCPManager(docker_image=docker_image)


def _smoke_coverage_errors(spec: CapabilitySpec) -> list[str]:
    """Every declared tool needs at least one smoke test that expects success."""
    return [
        f"Tool '{tool.name}' has no smoke test with expect_ok=true."
        for tool in spec.tools
        if not any(case.expect_ok for case in tool.smoke_tests)
    ]


class ServerValidatorAgent:
    """Runs static, schema, and containerized smoke validation on generated MCP servers."""

    def __init__(
        self,
        *,
        docker_image: str = "mintool-sandbox:latest",
        call_timeout_seconds: float = 15.0,
        manager_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.docker_image = docker_image
        self.call_timeout_seconds = call_timeout_seconds
        self._manager_factory = manager_factory or (lambda: _default_manager_factory(docker_image))

    async def validate(
        self,
        spec: CapabilitySpec,
        script_path: str | Path,
        code: str,
        *,
        input_files: Mapping[str, Path] | None = None,
        output_dir: str | Path | None = None,
    ) -> ValidationReport:
        # Stage 0: an untested tool must never be registered. Also re-checked here because
        # pydantic does not re-validate a spec that is mutated after construction.
        coverage_errors = _smoke_coverage_errors(spec)
        if coverage_errors:
            return ValidationReport(ok=False, stage="spec", errors=coverage_errors)

        # Stage 1: Defense-in-depth AST check before touching Docker.
        ast_res = check_code_ast(code, block_open=not spec.needs_file_access)
        if not ast_res.ok:
            return ValidationReport(
                ok=False,
                stage="ast",
                errors=[f"AST check failed:\n{ast_res.format_errors()}"],
            )
        if "MCPServer" not in code or "mcp.run" not in code:
            return ValidationReport(
                ok=False,
                stage="ast",
                errors=["Generated script must instantiate MCPServer and call mcp.run(transport='stdio')."],
            )

        # Stage 2: Boot inside isolated Docker container & validate MCP tool schemas.
        path = Path(script_path).resolve()
        expected_by_name = {t.name: t for t in spec.tools}
        discovered_names: list[str] = []
        smoke_results: list[dict[str, Any]] = []
        errors: list[str] = []

        manager = self._manager_factory()
        async with manager:
            try:
                # Not wait_for: on Python 3.11 it starts the server in another task,
                # and the stdio transport then cannot be closed from this one.
                async with asyncio.timeout(self.call_timeout_seconds):
                    tools = await manager.start_server(
                        spec.server_name,
                        path,
                        isolation="docker",
                        input_files=input_files if spec.needs_file_access else None,
                        output_dir=output_dir if spec.needs_file_access else None,
                    )
            except SandboxUnavailableError:
                raise
            except Exception as exc:
                return ValidationReport(
                    ok=False,
                    stage="docker_boot",
                    errors=[f"Failed to start generated server in Docker: {type(exc).__name__}: {exc}"],
                )

            discovered_by_name = {t.remote_name: t for t in tools}
            discovered_names = sorted(discovered_by_name.keys())

            missing = sorted(set(expected_by_name) - set(discovered_by_name))
            if missing:
                errors.append(f"Missing required tools: {missing}")
            # Tools outside the spec have no smoke tests, so they must not be registered.
            unexpected = sorted(set(discovered_by_name) - set(expected_by_name))
            if unexpected:
                errors.append(f"Unexpected tools not in the spec (remove them): {unexpected}")

            for tool in tools:
                try:
                    Draft202012Validator.check_schema(tool.input_schema)
                except SchemaError as exc:
                    errors.append(f"Tool '{tool.remote_name}' has invalid JSON schema: {exc.message}")

            if errors:
                return ValidationReport(
                    ok=False,
                    stage="schema",
                    errors=errors,
                    discovered_tools=discovered_names,
                )

            # Stage 3: Execute spec smoke tests against the containerized server.
            for tool_spec in spec.tools:
                public_name = discovered_by_name[tool_spec.name].public_name
                for idx, case in enumerate(tool_spec.smoke_tests, start=1):
                    try:
                        res = await asyncio.wait_for(
                            manager.call_tool(public_name, case.arguments),
                            timeout=self.call_timeout_seconds,
                        )
                    except asyncio.TimeoutError:
                        msg = (
                            f"Smoke test {tool_spec.name}#{idx} timed out after "
                            f"{self.call_timeout_seconds}s."
                        )
                        errors.append(msg)
                        smoke_results.append({"tool": tool_spec.name, "case": idx, "ok": False, "error": msg})
                        continue

                    passed = res.ok == case.expect_ok
                    if passed and case.expected_substring is not None:
                        passed = case.expected_substring in res.content
                    smoke_results.append(
                        {
                            "tool": tool_spec.name,
                            "case": idx,
                            "ok": passed,
                            "expected_ok": case.expect_ok,
                            "actual_ok": res.ok,
                            "output": res.content[:500],
                            "error": res.error,
                        }
                    )
                    if not passed:
                        errors.append(
                            f"Smoke test {tool_spec.name}#{idx} failed: "
                            f"expected ok={case.expect_ok}"
                            + (f" containing {case.expected_substring!r}" if case.expected_substring else "")
                            + f", got ok={res.ok}, content={res.content!r}, error={res.error!r}"
                        )

            if errors:
                return ValidationReport(
                    ok=False,
                    stage="runtime_smoke",
                    errors=errors,
                    discovered_tools=discovered_names,
                    smoke_results=smoke_results,
                )

        return ValidationReport(
            ok=True,
            stage="complete",
            discovered_tools=discovered_names,
            smoke_results=smoke_results,
        )
