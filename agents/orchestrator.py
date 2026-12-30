"""End-to-end orchestrator: discover -> detect gap -> build -> validate -> register (Docker) -> execute."""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from agents.discovery import DiscoveryReport, ToolDiscoveryAgent
from agents.gap_detector import CapabilitySpec, GapDecision, GapDetectorAgent
from agents.server_builder import ServerBuilderAgent
from agents.tool_user import ToolUseAgent
from agents.trajectory import Trajectory
from agents.validator import ServerValidatorAgent, ValidationReport
from mcp_layer.manager import MCPManager
from mcp_layer.mounts import INPUTS_SUBDIR, OUTPUTS_SUBDIR, prepare_output_dir, resolve_input_files
from sandbox.runner import SandboxUnavailableError


@dataclass
class OrchestratorResult:
    trajectory: Trajectory
    discovery: DiscoveryReport
    gap_decision: GapDecision
    build_attempts: int = 0
    validation: ValidationReport | None = None
    registered_server: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class BuilderOrchestrator:
    """Coordinates autonomous MCP tool building before executing a task with ToolUseAgent."""

    def __init__(
        self,
        mcp_manager: MCPManager,
        discovery: ToolDiscoveryAgent,
        gap_detector: GapDetectorAgent,
        builder: ServerBuilderAgent,
        validator: ServerValidatorAgent,
        executor: ToolUseAgent,
        *,
        max_repair_attempts: int = 3,
    ) -> None:
        self.mcp_manager = mcp_manager
        self.discovery = discovery
        self.gap_detector = gap_detector
        self.builder = builder
        self.validator = validator
        self.executor = executor
        self.max_repair_attempts = max(1, max_repair_attempts)

    def _registration_failure(self, message: str) -> ValidationReport:
        return ValidationReport(ok=False, stage="registration", errors=[message])

    async def _build_and_register(
        self,
        spec: CapabilitySpec,
        input_files: dict[str, Path],
    ) -> tuple[int, ValidationReport, str | None]:
        # Check first: building would overwrite that server's script for nothing.
        if spec.server_name in self.mcp_manager.servers:
            report = self._registration_failure(
                f"Server name '{spec.server_name}' is already registered; the existing server is unchanged."
            )
            return 0, report, None

        use_files = spec.needs_file_access
        visible = sorted(input_files) if use_files else []

        artifact = None
        report: ValidationReport | None = None
        for attempt in range(1, self.max_repair_attempts + 1):
            try:
                if artifact is None or report is None:
                    artifact = await self.builder.build(spec, attempt=attempt, input_files=visible)
                else:
                    artifact = await self.builder.repair(
                        spec,
                        artifact.code,
                        report.errors,
                        attempt=attempt,
                        input_files=visible,
                    )
            except Exception as exc:
                # Counted as a failed build, so builder success rates are not inflated.
                failure = ValidationReport(
                    ok=False, stage="build", errors=[f"Builder failed: {type(exc).__name__}: {exc}"]
                )
                return attempt, failure, None

            # Smoke tests write to a throwaway folder, never to the real results.
            with tempfile.TemporaryDirectory(prefix="mintool_smoke_", ignore_cleanup_errors=True) as scratch:
                report = await self.validator.validate(
                    spec,
                    artifact.script_path,
                    artifact.code,
                    input_files=input_files if use_files else None,
                    output_dir=prepare_output_dir(scratch) if use_files else None,
                )
            if report.stage == "spec":
                # Repairing code cannot fix a bad spec.
                return attempt, report, None
            if report.ok:
                output_dir: Path | None = None
                if use_files and self.mcp_manager.sandbox_dir is not None:
                    output_dir = prepare_output_dir(
                        self.mcp_manager.sandbox_dir / OUTPUTS_SUBDIR / spec.server_name / uuid4().hex
                    )
                try:
                    await self.mcp_manager.register_generated_server(
                        spec.server_name,
                        artifact.script_path,
                        input_files=input_files if use_files else None,
                        output_dir=output_dir,
                    )
                except SandboxUnavailableError:
                    raise
                except Exception as exc:
                    failure = self._registration_failure(
                        f"Could not register '{spec.server_name}': {type(exc).__name__}: {exc}"
                    )
                    return attempt, failure, None
                return attempt, report, spec.server_name

        assert report is not None
        return self.max_repair_attempts, report, None

    async def run(
        self,
        task: str,
        *,
        metadata: dict[str, Any] | None = None,
        input_files: Sequence[str] = (),
    ) -> OrchestratorResult:
        """Run one task. ``input_files`` are names under ``<sandbox_dir>/inputs``.

        A server built with file access is scoped to this task and unregistered afterwards.
        """
        selected: dict[str, Path] = {}
        if input_files:
            if self.mcp_manager.sandbox_dir is None:
                raise ValueError("input_files requires an MCPManager with a sandbox_dir.")
            selected = resolve_input_files(self.mcp_manager.sandbox_dir / INPUTS_SUBDIR, input_files)

        discovery_report = await self.discovery.discover(task)
        gap_decision = await self.gap_detector.analyze(task, discovery_report, input_files=sorted(selected))

        build_attempts = 0
        validation: ValidationReport | None = None
        registered_server: str | None = None
        task_scoped = False

        if gap_decision.status == "gap_detected" and gap_decision.capability is not None:
            build_attempts, validation, registered_server = await self._build_and_register(
                gap_decision.capability, selected
            )
            task_scoped = registered_server is not None and gap_decision.capability.needs_file_access

        run_meta = dict(metadata) if metadata else {}
        run_meta["orchestrator"] = {
            "gap_status": gap_decision.status,
            "gap_rationale": gap_decision.rationale,
            "build_attempts": build_attempts,
            "validation_ok": validation.ok if validation is not None else None,
            "validation_stage": validation.stage if validation is not None else None,
            "registered_server": registered_server,
            "input_files": sorted(selected),
        }
        try:
            trajectory = await self.executor.run(task, metadata=run_meta)
        finally:
            # Otherwise a later task could reach this task's inputs through the same server.
            if task_scoped and registered_server is not None:
                await self.mcp_manager.unregister_server(registered_server)

        return OrchestratorResult(
            trajectory=trajectory,
            discovery=discovery_report,
            gap_decision=gap_decision,
            build_attempts=build_attempts,
            validation=validation,
            registered_server=registered_server,
            metadata=run_meta["orchestrator"],
        )
