"""Scoped filesystem access for generated MCP servers.

Layout under the sandbox workspace::

    inputs/                                       files a task may be given
    outputs/generated_server_results/<server>/<run>/   the only writable host folder

Only explicitly selected input files are mounted (one read-only bind mount each).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path, PurePosixPath

CONTAINER_INPUT_DIR = "/workspace/inputs"
CONTAINER_OUTPUT_DIR = "/workspace/outputs"
INPUTS_SUBDIR = "inputs"
OUTPUTS_SUBDIR = Path("outputs") / "generated_server_results"


def resolve_input_files(inputs_root: str | Path, names: Sequence[str]) -> dict[str, Path]:
    """Map each selected name (relative to ``inputs_root``) to its resolved host file.

    Raises ValueError for anything that is absolute, leaves ``inputs_root`` (including
    through a symlink), or cannot be expressed safely in a ``-v`` mount, and
    FileNotFoundError if it is not an existing regular file.
    """
    root = Path(inputs_root).resolve()
    selected: dict[str, Path] = {}
    for name in names:
        rel = PurePosixPath(name.replace("\\", "/"))
        if not rel.parts or rel.is_absolute() or ".." in rel.parts or any(c in name for c in ":,\x00"):
            raise ValueError(f"Invalid input file name: {name!r}")
        host = root.joinpath(*rel.parts).resolve()
        if not host.is_relative_to(root):
            raise ValueError(f"Input file {name!r} escapes the inputs directory.")
        if not host.is_file():
            raise FileNotFoundError(f"Input file not found in {root}: {name!r}")
        selected[rel.as_posix()] = host
    return selected


def prepare_output_dir(path: str | Path) -> Path:
    """Create a writable output folder for the unprivileged container user."""
    out = Path(path).resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Containers run as uid 65534, which does not own this folder on Linux.
    out.chmod(0o777)
    return out
