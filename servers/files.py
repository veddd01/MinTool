"""MCP server for reading, writing, and listing files strictly within the sandbox directory."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

try:
    from servers._sandbox_path import check_size, get_sandbox_root, resolve_sandbox_path
except ImportError:
    from _sandbox_path import check_size, get_sandbox_root, resolve_sandbox_path  # type: ignore[no-redef]

mcp = MCPServer("files", instructions="Read, write, and list files confined to the sandbox directory.")


@mcp.tool()
def list_files(subdir: str = "") -> dict[str, Any]:
    """List files and directories inside the sandbox directory (or a relative subdirectory)."""
    root = get_sandbox_root()
    target = resolve_sandbox_path(subdir, must_exist=True) if subdir.strip() else root
    if not target.is_dir():
        raise NotADirectoryError(f"Not a directory: '{subdir}'")

    entries: list[dict[str, Any]] = []
    for item in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
        rel = item.relative_to(root).as_posix()
        entries.append(
            {
                "path": rel,
                "name": item.name,
                "type": "dir" if item.is_dir() else "file",
                "size_bytes": item.stat().st_size if item.is_file() else None,
            }
        )
    return {"directory": target.relative_to(root).as_posix() or ".", "entries": entries}


@mcp.tool()
def read_file(path: str) -> dict[str, Any]:
    """Read UTF-8 text content from a file inside the sandbox directory."""
    target: Path = resolve_sandbox_path(path, must_exist=True)
    if not target.is_file():
        raise IsADirectoryError(f"Path is not a file: '{path}'")
    check_size(target.stat().st_size)
    content = target.read_text(encoding="utf-8")
    return {"path": path, "content": content, "size_bytes": len(content.encode("utf-8"))}


@mcp.tool()
def write_file(path: str, content: str) -> dict[str, Any]:
    """Write UTF-8 text content to a file inside the sandbox directory, creating parent directories if needed."""
    target: Path = resolve_sandbox_path(path, must_exist=False)
    check_size(len(content.encode("utf-8")))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return {"path": path, "bytes_written": len(content.encode("utf-8")), "ok": True}


if __name__ == "__main__":
    mcp.run(transport="stdio")
