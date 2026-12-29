"""MCP server providing read-only SQLite inspection and query tools within the sandbox."""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

try:
    from servers._sandbox_path import resolve_sandbox_path
except ImportError:
    from _sandbox_path import resolve_sandbox_path  # type: ignore[no-redef]

mcp = MCPServer("sqlite_tools", instructions="Inspect schemas and run read-only SELECT queries against SQLite databases in the sandbox.")

_FORBIDDEN_SQL_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|VACUUM|REINDEX|PRAGMA)\b",
    re.IGNORECASE,
)


def _open_readonly(db_path: str) -> sqlite3.Connection:
    target: Path = resolve_sandbox_path(db_path, must_exist=True)
    uri = f"{target.as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON;")
    return conn


def _validate_select_sql(sql: str) -> str:
    cleaned = sql.strip()
    if not cleaned:
        raise ValueError("SQL query must not be empty.")
    # Strip trailing semicolon only; reject multi-statement queries.
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    if ";" in cleaned:
        raise ValueError("Only a single SQL statement is allowed.")

    # Strip string literals and comments before keyword inspection.
    no_comments = re.sub(r"--[^\n]*", " ", cleaned)
    no_comments = re.sub(r"/\*.*?\*/", " ", no_comments, flags=re.DOTALL)
    no_strings = re.sub(r"'(?:''|[^'])*'", "''", no_comments).strip()

    first_token = no_strings.split(None, 1)[0].upper() if no_strings else ""
    if first_token not in ("SELECT", "WITH"):
        raise ValueError("Only read-only SELECT or WITH queries are permitted.")
    if match := _FORBIDDEN_SQL_RE.search(no_strings):
        raise ValueError(f"Disallowed SQL keyword: '{match.group(1)}'")
    return cleaned


@mcp.tool()
def list_tables(db_path: str) -> dict[str, Any]:
    """List user tables in a SQLite database inside the sandbox directory."""
    with closing(_open_readonly(db_path)) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name;"
        ).fetchall()
    return {"db_path": db_path, "tables": [r["name"] for r in rows]}


@mcp.tool()
def describe_table(db_path: str, table: str) -> dict[str, Any]:
    """Return column names, types, nullability, and primary-key flags for a table."""
    with closing(_open_readonly(db_path)) as conn:
        existing = {
            r["name"]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%';"
            ).fetchall()
        }
        if table not in existing:
            raise ValueError(f"Table '{table}' not found. Available tables: {sorted(existing)}")
        quoted = '"' + table.replace('"', '""') + '"'
        info = conn.execute(f"PRAGMA table_info({quoted});").fetchall()
    columns = [
        {
            "name": row["name"],
            "type": row["type"],
            "notnull": bool(row["notnull"]),
            "default": row["dflt_value"],
            "primary_key": bool(row["pk"]),
        }
        for row in info
    ]
    return {"db_path": db_path, "table": table, "columns": columns}


@mcp.tool()
def run_query(db_path: str, sql: str, limit: int = 100) -> dict[str, Any]:
    """Execute a read-only SELECT or WITH SQL query and return matching rows."""
    if limit < 1 or limit > 1000:
        raise ValueError("limit must be between 1 and 1000.")
    validated = _validate_select_sql(sql)
    with closing(_open_readonly(db_path)) as conn:
        cursor = conn.execute(validated)
        col_names = [desc[0] for desc in (cursor.description or [])]
        fetched = cursor.fetchmany(limit + 1)
    truncated = len(fetched) > limit
    rows = [dict(zip(col_names, row)) for row in fetched[:limit]]
    return {
        "db_path": db_path,
        "columns": col_names,
        "row_count": len(rows),
        "truncated": truncated,
        "rows": rows,
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
