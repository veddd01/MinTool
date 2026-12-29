"""MCP server for inspecting, filtering, and aggregating CSV files inside the sandbox."""

from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from typing import Any, Literal

from mcp.server.mcpserver import MCPServer

try:
    from servers._sandbox_path import check_size, resolve_sandbox_path
except ImportError:
    from _sandbox_path import check_size, resolve_sandbox_path  # type: ignore[no-redef]

mcp = MCPServer("csv_tools", instructions="Inspect, summarize, filter, and aggregate CSV files in the sandbox directory.")


def _load_csv(path: str) -> tuple[list[str], list[dict[str, str]]]:
    target = resolve_sandbox_path(path, must_exist=True)
    check_size(target.stat().st_size)
    with target.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"CSV file '{path}' has no header row.")
        rows = list(reader)
        return list(reader.fieldnames), rows


def _to_float(val: str) -> float | None:
    try:
        return float(val.strip())
    except (ValueError, AttributeError):
        return None


def _require_column(columns: list[str], column: str) -> None:
    if column not in columns:
        raise ValueError(f"Column '{column}' not found. Available columns: {columns}")


@mcp.tool()
def csv_summary(path: str) -> dict[str, Any]:
    """Return row count, column names, inferred types, and sample values for a CSV file."""
    columns, rows = _load_csv(path)
    col_info: dict[str, dict[str, Any]] = {}
    for col in columns:
        vals = [r.get(col, "") for r in rows]
        non_empty = [v for v in vals if v.strip() != ""]
        numeric_count = sum(1 for v in non_empty if _to_float(v) is not None)
        inferred = "numeric" if non_empty and numeric_count == len(non_empty) else "string"
        col_info[col] = {
            "inferred_type": inferred,
            "non_empty": len(non_empty),
            "sample": non_empty[:3],
        }
    return {"path": path, "row_count": len(rows), "columns": columns, "column_info": col_info}


@mcp.tool()
def column_stats(path: str, column: str) -> dict[str, Any]:
    """Compute descriptive statistics (count, min, max, mean, median, stdev) for a numeric column."""
    columns, rows = _load_csv(path)
    _require_column(columns, column)
    numbers = [num for r in rows if (num := _to_float(r.get(column, ""))) is not None]
    if not numbers:
        raise ValueError(f"Column '{column}' contains no numeric values.")
    return {
        "path": path,
        "column": column,
        "count": len(numbers),
        "min": min(numbers),
        "max": max(numbers),
        "sum": sum(numbers),
        "mean": statistics.mean(numbers),
        "median": statistics.median(numbers),
        "stdev": statistics.stdev(numbers) if len(numbers) > 1 else 0.0,
    }


@mcp.tool()
def filter_rows(
    path: str,
    column: str,
    op: Literal["eq", "ne", "gt", "gte", "lt", "lte", "contains"],
    value: str,
    limit: int = 50,
) -> dict[str, Any]:
    """Filter CSV rows by comparing a column value against a target value."""
    if limit < 1 or limit > 500:
        raise ValueError("limit must be between 1 and 500.")
    columns, rows = _load_csv(path)
    _require_column(columns, column)

    target_num = _to_float(value)
    matched: list[dict[str, str]] = []
    for row in rows:
        cell = row.get(column, "")
        hit = False
        if op == "eq":
            cell_num = _to_float(cell)
            hit = (cell_num == target_num) if (cell_num is not None and target_num is not None) else (cell == value)
        elif op == "ne":
            cell_num = _to_float(cell)
            hit = (cell_num != target_num) if (cell_num is not None and target_num is not None) else (cell != value)
        elif op == "contains":
            hit = value.lower() in cell.lower()
        elif op in ("gt", "gte", "lt", "lte"):
            cell_num = _to_float(cell)
            if cell_num is None or target_num is None:
                continue
            if op == "gt":
                hit = cell_num > target_num
            elif op == "gte":
                hit = cell_num >= target_num
            elif op == "lt":
                hit = cell_num < target_num
            elif op == "lte":
                hit = cell_num <= target_num
        else:
            raise ValueError(f"Unsupported operator: '{op}'")

        if hit:
            matched.append(row)

    return {
        "path": path,
        "total_matched": len(matched),
        "returned": min(len(matched), limit),
        "rows": matched[:limit],
    }


@mcp.tool()
def group_by_agg(
    path: str,
    group_col: str,
    agg_col: str,
    agg: Literal["count", "sum", "mean", "min", "max"],
) -> dict[str, Any]:
    """Group CSV rows by one column and aggregate another column (count, sum, mean, min, max)."""
    columns, rows = _load_csv(path)
    _require_column(columns, group_col)
    _require_column(columns, agg_col)

    buckets: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        buckets[row.get(group_col, "")].append(row.get(agg_col, ""))

    groups: dict[str, float | int] = {}
    for key in sorted(buckets.keys()):
        raw_vals = buckets[key]
        if agg == "count":
            groups[key] = len(raw_vals)
            continue
        nums = [n for v in raw_vals if (n := _to_float(v)) is not None]
        if not nums:
            raise ValueError(f"Group '{key}' has no numeric values in column '{agg_col}'.")
        if agg == "sum":
            groups[key] = sum(nums)
        elif agg == "mean":
            groups[key] = statistics.mean(nums)
        elif agg == "min":
            groups[key] = min(nums)
        elif agg == "max":
            groups[key] = max(nums)
        else:
            raise ValueError(f"Unsupported aggregation: '{agg}'")

    return {"path": path, "group_col": group_col, "agg_col": agg_col, "agg": agg, "groups": groups}


if __name__ == "__main__":
    mcp.run(transport="stdio")
