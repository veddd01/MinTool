"""Direct unit tests for the five hand-written MCP servers and safety boundaries."""

from __future__ import annotations

from pathlib import Path

import pytest

from servers import calculator, csv_tools, files, sqlite_tools, text_utils
from tasks.fixtures import seed_workspace


@pytest.fixture()
def sandbox_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    seeded = seed_workspace(tmp_path / "workspace")
    monkeypatch.setenv("SANDBOX_DIR", str(seeded))
    return seeded


# --- calculator ---

def test_calculator_arithmetic() -> None:
    assert calculator.calculate("sqrt(144) + 3.5 * 8")["result"] == pytest.approx(40.0)
    assert calculator.calculate("(2 + 3) ** 2")["result"] == pytest.approx(25.0)


def test_calculator_rejects_unsafe_and_huge_exponent() -> None:
    with pytest.raises(ValueError):
        calculator.calculate("__import__('os').system('ls')")
    with pytest.raises(ValueError):
        calculator.calculate("2 ** 5000")
    with pytest.raises(ZeroDivisionError):
        calculator.calculate("1 / 0")


def test_calculator_unit_conversion() -> None:
    assert calculator.convert_units(10, "miles", "km")["result"] == pytest.approx(16.09344)
    assert calculator.convert_units(98.6, "F", "C")["result"] == pytest.approx(37.0)
    assert calculator.convert_units(1, "GB", "MB")["result"] == pytest.approx(1024.0)
    with pytest.raises(ValueError):
        calculator.convert_units(1, "kg", "km")


# --- files ---

def test_files_roundtrip_and_list(sandbox_env: Path) -> None:
    files.write_file("sub/hello.txt", "hello mintool")
    assert files.read_file("sub/hello.txt")["content"] == "hello mintool"
    listing = files.list_files("")
    names = {e["name"] for e in listing["entries"]}
    assert {"notes.txt", "sales.csv", "inventory.db", "sub"}.issubset(names)


@pytest.mark.parametrize("bad_path", ["../outside.txt", "sub/../../escape.txt", "/etc/passwd"])
def test_files_blocks_path_traversal(sandbox_env: Path, bad_path: str) -> None:
    with pytest.raises(ValueError):
        files.read_file(bad_path)
    with pytest.raises(ValueError):
        files.write_file(bad_path, "nope")


def test_files_and_csv_enforce_size_limit(sandbox_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from servers import _sandbox_path

    monkeypatch.setattr(_sandbox_path, "MAX_FILE_BYTES", 20)
    with pytest.raises(ValueError, match="limit"):
        files.write_file("big.txt", "x" * 21)
    with pytest.raises(ValueError, match="limit"):
        files.read_file("notes.txt")
    with pytest.raises(ValueError, match="limit"):
        csv_tools.csv_summary("sales.csv")


# --- text_utils ---

def test_text_utils_tools() -> None:
    found = text_utils.regex_search("a@b.com and c@d.org", r"[\w.]+@[\w.]+")
    assert found["count"] == 2
    assert [m["match"] for m in found["matches"]] == ["a@b.com", "c@d.org"]

    counts = text_utils.word_count("One two two\nthree")
    assert counts["words"] == 4
    assert counts["unique_words"] == 3
    assert counts["lines"] == 2

    assert text_utils.convert_case("Hello World Example", "snake")["result"] == "hello_world_example"
    assert text_utils.convert_case("Hello World Example", "camel")["result"] == "helloWorldExample"
    assert text_utils.convert_case("helloWorldExample", "kebab")["result"] == "hello-world-example"


def test_text_utils_regex_timeout_and_invalid_pattern() -> None:
    with pytest.raises(ValueError, match="Invalid regular expression"):
        text_utils.regex_search("abc", "[unclosed")
    with pytest.raises(TimeoutError, match="timed out"):
        text_utils.regex_search("a" * 30 + "!", r"(a+)+$")


def test_text_utils_regex_truncates_oversized_output() -> None:
    text = ("x" * 1000 + "\n") * 150
    res = text_utils.regex_search(text, r"x+", max_matches=500)
    assert res["truncated"] is True
    assert res["count"] < 150

    # Single oversized match with nested capturing groups is caught by span pre-check.
    single = text_utils.regex_search("a" * 150_000, r"((a+))", max_matches=50)
    assert single["truncated"] is True
    assert single["count"] == 0

    # JSON escaping expansion (raw 60k chars -> >120k escaped chars) is caught by serialized-size check.
    escaped = text_utils.regex_search("\n" * 60_000, r"\n+", max_matches=50)
    assert escaped["truncated"] is True
    assert escaped["count"] == 0


# --- csv_tools ---

def test_csv_tools_summary_stats_filter_groupby(sandbox_env: Path) -> None:
    summary = csv_tools.csv_summary("sales.csv")
    assert summary["row_count"] == 6
    assert summary["column_info"]["revenue"]["inferred_type"] == "numeric"

    stats = csv_tools.column_stats("sales.csv", "revenue")
    assert stats["min"] == 150.0
    assert stats["max"] == 720.0
    assert stats["sum"] == pytest.approx(1860.0)

    filtered = csv_tools.filter_rows("sales.csv", "product", "eq", "Gadget")
    assert filtered["total_matched"] == 3

    grouped = csv_tools.group_by_agg("sales.csv", "region", "revenue", "sum")
    assert grouped["groups"]["South"] == pytest.approx(920.0)
    assert grouped["groups"]["North"] == pytest.approx(550.0)


# --- sqlite_tools ---

def test_sqlite_tools_readonly_queries(sandbox_env: Path) -> None:
    tables = sqlite_tools.list_tables("inventory.db")
    assert tables["tables"] == ["items"]

    desc = sqlite_tools.describe_table("inventory.db", "items")
    col_names = [c["name"] for c in desc["columns"]]
    assert col_names == ["id", "name", "category", "stock", "unit_price"]

    res = sqlite_tools.run_query(
        "inventory.db",
        "SELECT name, stock FROM items WHERE stock < 40 ORDER BY stock ASC",
    )
    assert res["row_count"] == 3
    assert res["rows"][0]["name"] == "27-inch Monitor"


@pytest.mark.parametrize(
    "bad_sql",
    [
        "DROP TABLE items",
        "DELETE FROM items WHERE id = 1",
        "INSERT INTO items VALUES (99, 'x', 'y', 1, 1.0)",
        "UPDATE items SET stock = 0",
        "SELECT * FROM items; DROP TABLE items",
        "PRAGMA table_info(items)",
    ],
)
def test_sqlite_blocks_non_readonly_sql(sandbox_env: Path, bad_sql: str) -> None:
    with pytest.raises(ValueError):
        sqlite_tools.run_query("inventory.db", bad_sql)
