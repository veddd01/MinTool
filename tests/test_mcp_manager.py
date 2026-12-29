"""Integration tests for MCPManager spawning real stdio MCP servers."""

from __future__ import annotations

from pathlib import Path

from mcp_layer import MCPManager, mcp_tool_to_openai, validate_arguments
from tasks.fixtures import seed_workspace


def test_schema_conversion_and_validation() -> None:
    schema = {
        "type": "object",
        "properties": {"expression": {"type": "string"}},
        "required": ["expression"],
    }
    openai_tool = mcp_tool_to_openai("calculate", "Evaluate math.", schema)
    assert openai_tool["type"] == "function"
    assert openai_tool["function"]["name"] == "calculate"
    assert openai_tool["function"]["parameters"]["required"] == ["expression"]

    ok, err = validate_arguments({"expression": "1+1"}, schema)
    assert ok and err is None

    bad_ok, bad_err = validate_arguments({"wrong": 123}, schema)
    assert not bad_ok
    assert bad_err is not None


async def test_mcp_manager_discovers_validates_and_routes(tmp_path: Path) -> None:
    sandbox = seed_workspace(tmp_path / "sandbox")
    async with MCPManager(sandbox_dir=sandbox) as manager:
        await manager.start_server("calculator", "servers/calculator.py")
        await manager.start_server("csv_tools", "servers/csv_tools.py")
        await manager.start_server("sqlite_tools", "servers/sqlite_tools.py")

        tools = await manager.list_tools()
        names = {t.public_name for t in tools}
        assert {"calculate", "convert_units", "csv_summary", "group_by_agg", "list_tables", "run_query"}.issubset(names)

        openai_tools = manager.get_openai_tools()
        assert len(openai_tools) == len(tools)
        assert all(t["type"] == "function" for t in openai_tools)

        # Valid call across servers
        calc_res = await manager.call_tool("calculate", {"expression": "6 * 7"})
        assert calc_res.ok
        assert "42" in calc_res.content

        sql_res = await manager.call_tool(
            "run_query",
            {"db_path": "inventory.db", "sql": "SELECT COUNT(*) AS cnt FROM items"},
        )
        assert sql_res.ok
        assert "5" in sql_res.content

        # Schema-invalid call rejected before dispatch
        bad_res = await manager.call_tool("calculate", {"expr": "1+1"})
        assert not bad_res.ok
        assert bad_res.validation_failed

        # Unknown tool rejected
        missing_res = await manager.call_tool("nonexistent_tool", {})
        assert not missing_res.ok
        assert missing_res.validation_failed

        # Dynamic registration hook works at runtime
        await manager.register_server("text_utils", "servers/text_utils.py")
        updated_names = {t.public_name for t in await manager.list_tools()}
        assert "word_count" in updated_names
        wc_res = await manager.call_tool("word_count", {"text": "one two three"})
        assert wc_res.ok
        assert "3" in wc_res.content


async def test_mcp_manager_strips_parent_secrets(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-parent-key")
    monkeypatch.setenv("WANDB_API_KEY", "wandb-secret-parent-key")

    probe = tmp_path / "env_probe.py"
    probe.write_text(
        "import os\n"
        "from mcp.server.mcpserver import MCPServer\n"
        "mcp = MCPServer('probe')\n"
        "@mcp.tool()\n"
        "def leaked() -> dict[str, bool]:\n"
        "    return {\n"
        "        'openai': 'OPENAI_API_KEY' in os.environ,\n"
        "        'wandb': 'WANDB_API_KEY' in os.environ,\n"
        "    }\n"
        "if __name__ == '__main__':\n"
        "    mcp.run(transport='stdio')\n",
        encoding="utf-8",
    )

    async with MCPManager(sandbox_dir=tmp_path / "sandbox") as manager:
        await manager.start_server("probe", probe)
        res = await manager.call_tool("leaked", {})
        assert res.ok
        assert '"openai": false' in res.content.lower()
        assert '"wandb": false' in res.content.lower()
