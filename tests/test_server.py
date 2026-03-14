"""Tests for MCP server tool registration and wiring."""
import asyncio
import os

os.environ.setdefault("VOYAGE_API_KEY", "test-key")
os.environ.setdefault("GOOGLE_API_KEY", "test-key")


def _get_tools():
    from src.server import mcp
    return asyncio.run(mcp.list_tools())


class TestToolRegistration:
    def test_all_tools_registered(self):
        tools = _get_tools()
        tool_names = [t.name for t in tools]
        assert "query_documents" in tool_names
        assert "search_documents" in tool_names
        assert "list_documents" in tool_names
        assert "get_document_summary" in tool_names
        assert "ingest_documents" in tool_names

    def test_tool_count(self):
        tools = _get_tools()
        assert len(tools) == 5


class TestToolDescriptions:
    def test_tools_have_descriptions(self):
        tools = _get_tools()
        for tool in tools:
            assert tool.description, f"Tool {tool.name} missing description"
            assert len(tool.description) > 20
