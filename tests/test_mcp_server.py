"""The three tools, called through a real MCP client connected in-process."""
import asyncio

import pytest
from mcp import Client

import mcp_server


@pytest.fixture
def call(searcher, monkeypatch):
    monkeypatch.setattr(mcp_server, "_searcher", searcher)

    def run(name, **arguments):
        async def go():
            async with Client(mcp_server.server) as client:
                return await client.call_tool(name, arguments)
        result = asyncio.run(go())
        return result.is_error, "\n".join(b.text for b in result.content if b.type == "text")
    return run


def test_server_lists_three_read_only_tools():
    async def go():
        async with Client(mcp_server.server) as client:
            return (await client.list_tools()).tools
    tools = {t.name: t for t in asyncio.run(go())}
    assert set(tools) == {"search_documentation", "compare_versions", "find_troubleshooting_steps"}
    assert all(t.annotations.read_only_hint for t in tools.values())


def test_search_returns_passages_with_links_from_one_version(call):
    error, text = call("search_documentation", query="limit the time spent in a block", version="3.13")
    assert not error
    assert "https://docs.python.org/3.13/library/demo.html#demo.timeout" in text
    assert "docs.python.org/3.9/" not in text


def test_search_rejects_an_unknown_version(call):
    error, text = call("search_documentation", query="anything", version="2.7")
    assert error and "3.9" in text


def test_compare_reports_what_changed(call):
    error, text = call("compare_versions", topic="ways to wait with a timeout for a block")
    assert not error
    assert "library/demo#demo.timeout: only in the 3.13 docs" in text
    assert "library/demo#demo.wait_for: same text in both versions" in text
    assert "- Old ways to wait." in text and "+ New ways to wait." in text


def test_troubleshooting_spots_a_version_mismatch(call):
    trace = 'Traceback (most recent call last):\n  File "a.py", line 1\nModuleNotFoundError: No module named \'oldmod\''
    error, text = call("find_troubleshooting_steps", error=trace, version="3.13")
    assert not error
    assert "'oldmod' is documented for Python 3.9 but not for 3.13" in text
    assert "Use newmod instead" in text


@pytest.mark.parametrize("raw, message, name", [
    ("ImportError: cannot import name 'timeout' from 'asyncio' (C:/x.py)",
     "ImportError: cannot import name 'timeout' from 'asyncio' (C:/x.py)", "asyncio.timeout"),
    ("AttributeError: module 'asyncio' has no attribute 'timeout'",
     "AttributeError: module 'asyncio' has no attribute 'timeout'", "asyncio.timeout"),
    ("a.py:3: RuntimeWarning: coroutine 'f' was never awaited",
     "RuntimeWarning: coroutine 'f' was never awaited", None),
    ("my program hangs", "my program hangs", None),
])
def test_parse_error(raw, message, name):
    assert mcp_server.parse_error(raw) == (message, name)
