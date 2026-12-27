import asyncio

import pytest
from mcp import Client

import mcp_server
from conftest import DEMO, WAIT, page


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


# ---------------------------------------------------------------- regressions

def entry(name: str, text: str) -> str:
    return f'<dl class="py function"><dt id="demo.{name}">demo.{name}()</dt><dd><p>{text}</p></dd></dl>'


def demo(*entries: str) -> str:
    return DEMO.format(intro="Ways to wait.", wait=WAIT, extra="".join(entries))


LONG = "This entry is long enough to get a chunk of its own. " * 6


def test_a_removal_notice_does_not_count_as_documentation(docs):
    # What's New gives removed modules a heading, so its anchor is the bare module name (distutils, imp).
    docs.write("3.13", "whatsnew/3.12", page("oldmod", "oldmod", "The oldmod module was removed."))
    docs.update()
    assert mcp_server.where_documented(docs.searcher(), "oldmod") == ["3.9"]


def test_a_module_page_counts_even_without_a_module_anchor(docs):
    # library/typing in 3.13 has no chunk with the anchor "module-typing".
    docs.write("3.13", "library/oldmod", page("support-for-old-things", "oldmod", "Still here."))
    docs.update({"3.9": ["library/oldmod"], "3.13": ["library/oldmod"]})
    assert mcp_server.where_documented(docs.searcher(), "oldmod") == ["3.9", "3.13"]


def compare(docs, name: str, where: str = "library/demo") -> str:
    searcher = docs.searcher()
    anchor = f"demo.{name}"
    return mcp_server.describe_change(where, anchor, mcp_server.matching_chunks(searcher, where, anchor))


def test_compare_finds_entries_that_share_a_chunk_in_one_version(docs):
    # In 3.9 alpha and beta are short and share a chunk cited as alpha; in 3.13 beta has its own.
    docs.write("3.9", "library/demo", demo(entry("alpha", "The alpha value."), entry("beta", "Short.")))
    docs.write("3.13", "library/demo", demo(entry("alpha", "The alpha value."), entry("beta", LONG)))
    docs.update()
    text = compare(docs, "beta")
    assert "changed" in text and "only in" not in text
    assert "- Short." in text and "+ This entry is long" in text
    assert "alpha value" not in text            # the unchanged neighbour is not reported as removed


def test_compare_follows_an_entry_to_another_page(docs):
    docs.write("3.9", "library/demo", demo(entry("run", LONG)))
    docs.write("3.13", "library/demo", demo())
    docs.write("3.13", "library/runner", demo(entry("run", LONG)).replace("demo.wait_for", "runner.wait_for"))
    docs.update({"3.9": ["library/demo"], "3.13": ["library/demo", "library/runner"]})
    for where in ("library/demo", "library/runner"):
        text = compare(docs, "run", where)
        assert "same text in both versions" in text
        assert "moved from library/demo to library/runner" in text


def test_compare_still_reports_entries_that_are_really_new(docs):
    docs.write("3.9", "library/demo", demo(entry("alpha", "The alpha value.")))
    docs.write("3.13", "library/demo", demo(entry("alpha", "The alpha value."), entry("beta", "Short.")))
    docs.update()
    assert "only in the 3.13 docs" in compare(docs, "beta")
