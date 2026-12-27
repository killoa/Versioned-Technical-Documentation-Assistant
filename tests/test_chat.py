import asyncio

import pytest
from mcp import Client

import chat
import mcp_server

LINK = "https://docs.python.org/3.13/library/demo.html#demo.timeout"


def tool_call(name, **arguments):
    return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}


def says(text):
    return {"role": "assistant", "content": text}


@pytest.fixture
def ask(searcher, monkeypatch):
    monkeypatch.setattr(mcp_server, "_searcher", searcher)

    def run(question, *replies, **options):
        script, seen = iter(replies), []

        def llm(messages, tools):
            seen.append(([dict(m) for m in messages], tools))
            return next(script)

        async def go():
            async with Client(mcp_server.server) as client:
                return await chat.answer(client, llm, question, **options)
        return asyncio.run(go()), seen
    return run


def test_the_model_gets_the_tools_and_the_passages(ask):
    result, seen = ask("On 3.13, limit the time spent in a block",
                       tool_call("search_documentation", query="limit time in a block", version="3.13"),
                       says(f"Use demo.timeout ({LINK})."))
    assert {t["function"]["name"] for t in seen[0][1]} == {
        "search_documentation", "compare_versions", "find_troubleshooting_steps"}
    assert LINK in seen[1][0][-1]["content"]
    assert result.sources == [LINK] and result.invented == []


def test_the_version_in_the_question_wins_over_the_models_choice(ask):
    result, _ = ask("On Python 3.13, limit the time spent in a block",
                    tool_call("search_documentation", query="limit time", version="3.9"), says("Done."))
    assert result.calls[0][1]["version"] == "3.13"
    assert result.sources and all("/3.13/" in u for u in result.sources)


def test_an_answer_without_a_search_is_replaced_by_a_search(ask):
    result, _ = ask("Limit the time spent in a block", says("From memory."), says("From the docs."), version="3.13")
    assert result.text == "From the docs."
    assert result.calls == [("search_documentation", {"query": "Limit the time spent in a block", "version": "3.13"})]


def test_a_link_no_tool_returned_is_reported(ask):
    fake = "https://docs.python.org/3.13/library/made_up.html"
    result, _ = ask("On 3.13, limit the time spent in a block",
                    tool_call("search_documentation", query="limit time"), says(f"See {fake}."))
    assert result.invented == [fake] and fake not in result.sources


def test_a_tool_that_does_not_exist_does_not_stop_the_chat(ask):
    result, seen = ask("On 3.13, anything", tool_call("web_search", query="x"), says("Sorry."))
    assert result.text == "Sorry."
    assert "error" in seen[1][0][-1]["content"].lower()


def test_the_model_must_answer_after_the_last_round(ask):
    loop = [tool_call("search_documentation", query=f"try {i}") for i in range(chat.MAX_ROUNDS)]
    result, seen = ask("On 3.13, anything", *loop, says("Final."))
    assert result.text == "Final." and seen[-1][1] == []


@pytest.mark.parametrize("text, version", [
    ("On 3.13 how", "3.13"), ("Python 3.9.", "3.9"), ("python3.13?", "3.13"), ("3.13.1", "3.13"),
    ("from 3.9 to 3.13", None), ("no version", None), ("on 3.1", None), ("pi is 13.9", None),
])
def test_pick_version(text, version):
    assert chat.pick_version(text) == version


def test_the_default_version_is_only_used_when_the_question_names_none():
    assert chat.pick_version("no version", "3.9") == "3.9"
    assert chat.pick_version("on 3.13", "3.9") == "3.13"
    assert chat.pick_version("from 3.9 to 3.13", "3.9") is None
