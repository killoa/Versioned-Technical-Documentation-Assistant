from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable

from mcp import Client, StdioServerParameters

import config

MAX_ROUNDS = 4              # tool calls the model may make before it has to answer
MAX_RESULT_CHARS = 14_000   # a tool result longer than this would push the question out of the context
URL = re.compile(r"https?://docs\.python\.org/[^\s)\]>`\"'*,]+")

RULES = """You answer questions about the Python documentation. Use the tools; never answer from memory.
- search_documentation: how to do something, or what something does.
- compare_versions: what changed between Python 3.9 and 3.13.
- find_troubleshooting_steps: an error message, a warning or a traceback.
After you have the passages, answer in a few short sentences, with a short code example if the passages
contain one. Put the Source link of the passage you used after the statement it supports. Use only what
the passages say. If they do not answer the question, say so."""

Llm = Callable[[list[dict], list[dict]], dict]      # (messages, tools) -> the assistant's message


@dataclass
class Answer:
    text: str
    calls: list[tuple[str, dict]] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)        # links from the tool results that the answer cites
    invented: list[str] = field(default_factory=list)       # links in the answer that no tool returned


def ollama(model: str) -> Llm:
    def ask(messages: list[dict], tools: list[dict]) -> dict:
        body = {"model": model, "messages": messages, "tools": tools, "stream": False, "think": False,
                "keep_alive": "10m", "options": {"temperature": 0, "num_ctx": config.CHAT_CONTEXT}}
        request = urllib.request.Request(f"{config.OLLAMA_URL}/api/chat", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                return json.load(response)["message"]
        except urllib.error.HTTPError as error:
            raise SystemExit(f"Ollama: {error.read().decode(errors='replace')}\nIs the model there? ollama pull {model}")
        except urllib.error.URLError as error:
            raise SystemExit(f"Cannot reach Ollama at {config.OLLAMA_URL} ({error.reason}). Start it: ollama serve")
    return ask


def pick_version(text: str, default: str | None = None) -> str | None:
    """The version to search: the one the text names, else the default. None if the text names both."""
    found = {v for v in config.VERSIONS if re.search(rf"(?<![\d.]){re.escape(v)}(?!\d)", text)}
    if len(found) > 1:
        return None
    return found.pop() if found else default


def clean_links(text: str) -> list[str]:
    return list(dict.fromkeys(u.rstrip(".;:") for u in URL.findall(text)))


async def answer(client: Client, llm: Llm, question: str, version: str | None = None,
                 history: list[dict] | None = None) -> Answer:
    """One question: let the model call tools until it writes an answer."""
    tools = [{"type": "function", "function": {"name": t.name, "description": t.description,
                                               "parameters": t.input_schema}}
             for t in (await client.list_tools()).tools]
    needs_version = {t["function"]["name"] for t in tools if "version" in t["function"]["parameters"]["properties"]}
    version = pick_version(question, version)
    known = f"The user runs Python {version}." if version else "The user has not said which Python version they run."
    messages = [{"role": "system", "content": f"{RULES}\n{known}"}, *(history or []),
                {"role": "user", "content": question}]
    result, returned = Answer(""), ""

    async def call(name: str, arguments: dict) -> str:
        nonlocal returned
        if version and name in needs_version:
            arguments = {**arguments, "version": version}
        result.calls.append((name, arguments))
        try:
            reply = await client.call_tool(name, arguments)
            text = "\n".join(b.text for b in reply.content if b.type == "text")
        except Exception as error:      # a tool name that does not exist, for example
            return f"Tool error: {error}"
        if reply.is_error:
            return f"Tool error: {text}"
        text = text[:MAX_RESULT_CHARS]
        returned += "\n" + text
        return text

    for round_number in range(MAX_ROUNDS + 1):
        message = await asyncio.to_thread(llm, messages, tools if round_number < MAX_ROUNDS else [])
        wanted = message.get("tool_calls") or []
        if not wanted and not returned and not result.calls and version:
            wanted = [{"function": {"name": "search_documentation", "arguments": {"query": question}}}]
            message = {"role": "assistant", "content": "", "tool_calls": wanted}
        if not wanted:
            result.text = re.sub(r"<think>.*?</think>", "", message.get("content") or "", flags=re.S).strip()
            break
        messages.append(message)
        for w in wanted:
            name, arguments = w["function"]["name"], w["function"].get("arguments") or {}
            messages.append({"role": "tool", "tool_name": name, "content": await call(name, arguments)})

    allowed = set(clean_links(returned))
    cited = clean_links(result.text)
    result.sources = [u for u in cited if u in allowed]
    result.invented = [u for u in cited if u not in allowed]
    if not result.sources:              # nothing cited: show the passages the model was given, best first
        result.sources = clean_links(returned)[:3]
    return result


def show(result: Answer) -> None:
    for name, arguments in result.calls:
        print(f"  [{name} {json.dumps(arguments, ensure_ascii=False)}]")
    print(f"\n{result.text or '(the model returned no answer)'}\n")
    if result.sources:
        print("Sources:\n" + "\n".join(f"  {u}" for u in result.sources))
    if result.invented:
        print("Warning, these links did not come from the documentation search:\n"
              + "\n".join(f"  {u}" for u in result.invented))
    if not result.calls:
        print("Note: no documentation was searched for this answer.")


async def main(args: argparse.Namespace) -> None:
    entry = json.loads((config.ROOT / ".mcp.json").read_text("utf-8"))["mcpServers"]["python-docs"]
    quiet = {"HF_HUB_VERBOSITY": "error", "TRANSFORMERS_VERBOSITY": "error", "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
    params = StdioServerParameters(command=entry["command"], args=entry["args"], cwd=config.ROOT, env=quiet)
    llm, version = ollama(args.model), args.version
    async with Client(params) as client:
        if args.question:
            show(await answer(client, llm, " ".join(args.question), version))
            return
        print(f"{args.model} with the Python 3.9 and 3.13 docs. Type a question, or \"exit\".")
        history: list[dict] = []
        while True:
            try:
                question = (await asyncio.to_thread(input, "\n> ")).strip()
            except EOFError:
                break
            if question.lower() in {"exit", "quit"}:
                break
            if not question:
                continue
            result = await answer(client, llm, question, version, history)
            version = pick_version(question) or version     # stays in force for follow-up questions
            show(result)
            # Only the text is kept: old passages would fill the small context window.
            history = [*history, {"role": "user", "content": question},
                       {"role": "assistant", "content": result.text}][-6:]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ask questions about the Python docs with a small local LLM (Ollama).")
    parser.add_argument("question", nargs="*")
    parser.add_argument("--version", choices=list(config.VERSIONS), help="version for questions that name none")
    parser.add_argument("--model", default=config.CHAT_MODEL)
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        asyncio.run(main(parser.parse_args()))
    except KeyboardInterrupt:
        sys.exit(0)
