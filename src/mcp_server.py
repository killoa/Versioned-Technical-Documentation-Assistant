from __future__ import annotations

import difflib
import re
import sys
import threading
from typing import Annotated, Literal

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from pydantic import Field

from search import Chunk, Searcher, rrf

Version = Literal["3.9", "3.13"]
OLD, NEW = "3.9", "3.13"
READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=False)

INSTRUCTIONS = """Official Python documentation for versions 3.9 and 3.13 (a subset: asyncio, typing,
datetime, zoneinfo, pathlib, subprocess, logging, venv, dataclasses, importlib.metadata, shutil,
sqlite3, json, exceptions, tutorial pages, FAQs and What's New).

Always pass the Python version the user is working with; ask if it is unknown and it matters.
Answer only from the returned passages and cite the link of every passage you use. If the passages
do not contain the answer, say so instead of answering from memory."""

server = MCPServer("python-docs", instructions=INSTRUCTIONS, log_level="WARNING")

_searcher: Searcher | None = None
_lock = threading.Lock()


def get_searcher() -> Searcher:
    """Load the index and both models once. The first caller waits, later ones do not."""
    global _searcher
    with _lock:
        if _searcher is None:
            searcher = Searcher()
            searcher.search("warm up", searcher.versions[0], k=1)
            _searcher = searcher
        return _searcher


def show(chunks: list[Chunk], start: int = 1) -> str:
    return "\n\n".join(f"[{i}] {c.section} (Python {c.version})\nSource: {c.url}\n{c.text}"
                       for i, c in enumerate(chunks, start))


@server.tool(annotations=READ_ONLY)
def search_documentation(
    query: Annotated[str, Field(description="A question or keywords, in English")],
    version: Annotated[Version, Field(description="Python version the user runs")],
    k: Annotated[int, Field(description="Number of passages to return", ge=1, le=10)] = 5,
) -> str:
    """Search the Python documentation of one version. Returns passages with citation links.

    Only passages from the requested version are returned."""
    hits = get_searcher().search(query, version, k)
    return f"{len(hits)} passages from the Python {version} docs, best first.\n\n{show([c for c, _ in hits])}"


# ---------------------------------------------------------------- compare_versions

def home_page(searcher: Searcher, version: str, page: str, anchor: str) -> str | None:
    """The page that documents an anchor in one version. API entries are followed to another page."""
    pages = [c.page for c in searcher.chunks
             if c.version == version and anchor in c.anchors and not c.page.startswith("whatsnew/")]
    if page in pages:
        return page
    # Only dotted names (asyncio.run) mean the same thing everywhere; "examples" does not.
    return pages[0] if pages and "." in anchor else None


def matching_chunks(searcher: Searcher, page: str, anchor: str) -> dict[str, list[Chunk]]:
    """The chunks to compare for one anchor, per version; empty where it is not documented.

    Short API entries share a chunk, and the grouping differs between versions. So the anchors that
    share a chunk with this one are added until both versions cover the same entries."""
    homes = {v: home_page(searcher, v, page, anchor) for v in (OLD, NEW)}
    pages = {p for p in homes.values() if p}
    anchors, size = {anchor}, 0
    found: dict[str, list[Chunk]] = {}
    while len(anchors) > size:
        size = len(anchors)
        found = {v: [c for c in searcher.chunks
                     if home and c.version == v and c.page in pages and anchors & set(c.anchors)]
                 for v, home in homes.items()}
        anchors.update(a for chunks in found.values() for c in chunks for a in c.anchors)
    return found


def section_text(chunks: list[Chunk]) -> list[str]:
    """All lines of some chunks. Wording that only changed in style is evened out."""
    return [re.sub(r"\bNew in version\b", "Added in version", line) for c in chunks for line in c.text.split("\n")]


def describe_change(page: str, anchor: str, found: dict[str, list[Chunk]], max_lines: int = 14) -> str:
    """found: the result of matching_chunks for this page and anchor."""
    name = f"{page}#{anchor}"
    if not found[OLD]:
        return f"- {name}: only in the {NEW} docs"
    if not found[NEW]:
        return f"- {name}: only in the {OLD} docs"
    was, now = (next(c.page for c in found[v] if anchor in c.anchors) for v in (OLD, NEW))
    if was != now:
        name += f" (moved from {was} to {now})"
    old, new = section_text(found[OLD]), section_text(found[NEW])
    if old == new:
        return f"- {name}: same text in both versions"
    diff = [f"{d[0]} {d[1:]}" for d in difflib.unified_diff(old, new, lineterm="", n=0)
            if d[:1] in "+-" and d[:3] not in ("+++", "---")]
    shown = [d if len(d) <= 300 else d[:300] + "..." for d in diff[:max_lines]]
    more = f"\n    ({len(diff) - max_lines} more changed lines)" if len(diff) > max_lines else ""
    return f"- {name}: changed (- is {OLD}, + is {NEW})\n    " + "\n    ".join(shown) + more


@server.tool(annotations=READ_ONLY)
def compare_versions(
    topic: Annotated[str, Field(description="A feature, function or task, e.g. 'asyncio timeouts'")],
) -> str:
    """Compare what the Python 3.9 and 3.13 docs say about a topic.

    Returns the best passages of each version, what changed in those sections, and related
    What's New entries for 3.10 to 3.13."""
    searcher = get_searcher()
    reference = tuple(sorted({c.page for c in searcher.chunks if not c.page.startswith("whatsnew/")}))
    old = [c for c, _ in searcher.search(topic, OLD, 3, pages=reference)]
    new = [c for c, _ in searcher.search(topic, NEW, 3, pages=reference)]
    news = [c for c, _ in searcher.search(topic, NEW, 3, pages=("whatsnew/",))]
    sections = dict.fromkeys((c.page, c.anchor) for pair in zip(new, old) for c in pair)
    described: dict[frozenset[str], str] = {}       # sections compared through the same chunks appear once
    for page, anchor in sections:
        found = matching_chunks(searcher, page, anchor)
        key = frozenset(c.uid for chunks in found.values() for c in chunks)
        described.setdefault(key, describe_change(page, anchor, found))
    changes = "\n".join(described.values())
    return (f"## Python {OLD}\n\n{show(old)}\n\n## Python {NEW}\n\n{show(new, len(old) + 1)}\n\n"
            f"## Section by section\n\n{changes}\n\n"
            f"## Possibly related What's New entries (3.10 to 3.13)\n\n{show(news, len(old) + len(new) + 1)}")


# ---------------------------------------------------------------- find_troubleshooting_steps

def parse_error(error: str) -> tuple[str, str | None]:
    """A message or a full traceback -> (the line worth searching for, the name that is missing)."""
    lines = [line.strip() for line in error.strip().splitlines() if line.strip()]
    typed = [m.group(0) for line in lines
             if (m := re.search(r"\b\w*(?:Error|Exception|Warning|Interrupt|Exit)\b.*", line))]
    message = typed[-1] if typed else " ".join(lines)
    name = None
    if m := re.search(r"No module named '([\w.]+)'", message):
        name = m.group(1)
    elif m := re.search(r"module '([\w.]+)' has no attribute '(\w+)'", message):
        name = f"{m.group(1)}.{m.group(2)}"
    elif m := re.search(r"cannot import name '(\w+)' from '([\w.]+)'", message):
        name = f"{m.group(2)}.{m.group(1)}"
    return message[:500], name


def where_documented(searcher: Searcher, name: str) -> list[str]:
    """Versions whose indexed pages document a module, function or class.

    What's New is left out: its heading for a removed module has the module's name as anchor. The page
    name counts too, because some module pages (library/typing in 3.13) have no "module-" anchor."""
    anchors = {name, f"module-{name}"}
    return [v for v in (OLD, NEW)
            if any(c.version == v and not c.page.startswith("whatsnew/")
                   and (c.page == f"library/{name}" or anchors & set(c.anchors)) for c in searcher.chunks)]


@server.tool(annotations=READ_ONLY)
def find_troubleshooting_steps(
    error: Annotated[str, Field(description="The error message or the full traceback")],
    version: Annotated[Version, Field(description="Python version that raised the error")],
) -> str:
    """Find documentation that explains an error or warning and how to fix it.

    Also reports when the missing name is documented in the other Python version, which
    points to a version mismatch."""
    searcher = get_searcher()
    message, name = parse_error(error)
    queries = [message]
    if name:
        queries += [name, f"{name} module removed or deprecated, what to use instead"]
    by_uid = {c.uid: c for q in queries for c in searcher.retrieve(q, version)}
    order = rrf(*([c.uid for c in searcher.retrieve(q, version)] for q in queries))
    candidates = [by_uid[uid] for uid in order[:20]]
    question = f"{name}: removed or deprecated, what to use instead?" if name else message
    hits = [c for c, _ in searcher.rerank(question, version, candidates)[:5]]

    head = [f"Error: {message}"]
    if name:
        found = where_documented(searcher, name)
        if found and version not in found:
            head.append(f"Version check: '{name}' is documented for Python {', '.join(found)} but not for "
                        f"{version}. This looks like a version mismatch.")
        elif found:
            head.append(f"Version check: '{name}' is documented for Python {', '.join(found)}, so the name should "
                        "exist. Check the spelling, the interpreter in use and local files with the same name.")
        else:
            head.append(f"Version check: '{name}' has no entry of its own in the indexed pages, which cover "
                        "only part of the docs.")
    return "\n".join(head) + f"\n\nPassages from the Python {version} docs:\n\n{show(hits)}"


if __name__ == "__main__":
    # Models load in the background so the client's connection does not time out.
    threading.Thread(target=get_searcher, daemon=True).start()
    try:
        server.run("stdio")
    except KeyboardInterrupt:
        sys.exit(0)
