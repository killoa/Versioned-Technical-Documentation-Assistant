"""A tiny two-version documentation set, indexed with a fake embedding function (no models needed)."""
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import ingest  # noqa: E402
from search import Searcher, tokenize  # noqa: E402

PAGES = {"3.9": ["library/demo", "library/oldmod"], "3.13": ["library/demo", "whatsnew/3.12"]}

DEMO = """<html><body><div class="body" role="main"><section id="module-demo">
<h1>demo — Demo tools<a class="headerlink" href="#module-demo">¶</a></h1>
<p>Tools for <em>testing</em> the parser.</p>
<section id="waiting"><h2>Waiting<a class="headerlink" href="#waiting">¶</a></h2>
<p>{intro}</p>
<dl class="py function"><dt class="sig" id="demo.wait_for">demo.wait_for(aw, timeout)<a class="headerlink" href="#x">¶</a></dt>
<dd><p>{wait}</p><div class="highlight"><pre>result = wait_for(job, 5)
print(result)</pre></div></dd></dl>
{extra}
</section></section></div></body></html>"""

WAIT = ("Wait for the job to complete with a timeout. If the timeout expires the job is cancelled and a "
        "TimeoutError is raised. " + "Further details about waiting follow in this sentence. " * 6)
TIMEOUT = """<dl class="py function"><dt class="sig" id="demo.timeout">demo.timeout(delay)</dt><dd><p>Return a
context manager that limits the time spent in a block. """ + "It cancels the block when the delay has passed. " * 6 + """</p></dd></dl>"""


def page(html_id: str, title: str, text: str) -> str:
    return (f'<html><body><div class="body"><section id="{html_id}"><h1>{title}</h1><p>{text}</p>'
            "</section></div></body></html>")


SOURCES = {
    ("3.9", "library/demo"): DEMO.format(intro="Old ways to wait.", wait=WAIT, extra=""),
    ("3.13", "library/demo"): DEMO.format(intro="New ways to wait.", wait=WAIT, extra=TIMEOUT),
    ("3.9", "library/oldmod"): page("module-oldmod", "oldmod", "Helpers for building packages."),
    ("3.13", "whatsnew/3.12"): page("removed", "Removed", "The oldmod module was removed. Use newmod instead."),
}


def fake_embed(texts: list[str]) -> np.ndarray:
    """Bag of words hashed into 256 buckets, so similar texts get similar vectors."""
    out = np.zeros((len(texts), 256), dtype=np.float32)
    for row, text in zip(out, texts):
        for token in tokenize(text):
            row[zlib.crc32(token.encode()) % 256] += 1
        row /= max(np.linalg.norm(row), 1e-6)
    return out


class CountingEmbed:
    """Records which texts were embedded, to prove that updates are incremental."""

    def __init__(self):
        self.texts: list[str] = []

    def __call__(self, texts: list[str]) -> np.ndarray:
        self.texts += texts
        return fake_embed(texts)


class OverlapReranker:
    """Stands in for the cross-encoder: counts shared words."""

    def scores(self, query, version, chunks):
        words = set(tokenize(query))
        return np.array([len(words & set(tokenize(c.passage))) for c in chunks], dtype=float)


class Docs:
    def __init__(self, root: Path):
        self.pages_dir, self.db, self.vec = root / "pages", root / "index" / "c.sqlite", root / "index" / "v.npz"
        self.embed = CountingEmbed()
        for (version, name), html in SOURCES.items():
            self.write(version, name, html)

    def write(self, version: str, name: str, html: str) -> None:
        path = self.pages_dir / version / f"{name}.html"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(html, "utf-8")

    def update(self, pages=PAGES) -> dict[str, int]:
        self.embed.texts.clear()
        return ingest.update_index(pages, self.pages_dir, self.db, self.vec, self.embed)

    def searcher(self) -> Searcher:
        return Searcher(self.db, self.vec, embed_query=lambda q: fake_embed([q])[0], reranker=OverlapReranker())


@pytest.fixture
def docs(tmp_path) -> Docs:
    return Docs(tmp_path)


@pytest.fixture
def searcher(docs) -> Searcher:
    docs.update()
    return docs.searcher()
