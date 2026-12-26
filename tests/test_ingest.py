"""Chunking, metadata and incremental updates."""
import json

import config
import ingest
from conftest import DEMO, SOURCES, WAIT


def chunks_of(html, version="3.13", page="library/demo"):
    return {c["uid"].split("|", 2)[2]: c for c in ingest.parse_page(html, version, page)[1]}


def test_sections_and_api_entries_become_chunks_with_metadata():
    title, _ = ingest.parse_page(SOURCES["3.13", "library/demo"], "3.13", "library/demo")
    chunks = chunks_of(SOURCES["3.13", "library/demo"])
    assert title == "demo — Demo tools"
    assert list(chunks) == ["module-demo|0", "waiting|0", "demo.wait_for|0", "demo.timeout|0"]
    entry = chunks["demo.timeout|0"]
    assert entry["section"] == "demo — Demo tools > Waiting > demo.timeout"
    assert entry["url"] == "https://docs.python.org/3.13/library/demo.html#demo.timeout"
    assert entry["version"] == "3.13"


def test_text_is_clean_and_code_keeps_its_lines():
    chunks = chunks_of(SOURCES["3.13", "library/demo"])
    assert chunks["module-demo|0"]["text"] == "Tools for testing the parser."
    assert "¶" not in "".join(c["text"] + c["section"] for c in chunks.values())
    assert "result = wait_for(job, 5)\nprint(result)" in chunks["demo.wait_for|0"]["text"]


def test_long_text_is_split_without_losing_anything():
    sentence = "Every sentence in this long section has to survive the split. "
    html = DEMO.format(intro=sentence * 60, wait=WAIT, extra="")
    parts = [c for key, c in chunks_of(html).items() if key.startswith("waiting|")]
    assert len(parts) > 1
    assert [c["part"] for c in parts] == list(range(len(parts)))
    assert max(ingest.rough_tokens(c["text"]) for c in parts) <= config.CHUNK_TOKENS + 30
    assert " ".join(c["text"] for c in parts).split() == (sentence * 60).split()


def test_exactly_two_parts_with_a_short_tail_are_joined():
    # Regression: joining the tail of a two-part split used to raise IndexError.
    parts = ingest.split_blocks(["word " * 235, "short tail here"], 236)
    assert parts == [["word " * 235, "short tail here"]]


def test_short_api_entries_share_a_chunk_and_keep_their_anchors():
    entry = '<dl class="py attribute"><dt id="demo.{0}">demo.{0}</dt><dd><p>The {0} value.</p></dd></dl>'
    html = DEMO.format(intro="Attributes:", wait=WAIT, extra=entry.format("alpha") + entry.format("beta"))
    chunk = chunks_of(html)["demo.alpha|0"]
    assert json.loads(chunk["anchors"]) == ["demo.alpha", "demo.beta"]
    assert "The beta value." in chunk["text"]


def test_second_run_embeds_nothing(docs):
    first = docs.update()
    assert first["pages_parsed"] == 4 and first["chunks_added"] == 9
    # Three texts are the same in both versions, so they are embedded once.
    assert first["chunks_embedded"] == 7
    second = docs.update()
    assert second["pages_unchanged"] == 4
    assert docs.embed.texts == []
    assert all(second[k] == 0 for k in second if k != "pages_unchanged")


def test_editing_one_page_updates_only_that_page(docs):
    docs.update()
    before = {c.uid: c.hash for c in docs.searcher().chunks}
    docs.write("3.13", "library/demo", SOURCES["3.13", "library/demo"].replace("New ways", "Better ways"))
    stats = docs.update()
    after = {c.uid: c.hash for c in docs.searcher().chunks}
    changed = [u for u in after if before[u] != after[u]]
    assert changed == ["3.13|library/demo|waiting|0"]
    assert (stats["pages_parsed"], stats["chunks_changed"], stats["chunks_embedded"]) == (1, 1, 1)
    assert docs.embed.texts == ["demo — Demo tools > Waiting\nBetter ways to wait."]


def test_removed_sections_and_pages_disappear(docs):
    docs.update()
    docs.write("3.13", "library/demo", DEMO.format(intro="New ways to wait.", wait=WAIT, extra=""))
    stats = docs.update({"3.9": ["library/demo"], "3.13": ["library/demo", "whatsnew/3.12"]})
    uids = {c.uid for c in docs.searcher().chunks}
    assert "3.13|library/demo|demo.timeout|0" not in uids
    assert not any("oldmod" in u for u in uids)
    assert (stats["pages_removed"], stats["chunks_removed"], stats["chunks_embedded"]) == (1, 2, 0)


def test_interrupted_run_repairs_itself(docs):
    docs.update()
    docs.vec.unlink()                       # vectors lost, database still complete
    assert docs.update()["chunks_embedded"] == 7
    assert docs.searcher().vectors.shape[0] == 9
