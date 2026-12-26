"""Version filter, ranking, metrics and the evaluation file itself."""
import json

import pytest

import config
import ingest
from evaluate import bootstrap_difference, first_hit, is_relevant, load_questions, metrics, normalize
from search import format_pair, rrf, tokenize


@pytest.mark.parametrize("version", ["3.9", "3.13"])
@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_filter_never_returns_the_other_version(searcher, version, mode):
    for query in ("ways to wait", "oldmod removed", "wait_for timeout"):
        found = searcher.retrieve(query, version, k=50, mode=mode)
        assert found and {c.version for c in found} == {version}


def test_same_question_gets_the_answer_of_each_version(searcher):
    question = "context manager that limits the time spent in a block"
    assert searcher.search(question, "3.13")[0][0].anchor == "demo.timeout"
    assert all(c.anchor != "demo.timeout" for c, _ in searcher.search(question, "3.9"))


def test_unknown_version_is_rejected(searcher):
    with pytest.raises(ValueError, match="Unknown version '2.7'"):
        searcher.search("anything", "2.7")


def test_page_filter(searcher):
    found = searcher.retrieve("oldmod", "3.13", pages=("whatsnew/",))
    assert {c.page for c in found} == {"whatsnew/3.12"}


def test_tokenizer_splits_names_but_keeps_them_whole():
    assert tokenize("asyncio.wait_for") == ["asyncio.wait_for", "asyncio", "wait_for", "wait"]
    assert tokenize("ModuleNotFoundError") == ["modulenotfounderror", "module", "not", "found", "error"]


def test_rrf_prefers_items_found_by_both_lists():
    assert rrf([1, 2, 3], [4, 2, 5])[0] == 2


def test_version_tags():
    assert format_pair("q", "3.9", "3.13", "text", tags=True) == ("Python 3.9: q", "Python 3.13: text")
    assert format_pair("q", "3.9", "3.13", "text", tags=False) == ("q", "text")


def test_metrics_by_hand():
    # Correct passage at rank 1, rank 4, rank 12 and never.
    result = metrics([1, 4, 12, None])
    assert result == {"recall@1": 0.25, "recall@5": 0.5, "recall@10": 0.5, "mrr@10": (1 + 0.25) / 4}


def test_bootstrap_interval_contains_the_mean():
    mean, low, high = bootstrap_difference([2, 2, 1, None], [1, 1, 1, 2], rounds=500)
    assert mean == pytest.approx(0.375) and low <= mean <= high


def test_relevance_needs_the_right_version_section_and_quote(searcher):
    question = {"version": "3.13", "labels": [
        {"page": "library/demo", "anchor": "demo.timeout", "evidence": "limits the  time spent"}]}
    relevant = [c.uid for c in searcher.chunks if is_relevant(c, question)]
    assert relevant == ["3.13|library/demo|demo.timeout|0"]
    question["labels"][0]["evidence"] = "not in the text"
    assert first_hit(searcher.chunks, question) is None


# ---------------------------------------------------------------- the real evaluation file

def test_evaluation_set_has_the_planned_shape():
    questions = load_questions()
    assert len(questions) == 60 and len({q["id"] for q in questions}) == 60
    assert sum(q["version"] == "3.9" for q in questions) == 30
    pairs = [q for q in questions if q["type"] == "version-diff"]
    assert len(pairs) == 10
    for name in {q["pair"] for q in pairs}:
        a, b = (q for q in pairs if q["pair"] == name)
        assert a["question"] == b["question"] and {a["version"], b["version"]} == {"3.9", "3.13"}


@pytest.mark.skipif(not config.PAGES_DIR.exists(), reason="docs not downloaded; run src/ingest.py")
def test_every_label_points_to_a_real_passage():
    questions = load_questions()
    needed = {(q["version"], label["page"]) for q in questions for label in q["labels"]}
    pages = {key: ingest.parse_page((config.PAGES_DIR / key[0] / f"{key[1]}.html").read_text("utf-8"), *key)[1]
             for key in needed}
    for q in questions:
        for label in q["labels"]:
            assert any(label["anchor"] in json.loads(c["anchors"])
                       and normalize(label["evidence"]) in normalize(c["text"])
                       for c in pages[q["version"], label["page"]]), (q["id"], label)
