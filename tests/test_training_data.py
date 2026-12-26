"""Training data must never touch the evaluation set, and wrong passages must really be wrong."""
import json
import random

import pytest

import config
import make_pairs
from evaluate import load_questions
from search import Chunk
from train_reranker import make_batches


def chunk(uid: str, text: str, section: str = "Page > Section", anchors=None) -> Chunk:
    version, page, anchor, _ = uid.split("|")
    return Chunk(uid, version, page, "Page", section, anchor, tuple(anchors or [anchor]), "url", text, uid)


LONG = "the quick brown fox jumps over the lazy dog near the river bank every single morning"


def test_held_out_covers_both_versions_all_parts_and_near_copies():
    chunks = [
        chunk("3.13|a|x|0", LONG), chunk("3.13|a|x|1", "second part of the same section"),
        chunk("3.9|a|x|0", "older wording of the section"),
        chunk("3.13|b|copy|0", LONG + " again"),                       # near copy on another page
        chunk("3.13|a|merged|0", "short entry", anchors=["merged", "y"]),
        chunk("3.13|a|free|0", "completely unrelated words about something else entirely here"),
    ]
    questions = [{"labels": [{"page": "a", "anchor": "x"}, {"page": "a", "anchor": "y"}]}]
    assert make_pairs.held_out(chunks, questions) == {
        "3.13|a|x|0", "3.13|a|x|1", "3.9|a|x|0", "3.13|b|copy|0", "3.13|a|merged|0"}


def test_negatives_skip_second_right_answers_and_blocked_passages():
    right = chunk("3.13|log|logging.debug|0", "right")
    twin = chunk("3.9|log|logging.debug|0", "same section, wrong version")
    candidates = [chunk("3.13|log|top1|0", "t"), chunk("3.13|log|top2|0", "t"),        # too likely to be right
                  chunk("3.13|log|logging.debug|1", "another part of the right section"),
                  chunk("3.13|log|logging.Logger.debug|0", "same method on another object"),
                  chunk("3.13|log|blocked|0", "evaluation passage"),
                  *(chunk(f"3.13|log|wrong{i}|0", "wrong") for i in range(5))]
    picked = make_pairs.pick_negatives({"chunk": right}, candidates, twin, {"3.13|log|blocked|0"}, random.Random(1))
    assert len(picked) == make_pairs.NEGATIVES
    assert picked[0] == twin
    assert all(c.anchor.startswith("wrong") for c in picked[1:])


def test_heading_is_removed_from_the_passage():
    c = chunk("3.13|faq|how|0", "Use shutil.", section="Library FAQ > How do I copy a file?")
    assert make_pairs.heading_question(c) == "How do I copy a file?"
    assert make_pairs.without_heading(c) == "Library FAQ\nUse shutil."


def test_batches_use_every_group_once():
    groups = [{"id": i, "texts": [("q", "x" * (i * 7 % 50))]} for i in range(53)]
    batches = make_batches(groups, 8, random.Random(0))
    assert sorted(g["id"] for b in batches for g in b) == list(range(53))
    assert max(map(len, batches)) == 8


@pytest.mark.skipif(not config.PAIRS_PATH.exists() or not config.DB_PATH.exists(),
                    reason="training data not built; run src/make_pairs.py")
def test_real_training_data_is_clean():
    from search import Searcher

    pairs = [json.loads(line) for line in config.PAIRS_PATH.read_text("utf-8").splitlines()]
    questions = load_questions()
    blocked = make_pairs.held_out(Searcher().chunks, questions)
    asked = {q["question"].lower() for q in questions}
    sections = {"train": set(), "validation": set()}
    for p in pairs:
        passages = [p["positive"], *p["negatives"]]
        assert not {x["uid"] for x in passages} & blocked
        assert p["question"].lower() not in asked
        assert p["positive"]["version"] == p["version"]
        assert len(p["negatives"]) == make_pairs.NEGATIVES
        sections[p["split"]].add(tuple(p["positive"]["uid"].split("|")[1:3]))
    assert not sections["train"] & sections["validation"]
