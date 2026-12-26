"""Build the reranker's training data: questions, each with one right and several wrong passages.

    python src/make_pairs.py

Questions come from three places:
  synthetic  natural questions written by an LLM (Claude) for sampled passages
  heading    FAQ headings that already are questions, e.g. "How do I copy a file?"
  api        simple templates around function and class names

The wrong passages ("hard negatives") are ones our own search ranks highly for that question,
plus the same section from the wrong Python version.

Nothing the evaluation set touches is used here. See held_out().
"""
from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter, defaultdict

import config
from evaluate import load_questions
from search import Chunk, Searcher

SEED = 13
NEGATIVES = 4               # wrong passages per question
VALIDATION_SHARE = 0.2
MAX_PER_SOURCE = {"heading": 200, "api": 120}
API_TEMPLATES = ["How do I use {name}?", "What does {name} do?", "{name}", "{name} arguments and behaviour",
                 "When should I use {name}?"]


def shingles(text: str, n: int = 6) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def held_out(chunks: list[Chunk], questions: list[dict]) -> set[str]:
    """Chunks that must stay out of training, as right or as wrong passages:
      - every part of every section the evaluation labels, in BOTH versions;
      - near copies of those, found by shared runs of six words."""
    labels = {(label["page"], label["anchor"]) for q in questions for label in q["labels"]}
    out = {c.uid for c in chunks if any((c.page, a) in labels for a in c.anchors)}
    seen = set().union(*(shingles(c.text) for c in chunks if c.uid in out)) if out else set()
    for c in chunks:
        own = shingles(c.text)
        if c.uid not in out and own and len(own & seen) / len(own) >= 0.5:
            out.add(c.uid)
    return out


def heading_question(chunk: Chunk) -> str | None:
    heading = chunk.section.split(" > ")[-1]
    return heading if heading.endswith("?") else None


def without_heading(chunk: Chunk) -> str:
    """Drop the heading a question was made from. Otherwise the model only learns to spot the copy."""
    return " > ".join(chunk.section.split(" > ")[:-1]) + "\n" + chunk.text


def collect_questions(chunks: list[Chunk], rng: random.Random) -> list[dict]:
    """chunks: only those allowed in training."""
    by_uid = {c.uid: c for c in chunks}
    items: list[dict] = []
    if config.SYNTHETIC_PATH.exists():
        for line in config.SYNTHETIC_PATH.read_text("utf-8").splitlines():
            row = json.loads(line)
            if row["uid"] in by_uid:            # skips passages that became part of the evaluation set
                items.append({"source": "synthetic", "question": row["question"], "chunk": by_uid[row["uid"]]})

    pools: dict[str, list[dict]] = defaultdict(list)
    first_parts = [c for c in chunks if c.uid.endswith("|0") and len(c.text.split()) >= 25]
    rng.shuffle(first_parts)
    used: set[tuple[str, str]] = set()
    for c in first_parts:
        if (c.page, c.anchor) in used:          # one version per section
            continue
        is_api = "." in c.anchor and len(c.anchors) == 1
        question = rng.choice(API_TEMPLATES).format(name=c.anchor) if is_api else heading_question(c)
        if question:
            used.add((c.page, c.anchor))
            pools["api" if is_api else "heading"].append(
                {"source": "api" if is_api else "heading", "question": question, "chunk": c})
    for source, pool in pools.items():
        items += pool[:MAX_PER_SOURCE[source]]
    return items


def pick_negatives(item: dict, candidates: list[Chunk], twin: Chunk | None, blocked: set[str],
                   rng: random.Random) -> list[Chunk]:
    right = item["chunk"]
    last_name = right.anchor.split(".")[-1]
    usable = [c for rank, c in enumerate(candidates)
              if rank >= 2                                      # the very top may be a second right answer
              and c.uid not in blocked
              and (c.page, c.anchor) != (right.page, right.anchor)
              and c.anchor.split(".")[-1] != last_name          # logging.debug and Logger.debug
              and right.anchor not in c.anchors]
    wrong_version = [twin] if twin and twin.uid not in blocked else []
    return wrong_version + rng.sample(usable, min(len(usable), NEGATIVES - len(wrong_version)))


def build(searcher: Searcher, questions: list[dict], rng: random.Random) -> list[dict]:
    blocked = held_out(searcher.chunks, questions)
    allowed = [c for c in searcher.chunks if c.uid not in blocked]
    items = collect_questions(allowed, rng)
    vectors = searcher.embedder.encode([config.EMBED_QUERY_PREFIX + i["question"] for i in items],
                                       batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    lookup = {i["question"]: v for i, v in zip(items, vectors)}
    searcher._embed_query = lookup.__getitem__

    twins = {(c.version, c.page, c.anchor, c.uid.rsplit("|", 1)[1]): c for c in searcher.chunks}
    # Split by section, so validation asks about sections the model never saw in training.
    sections = sorted({(i["chunk"].page, i["chunk"].anchor) for i in items if i["source"] != "api"})
    validation = set(rng.sample(sections, int(len(sections) * VALIDATION_SHARE)))

    pairs = []
    for item in items:
        right = item["chunk"]
        other = "3.9" if right.version == "3.13" else "3.13"
        twin = twins.get((other, right.page, right.anchor, right.uid.rsplit("|", 1)[1]))
        candidates = searcher.retrieve(item["question"], right.version, k=25)
        negatives = pick_negatives(item, candidates, twin, blocked, rng)
        if len(negatives) < NEGATIVES:
            continue
        text = without_heading if item["source"] == "heading" else (lambda c: c.passage)
        pairs.append({
            "split": "validation" if (right.page, right.anchor) in validation else "train",
            "source": item["source"], "question": item["question"], "version": right.version,
            "positive": {"uid": right.uid, "version": right.version, "text": text(right)},
            "negatives": [{"uid": c.uid, "version": c.version, "text": text(c)} for c in negatives]})
    used = {p["positive"]["uid"] for p in pairs} | {n["uid"] for p in pairs for n in p["negatives"]}
    assert not used & blocked, "an evaluation passage leaked into the training data"
    return pairs


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    searcher, questions = Searcher(), load_questions()
    pairs = build(searcher, questions, random.Random(SEED))
    config.PAIRS_PATH.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs), "utf-8")
    print(f"{len(held_out(searcher.chunks, questions))} of {len(searcher.chunks)} chunks held out for evaluation")
    print(f"{len(pairs)} questions with {NEGATIVES} wrong passages each -> {config.PAIRS_PATH}")
    for (split, source), n in sorted(Counter((p["split"], p["source"]) for p in pairs).items()):
        print(f"  {split:10} {source:10} {n}")
    wrong = sum(n["version"] != p["version"] for p in pairs for n in p["negatives"])
    print(f"  wrong-version passages among the negatives: {wrong}")


if __name__ == "__main__":
    main()
