"""Score every retrieval setup on the same 60 questions.

    python src/evaluate.py              score all systems and print the tables
    python src/evaluate.py --failures   also list the questions the final system gets wrong

A passage counts as correct when it comes from a labelled section of the right version AND
contains the quote that answers the question. So a chunk from the right page that does not
hold the answer is still a miss.

Recall@k = share of questions with at least one correct passage in the top k. (Labels are
           alternative answers, so finding one is enough. Some papers call this Hit@k.)
MRR@10   = average of 1/rank of the first correct passage, 0 when it is not in the top 10.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

import config
from search import Chunk, Reranker, Searcher

KS = (1, 5, 10)


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def load_questions() -> list[dict]:
    return [json.loads(line) for line in config.EVAL_PATH.read_text("utf-8").splitlines() if line.strip()]


def is_relevant(chunk: Chunk, question: dict) -> bool:
    if chunk.version != question["version"]:
        return False
    return any(chunk.page == label["page"] and label["anchor"] in chunk.anchors
               and normalize(label["evidence"]) in normalize(chunk.text) for label in question["labels"])


def first_hit(ranked: list[Chunk], question: dict) -> int | None:
    """Rank (from 1) of the first correct passage."""
    return next((i for i, c in enumerate(ranked, 1) if is_relevant(c, question)), None)


def metrics(ranks: list[int | None]) -> dict[str, float]:
    out = {f"recall@{k}": float(np.mean([r is not None and r <= k for r in ranks])) for k in KS}
    out["mrr@10"] = float(np.mean([1 / r if r is not None and r <= 10 else 0.0 for r in ranks]))
    return out


def reciprocal(ranks: list[int | None]) -> np.ndarray:
    return np.array([1 / r if r is not None and r <= 10 else 0.0 for r in ranks])


def bootstrap_difference(a: list[int | None], b: list[int | None], rounds: int = 10_000) -> tuple[float, float, float]:
    """MRR of b minus MRR of a, with a 95% interval from resampling the questions."""
    diff = reciprocal(b) - reciprocal(a)
    picks = np.random.default_rng(0).integers(0, len(diff), (rounds, len(diff)))
    low, high = np.percentile(diff[picks].mean(axis=1), [2.5, 97.5])
    return float(diff.mean()), float(low), float(high)


class ScoreCache:
    """Reranker scores on disk, keyed by the model's weights and the exact text pair."""

    def __init__(self, reranker: Reranker, model_dir: str):
        self.reranker = reranker
        weights = Path(model_dir) / "model.safetensors"
        key = hashlib.sha256(weights.read_bytes()).hexdigest()[:16] if weights.exists() else model_dir.replace("/", "_")
        self.path = config.CACHE_DIR / f"rerank-{key}-{config.RERANK_MAX_LENGTH}.json"
        self.scores: dict[str, float] = json.loads(self.path.read_text()) if self.path.exists() else {}

    @staticmethod
    def key(pair: tuple[str, str]) -> str:
        return hashlib.sha256("\0".join(pair).encode()).hexdigest()[:24]

    def rank(self, jobs: list[tuple[str, str, list[Chunk]]]) -> list[list[Chunk]]:
        """jobs: (question, version, candidates) -> the candidates of each job, best first."""
        pairs = [[self.reranker.pair(q, v, c) for c in chunks] for q, v, chunks in jobs]
        todo = {self.key(p): p for row in pairs for p in row if self.key(p) not in self.scores}
        if todo:
            values = self.reranker.model.predict(list(todo.values()), batch_size=32, show_progress_bar=False)
            self.scores.update(zip(todo, map(float, values)))
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.scores))
        ranked = []
        for (_, _, chunks), row in zip(jobs, pairs):
            values = np.array([self.scores[self.key(p)] for p in row])
            ranked.append([chunks[i] for i in np.argsort(-values, kind="stable")])
        return ranked


def rerankers() -> dict[str, tuple[Reranker, str]]:
    base = config.model_path(config.RERANK_MODEL)
    found = {"original reranker": (Reranker(base), base)}
    info = config.FINETUNED_DIR / "training_info.json"
    if info.exists():
        tags = json.loads(info.read_text("utf-8"))["version_tags"]
        if tags:    # same input format as the fine-tuned model, so the comparison is fair
            found["original reranker, version in text"] = (Reranker(base, True), base)
        found["fine-tuned reranker"] = (Reranker(config.FINETUNED_DIR, tags), str(config.FINETUNED_DIR))
    return found


def evaluate(searcher: Searcher, questions: list[dict]) -> dict:
    """Return the ranked lists of every system, with and without the version filter."""
    results: dict[str, dict[str, list[list[Chunk]]]] = {"filtered": {}, "unfiltered": {}}
    vectors = searcher.embedder.encode([config.EMBED_QUERY_PREFIX + q["question"] for q in questions],
                                       normalize_embeddings=True, show_progress_bar=False)
    lookup = {q["question"]: v for q, v in zip(questions, vectors)}
    searcher._embed_query = lookup.__getitem__

    for mode, name in (("bm25", "BM25"), ("dense", "embeddings"), ("hybrid", "hybrid")):
        results["filtered"][name] = [searcher.retrieve(q["question"], q["version"], mode=mode) for q in questions]
    results["unfiltered"]["hybrid"] = [searcher.retrieve(q["question"], None) for q in questions]

    for name, (reranker, path) in rerankers().items():
        cache = ScoreCache(reranker, path)
        for setting in results:
            jobs = [(q["question"], q["version"], chunks)
                    for q, chunks in zip(questions, results[setting]["hybrid"])]
            results[setting][f"hybrid + {name}"] = cache.rank(jobs)
    return results


def table(rows: list[list[str]]) -> str:
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    lines = ["| " + " | ".join(c.ljust(w) for c, w in zip(r, widths)) + " |" for r in rows]
    lines.insert(1, "|" + "|".join("-" * (w + 2) for w in widths) + "|")
    return "\n".join(lines)


def report(results: dict, questions: list[dict]) -> str:
    out = [f"### Version filter on ({len(questions)} questions)", ""]
    rows = [["System", *(f"Recall@{k}" for k in KS), "MRR@10"]]
    ranks = {}
    for name, ranked in results["filtered"].items():
        ranks[name] = [first_hit(r, q) for r, q in zip(ranked, questions)]
        rows.append([name, *(f"{v:.3f}" for v in metrics(ranks[name]).values())])
    out += [table(rows), "", f"### Version filter off ({len(questions)} questions)", ""]

    rows = [["System", *(f"Recall@{k}" for k in KS), "MRR@10", "Top result from wrong version"]]
    for name, ranked in results["unfiltered"].items():
        r = [first_hit(x, q) for x, q in zip(ranked, questions)]
        wrong = np.mean([x[0].version != q["version"] for x, q in zip(ranked, questions)])
        rows.append([name, *(f"{v:.3f}" for v in metrics(r).values()), f"{wrong:.0%}"])
    out += [table(rows), ""]

    out += ["### Differences in MRR@10, version filter on", ""]
    rows = [["Comparison", "Difference", "95% interval", "Questions better / worse"]]
    names = list(ranks)
    comparisons = [("hybrid", n) for n in names if n.startswith("hybrid +")]
    if "hybrid + fine-tuned reranker" in names:
        comparisons += [(n, "hybrid + fine-tuned reranker") for n in names if n.startswith("hybrid + original")]
    for a, b in comparisons:
        mean, low, high = bootstrap_difference(ranks[a], ranks[b])
        delta = reciprocal(ranks[b]) - reciprocal(ranks[a])
        rows.append([f"{b} vs {a}", f"{mean:+.3f}", f"{low:+.3f} to {high:+.3f}",
                     f"{(delta > 0).sum()} / {(delta < 0).sum()}"])
    out += [table(rows), ""]

    out += ["### MRR@10 by question type, version filter on", ""]
    kinds = sorted({q["type"] for q in questions})
    rows = [["System", *(f"{k} ({sum(q['type'] == k for q in questions)})" for k in kinds)]]
    for name in names:
        rows.append([name, *(f"{metrics([r for r, q in zip(ranks[name], questions) if q['type'] == k])['mrr@10']:.3f}"
                             for k in kinds)])
    out += [table(rows)]
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--failures", action="store_true", help="show questions the last system misses")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    start = time.time()
    questions = load_questions()
    results = evaluate(Searcher(), questions)
    text = report(results, questions)
    print(text)

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / "metrics.md").write_text(text + "\n", "utf-8")
    detail = [{"id": q["id"], "version": q["version"], "type": q["type"], "question": q["question"],
               "rank": {name: first_hit(ranked[i], q) for name, ranked in results["filtered"].items()},
               "top3": {name: [c.uid for c in ranked[i][:3]] for name, ranked in results["filtered"].items()}}
              for i, q in enumerate(questions)]
    (config.RESULTS_DIR / "per_question.json").write_text(json.dumps(detail, indent=1, ensure_ascii=False), "utf-8")
    print(f"\n{time.time() - start:.0f}s. Details per question: {config.RESULTS_DIR / 'per_question.json'}")

    if args.failures:
        last = list(results["filtered"])[-1]
        for d in detail:
            if d["rank"][last] != 1:
                print(f"\n{d['id']} [{d['version']}] {d['question']}\n   first correct passage at rank "
                      f"{d['rank'][last]}; top result: {d['top3'][last][0]}")


if __name__ == "__main__":
    main()
