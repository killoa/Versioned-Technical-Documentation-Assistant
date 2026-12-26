"""Version-aware hybrid search: BM25 + embeddings, merged by rank, then a reranker.

    python src/search.py 3.13 "How do I limit how long a block of async code runs?"

The version filter is applied before ranking, so a passage from the wrong version can
never be returned. `version=None` switches the filter off; only the evaluation uses that.
"""
from __future__ import annotations

import json
import re
import sqlite3
import sys
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

import config

STOPWORDS = set("a an and are as at be by can do does for from how i if in into is it its my of on or "
                "so that the then there this to was what when where which why will with you your".split())
RRF_K = 60          # usual constant for reciprocal rank fusion
FUSION_DEPTH = 50   # results taken from each retriever before merging


@dataclass(frozen=True)
class Chunk:
    uid: str
    version: str
    page: str
    title: str
    section: str
    anchor: str
    anchors: tuple[str, ...]
    url: str
    text: str
    hash: str

    @property
    def passage(self) -> str:
        """What the embedding model saw, and what the reranker reads."""
        return f"{self.section}\n{self.text}"


def tokenize(text: str) -> list[str]:
    """Keep dotted names whole and also index their parts: asyncio.wait_for, asyncio, wait_for, wait."""
    tokens: list[str] = []
    for word in re.findall(r"[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*", text):
        parts = [word]
        if "." in word:
            parts += word.split(".")
        for p in list(parts):
            if "." in p:            # its parts are already in the list
                continue
            if "_" in p.strip("_"):
                parts += p.split("_")
            elif re.search(r"[a-z][A-Z]", p):                       # ModuleNotFoundError
                parts += re.findall(r"[A-Z]?[a-z0-9]+|[A-Z]+(?![a-z])", p)
        tokens += [t for t in dict.fromkeys(p.lower() for p in parts) if t and t not in STOPWORDS]
    return tokens


def rrf(*rankings: list[int]) -> list[int]:
    """Reciprocal rank fusion: an item scores 1/(60 + rank) in every list where it appears."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0.0) + 1 / (RRF_K + rank)
    return sorted(scores, key=lambda i: -scores[i])


class Reranker:
    """A cross-encoder reads question and passage together and returns one relevance score."""

    def __init__(self, model: str | Path, version_tags: bool = False):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(str(model), max_length=config.RERANK_MAX_LENGTH)
        self.version_tags = version_tags

    def pair(self, query: str, version: str, chunk: Chunk) -> tuple[str, str]:
        return format_pair(query, version, chunk.version, chunk.passage, self.version_tags)

    def scores(self, query: str, version: str, chunks: list[Chunk]) -> np.ndarray:
        pairs = [self.pair(query, version, c) for c in chunks]
        return np.asarray(self.model.predict(pairs, batch_size=32, show_progress_bar=False))


def format_pair(query: str, wanted: str, version: str, passage: str, tags: bool) -> tuple[str, str]:
    """With tags on, both sides name their version so the model can learn to compare them."""
    if not tags:
        return query, passage
    return f"Python {wanted}: {query}", f"Python {version}: {passage}"


def default_reranker() -> Reranker:
    """The fine-tuned reranker when it is present and was chosen, otherwise the original."""
    info = config.FINETUNED_DIR / "training_info.json"
    if info.exists():
        meta = json.loads(info.read_text("utf-8"))
        if meta.get("use_in_search"):
            return Reranker(config.FINETUNED_DIR, version_tags=meta["version_tags"])
    return Reranker(config.model_path(config.RERANK_MODEL))


class Searcher:
    def __init__(self, db_path: Path = config.DB_PATH, vec_path: Path = config.VEC_PATH,
                 embed_query=None, reranker: Reranker | None = None):
        if not db_path.exists():
            raise FileNotFoundError(f"No index at {db_path}. Run: python src/ingest.py")
        db = sqlite3.connect(db_path)
        rows = db.execute("SELECT uid, version, page, title, section, anchor, anchors, url, text, hash"
                          " FROM chunks ORDER BY version, page, position").fetchall()
        db.close()
        self.chunks = [Chunk(*r[:6], tuple(json.loads(r[6])), *r[7:]) for r in rows]
        with np.load(vec_path) as f:
            row_of = {h: i for i, h in enumerate(f["hashes"].tolist())}
            self.vectors = f["vectors"][[row_of[c.hash] for c in self.chunks]]
        self.versions = sorted({c.version for c in self.chunks})
        self._embed_query = embed_query
        self._reranker = reranker
        self._bm25: dict[str | None, tuple[BM25Okapi, np.ndarray]] = {}

    # Models load on first use, so importing this module or starting the MCP server stays quick.
    @cached_property
    def embedder(self):
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(config.model_path(config.EMBED_MODEL))

    @property
    def reranker(self) -> Reranker:
        if self._reranker is None:
            self._reranker = default_reranker()
        return self._reranker

    def embed_query(self, query: str) -> np.ndarray:
        if self._embed_query:
            return self._embed_query(query)
        return self.embedder.encode(config.EMBED_QUERY_PREFIX + query, normalize_embeddings=True,
                                    show_progress_bar=False)

    def positions(self, version: str | None, pages: tuple[str, ...] | None = None) -> np.ndarray:
        """Row numbers a search may return. This is the version filter."""
        if version is not None and version not in self.versions:
            raise ValueError(f"Unknown version {version!r}. Available: {', '.join(self.versions)}")
        return np.array([i for i, c in enumerate(self.chunks)
                         if (version is None or c.version == version)
                         and (pages is None or c.page.startswith(pages))], dtype=int)

    def bm25_ranking(self, query: str, version: str | None, allowed: np.ndarray) -> list[int]:
        if version not in self._bm25:
            rows = self.positions(version)
            self._bm25[version] = BM25Okapi([tokenize(self.chunks[i].passage) for i in rows]), rows
        bm25, rows = self._bm25[version]
        scores = np.zeros(len(self.chunks))
        scores[rows] = bm25.get_scores(tokenize(query))
        order = allowed[np.argsort(-scores[allowed], kind="stable")][:FUSION_DEPTH]
        return [int(i) for i in order if scores[i] > 0]

    def dense_ranking(self, query: str, allowed: np.ndarray) -> list[int]:
        scores = self.vectors[allowed] @ self.embed_query(query)
        return [int(i) for i in allowed[np.argsort(-scores, kind="stable")][:FUSION_DEPTH]]

    def retrieve(self, query: str, version: str | None, k: int = config.CANDIDATES, mode: str = "hybrid",
                 pages: tuple[str, ...] | None = None) -> list[Chunk]:
        """First stage only: 'bm25', 'dense' or 'hybrid'."""
        allowed = self.positions(version, pages)
        if mode == "bm25":
            order = self.bm25_ranking(query, version, allowed)
        elif mode == "dense":
            order = self.dense_ranking(query, allowed)
        elif mode == "hybrid":
            order = rrf(self.bm25_ranking(query, version, allowed), self.dense_ranking(query, allowed))
        else:
            raise ValueError(f"Unknown mode {mode!r}")
        return [self.chunks[i] for i in order[:k]]

    def search(self, query: str, version: str, k: int = 5,
               pages: tuple[str, ...] | None = None) -> list[tuple[Chunk, float]]:
        """The full pipeline: filter by version, retrieve 20 candidates, rerank, keep k."""
        candidates = self.retrieve(query, version, max(k, config.CANDIDATES), pages=pages)
        return self.rerank(query, version, candidates)[:k]

    def rerank(self, query: str, version: str, candidates: list[Chunk]) -> list[tuple[Chunk, float]]:
        if not candidates:
            return []
        scores = self.reranker.scores(query, version, candidates)
        order = np.argsort(-scores, kind="stable")
        return [(candidates[i], float(scores[i])) for i in order]


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    sys.stdout.reconfigure(encoding="utf-8")
    for rank, (chunk, score) in enumerate(Searcher().search(" ".join(sys.argv[2:]), sys.argv[1]), 1):
        print(f"{rank}. [{score:.2f}] {chunk.section}\n   {chunk.url}\n   {chunk.text[:200]!r}\n")
