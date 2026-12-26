"""Turn the official HTML docs into searchable chunks, and keep them up to date.

    python src/ingest.py            build the index, or update it after pages change
    python src/ingest.py --stats    show what is in the index

Updates are incremental at two levels:
  1. a page whose HTML has not changed is not parsed again;
  2. a chunk whose text has not changed is not embedded again (even if it moved, or if
     the same text appears in both versions).
Chunks that disappeared from a page are deleted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from bs4 import BeautifulSoup, NavigableString, Tag

import config

# Change this when the parsing rules change: it makes every page count as modified.
PARSER_VERSION = "1"

HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
BLOCKS = {"p", "pre", "ul", "ol", "li", "dl", "dt", "dd", "div", "table", "thead", "tbody",
          "tr", "blockquote", "figure", "section"} | HEADINGS

SCHEMA = """
CREATE TABLE IF NOT EXISTS pages (
    version TEXT, page TEXT, title TEXT, source_hash TEXT, ingested_at TEXT,
    PRIMARY KEY (version, page)
);
CREATE TABLE IF NOT EXISTS chunks (
    uid TEXT PRIMARY KEY,      -- version|page|anchor|part
    version TEXT, page TEXT, title TEXT,
    section TEXT,              -- readable path: page title > section > API entry
    anchor TEXT,               -- where the citation link points
    anchors TEXT,              -- JSON list: every anchor whose text is in this chunk
    part INTEGER, position INTEGER,
    url TEXT, text TEXT, hash TEXT
);
CREATE INDEX IF NOT EXISTS chunk_version ON chunks (version, page);
"""


# ---------------------------------------------------------------- HTML -> text

def rough_tokens(text: str) -> int:
    """Cheap stand-in for a tokenizer: words and punctuation marks."""
    return len(re.findall(r"\w+|[^\w\s]", text))


def squeeze(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def to_blocks(el: Tag) -> list[str]:
    """Readable text of an element, one string per paragraph, list item, row or code block."""
    if el.name == "pre":
        code = el.get_text().strip("\n")
        return [code] if code.strip() else []
    if el.name == "tr":
        cells = [squeeze(c.get_text(" ")) for c in el.find_all(["td", "th"], recursive=False)]
        return [" | ".join(cells)] if any(cells) else []
    out: list[str] = []
    inline: list[str] = []

    def flush() -> None:
        text = squeeze("".join(inline))
        inline.clear()
        if text:
            out.append(text)

    for child in el.children:
        if isinstance(child, Tag) and (child.name in BLOCKS or child.find("pre")):
            flush()
            out.extend(to_blocks(child))
        elif isinstance(child, Tag):
            inline.append(child.get_text())
        elif type(child) is NavigableString:        # skips comments
            inline.append(str(child))
    flush()
    if el.name == "li" and out:
        out[0] = "- " + out[0]
    return out


# ---------------------------------------------------------------- text -> chunks

class Unit:
    """Text that belongs to one anchor: a section's own prose, or one API entry."""

    def __init__(self, anchor: str, path: list[str], blocks: list[str], is_entry: bool):
        self.anchor, self.path, self.blocks, self.is_entry = anchor, path, blocks, is_entry

    @property
    def size(self) -> int:
        return sum(rough_tokens(b) for b in self.blocks)


def entry_units(dl: Tag, path: list[str]) -> list[Unit]:
    """A <dl> of functions, classes or methods -> one unit per entry, methods separately."""
    units: list[Unit] = []
    signatures: list[Tag] = []
    for child in dl.find_all(["dt", "dd"], recursive=False):
        if child.name == "dt":
            signatures.append(child)
            continue
        ids = [dt["id"] for dt in signatures if dt.get("id")]
        blocks = [squeeze(dt.get_text()) for dt in signatures]
        signatures = []
        nested: list[Unit] = []
        name = ids[0] if ids else None
        for part in child.children:
            if name and isinstance(part, Tag) and part.name == "dl" and part.select_one(":scope > dt[id]"):
                nested += entry_units(part, path + [name])
            elif isinstance(part, Tag):
                blocks += to_blocks(part) if part.name in BLOCKS else [squeeze(part.get_text())]
            elif type(part) is NavigableString and part.strip():
                blocks.append(squeeze(part))
        blocks = [b for b in blocks if b]
        if name:
            units.append(Unit(name, path + [name], blocks, True))
        units += nested
    if signatures:                                  # entries documented without a body
        ids = [dt["id"] for dt in signatures if dt.get("id")]
        if ids:
            units.append(Unit(ids[0], path + [ids[0]],
                              [squeeze(dt.get_text()) for dt in signatures], True))
    return units


def section_units(section: Tag, parents: list[str]) -> Iterable[list[Unit]]:
    """Yield the units of a section, then those of each nested section."""
    heading = section.find(HEADINGS, recursive=False)
    path = parents + ([squeeze(heading.get_text())] if heading else [])
    anchor = section.get("id", "")
    own: list[Unit] = []
    nested: list[Tag] = []
    for child in section.children:
        if not isinstance(child, Tag) or child is heading:
            continue
        if child.name == "section":
            nested.append(child)
        elif child.name == "dl" and child.select_one(":scope > dt[id]"):
            own += entry_units(child, path)
        else:
            blocks = to_blocks(child)
            if not blocks:
                continue
            if own and not own[-1].is_entry:
                own[-1].blocks += blocks
            else:
                own.append(Unit(anchor, path, blocks, False))
    if own:
        yield own
    for sub in nested:
        yield from section_units(sub, path)


def split_blocks(blocks: list[str], limit: int) -> list[list[str]]:
    """Group paragraphs into parts under the limit; oversized blocks are cut at line or sentence ends."""
    pieces: list[str] = []
    for block in blocks:
        if rough_tokens(block) <= limit:
            pieces.append(block)
            continue
        lines = block.split("\n") if "\n" in block else re.split(r"(?<=[.;:])\s+", block)
        joiner = "\n" if "\n" in block else " "
        current: list[str] = []
        size = 0
        for line in lines:
            n = rough_tokens(line)
            if current and size + n > limit:
                pieces.append(joiner.join(current))
                current, size = [], 0
            current.append(line)
            size += n
        if current:
            pieces.append(joiner.join(current))
    parts: list[list[str]] = []
    size = limit + 1
    for piece in pieces:
        n = rough_tokens(piece)
        if size + n > limit:
            parts.append([])
            size = 0
        parts[-1].append(piece)
        size += n
    # Do not leave a tiny tail on its own.
    if len(parts) > 1 and sum(map(rough_tokens, parts[-1])) < 30:
        tail = parts.pop()
        parts[-1] += tail
    return parts


def pack(units: list[Unit]) -> list[dict]:
    """Units of one section -> chunks. Short API entries share a chunk, long ones are split."""
    chunks: list[dict] = []
    group: list[Unit] = []

    def flush() -> None:
        if not group:
            return
        first = group[0]
        # Several short entries together are cited by the first; the path stops at their parent.
        path = first.path if len(group) == 1 else first.path[:-1] or first.path
        chunks.append({"anchor": first.anchor, "anchors": [u.anchor for u in group], "path": path,
                       "part": 0, "text": "\n".join(b for u in group for b in u.blocks)})
        group.clear()

    for unit in units:
        if unit.is_entry and unit.size < config.MIN_ENTRY_TOKENS:
            same_parent = not group or group[0].path[:-1] == unit.path[:-1]
            if not same_parent or sum(u.size for u in group) + unit.size > config.CHUNK_TOKENS:
                flush()
            group.append(unit)
            continue
        flush()
        for i, part in enumerate(split_blocks(unit.blocks, config.CHUNK_TOKENS)):
            chunks.append({"anchor": unit.anchor, "anchors": [unit.anchor], "path": unit.path,
                           "part": i, "text": "\n".join(part)})
    flush()
    return chunks


def parse_page(html: str, version: str, page: str) -> tuple[str, list[dict]]:
    """One HTML page -> (title, chunks with all their metadata)."""
    soup = BeautifulSoup(html, "lxml")
    body = soup.find("div", class_="body") or soup
    for junk in body.select("a.headerlink, a.viewcode-link, script, style, nav.contents, div.contents"):
        junk.decompose()
    top = body.find("section") or body
    heading = top.find("h1")
    title = squeeze(heading.get_text()) if heading else page
    base_url = config.DOC_URL.format(version=version, page=page)

    chunks: list[dict] = []
    seen: dict[str, int] = {}
    for units in section_units(top, []):
        for c in pack(units):
            text = c["text"].strip()
            if not text:
                continue
            section = " > ".join(c["path"])
            # The same anchor can produce several chunks; number them across the whole page.
            part = seen.get(c["anchor"], 0)
            seen[c["anchor"]] = part + 1
            chunks.append({
                "uid": f"{version}|{page}|{c['anchor']}|{part}",
                "version": version, "page": page, "title": title, "section": section,
                "anchor": c["anchor"], "anchors": json.dumps(c["anchors"]),
                "part": part, "position": len(chunks),
                "url": f"{base_url}#{c['anchor']}" if c["anchor"] else base_url,
                "text": text,
                "hash": hashlib.sha256(f"{section}\n{text}".encode()).hexdigest()[:20],
            })
    return title, chunks


# ---------------------------------------------------------------- download

def fetch_pages(version: str, pages_dir: Path = config.PAGES_DIR) -> None:
    """Download the release zip once and extract only the configured pages."""
    full = config.VERSIONS[version]
    missing = [p for p in config.PAGES[version] if not (pages_dir / version / f"{p}.html").exists()]
    if not missing:
        return
    archive = config.RAW / f"python-{full}-docs-html.zip"
    if not archive.exists():
        config.RAW.mkdir(parents=True, exist_ok=True)
        url = config.ZIP_URL.format(full=full)
        print(f"downloading {url}")
        partial = archive.with_suffix(".part")
        urllib.request.urlretrieve(url, partial)
        os.replace(partial, archive)
    with zipfile.ZipFile(archive) as z:
        by_page = {n.split("/", 1)[1]: n for n in z.namelist() if n.endswith(".html") and "/" in n}
        for page in missing:
            target = pages_dir / version / f"{page}.html"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(by_page[f"{page}.html"]))


# ---------------------------------------------------------------- index update

def load_vectors(vec_path: Path) -> dict[str, np.ndarray]:
    if not vec_path.exists():
        return {}
    with np.load(vec_path) as f:
        return dict(zip(f["hashes"].tolist(), f["vectors"]))


def save_vectors(vec_path: Path, vectors: dict[str, np.ndarray]) -> None:
    partial = vec_path.with_name(vec_path.stem + ".partial.npz")
    np.savez(partial, hashes=np.array(list(vectors)), vectors=np.stack(list(vectors.values())))
    os.replace(partial, vec_path)


def update_index(pages: dict[str, list[str]], pages_dir: Path, db_path: Path, vec_path: Path,
                 embed: Callable[[list[str]], np.ndarray]) -> dict[str, int]:
    """Bring the index in line with the HTML files and report what changed."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(db_path)
    db.executescript(SCHEMA)
    stats = dict(pages_parsed=0, pages_unchanged=0, pages_removed=0,
                 chunks_added=0, chunks_changed=0, chunks_removed=0, chunks_embedded=0)
    known = {(v, p): h for v, p, h in db.execute("SELECT version, page, source_hash FROM pages")}
    wanted = {(v, p) for v, ps in pages.items() for p in ps}

    for version, page in sorted(known.keys() - wanted):
        n = db.execute("DELETE FROM chunks WHERE version=? AND page=?", (version, page)).rowcount
        db.execute("DELETE FROM pages WHERE version=? AND page=?", (version, page))
        stats["pages_removed"] += 1
        stats["chunks_removed"] += n

    for version, page in sorted(wanted):
        html = (pages_dir / version / f"{page}.html").read_bytes()
        source_hash = hashlib.sha256(PARSER_VERSION.encode() + html).hexdigest()
        if known.get((version, page)) == source_hash:
            stats["pages_unchanged"] += 1
            continue
        title, chunks = parse_page(html.decode("utf-8"), version, page)
        old = dict(db.execute("SELECT uid, hash FROM chunks WHERE version=? AND page=?", (version, page)))
        new = {c["uid"]: c for c in chunks}
        stats["pages_parsed"] += 1
        stats["chunks_added"] += len(new.keys() - old.keys())
        stats["chunks_removed"] += len(old.keys() - new.keys())
        stats["chunks_changed"] += sum(old[u] != new[u]["hash"] for u in old.keys() & new.keys())
        db.executemany("DELETE FROM chunks WHERE uid=?", [(u,) for u in old.keys() - new.keys()])
        db.executemany(
            "INSERT OR REPLACE INTO chunks VALUES (:uid, :version, :page, :title, :section, :anchor,"
            " :anchors, :part, :position, :url, :text, :hash)", chunks)
        db.execute("INSERT OR REPLACE INTO pages VALUES (?, ?, ?, ?, datetime('now'))",
                   (version, page, title, source_hash))

    # Compare against everything in the table, so an interrupted run repairs itself.
    texts = {h: f"{s}\n{t}" for h, s, t in db.execute("SELECT hash, section, text FROM chunks")}
    vectors = load_vectors(vec_path)
    todo = [h for h in texts if h not in vectors]
    if todo:
        vectors.update(zip(todo, np.asarray(embed([texts[h] for h in todo]), dtype=np.float32)))
    if todo or vectors.keys() - texts.keys():
        save_vectors(vec_path, {h: vectors[h] for h in texts})
    stats["chunks_embedded"] = len(todo)
    db.commit()
    db.close()
    return stats


def embed_passages(texts: list[str]) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(config.model_path(config.EMBED_MODEL))
    return model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=len(texts) > 200)


def print_stats() -> None:
    db = sqlite3.connect(config.DB_PATH)
    for version, pages, chunks in db.execute(
            "SELECT version, COUNT(DISTINCT page), COUNT(*) FROM chunks GROUP BY version"):
        print(f"Python {version}: {pages} pages, {chunks} chunks")
    shared = db.execute("SELECT COUNT(*) FROM (SELECT hash FROM chunks GROUP BY hash"
                        " HAVING COUNT(DISTINCT version) > 1)").fetchone()[0]
    print(f"{shared} chunks have identical text in both versions (embedded once)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stats", action="store_true", help="only show what is in the index")
    if not parser.parse_args().stats:
        start = time.time()
        for v in config.VERSIONS:
            fetch_pages(v)
        result = update_index(config.PAGES, config.PAGES_DIR, config.DB_PATH, config.VEC_PATH, embed_passages)
        print(", ".join(f"{k.replace('_', ' ')}: {n}" for k, n in result.items()))
        print(f"done in {time.time() - start:.1f}s")
    print_stats()
