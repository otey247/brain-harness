"""Passage index for retrieval experiments: line-addressed chunks, BM25, vectors, hybrid.

Pages are the unit of :class:`~brain_harness.index.sqlite_index.SqliteIndex`.
Long files (meeting transcripts, logs) need a smaller unit, so this index
splits every Markdown file into word-bounded windows that keep their file line
range. Each hit names ``path`` and ``start``-``end`` lines, so the agent can
``read`` exactly those lines and cite them.

Three rankings over the same chunks:

- ``bm25``: SQLite FTS5 keyword ranking;
- ``vector``: cosine similarity of embeddings (brute force; numpy when present);
- ``hybrid``: reciprocal rank fusion of the two.

Embeddings come from an :class:`Embedder`. Specs:

- ``fastembed:<model>`` runs locally on CPU (``uv sync --all-packages --group embeddings``),
  e.g. ``fastembed:BAAI/bge-small-en-v1.5``;
- ``openai:<model>`` uses the OpenAI embeddings API (``OPENAI_API_KEY``);
- ``ollama:<model>`` uses a local Ollama server's OpenAI-compatible endpoint
  (``OLLAMA_BASE_URL``, default ``http://localhost:11434/v1``);
- ``hash:<dim>`` hashes tokens into a vector. It is not semantic: it exists so
  tests and smoke runs work offline.

The index is a cache. It is rebuilt when the corpus fingerprint or the
embedder changes.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import sqlite3
from array import array
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from brain_harness.index.sqlite_index import rrf, to_fts_query

_WORD = re.compile(r"[\w][\w'-]*", re.UNICODE)

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY, path TEXT, start INTEGER, end INTEGER, text TEXT, vec BLOB
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text, content='chunks', content_rowid='id',
    tokenize = "unicode61 remove_diacritics 2"
);
"""

MODES = ("bm25", "vector", "hybrid")


@dataclass(frozen=True)
class Chunk:
    path: str
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class ChunkHit:
    path: str
    start: int
    end: int
    score: float
    text: str

    @property
    def key(self) -> str:
        return f"{self.path}#L{self.start}-L{self.end}"


def chunk_lines(path: str, text: str, max_words: int = 250, overlap_words: int = 50) -> list[Chunk]:
    """Split ``text`` into windows of whole lines, about ``max_words`` each.

    Windows overlap by roughly ``overlap_words`` so a fact on a boundary lands
    whole in at least one chunk. Blank lines are kept in the range but add no
    words. A single line longer than ``max_words`` becomes its own chunk.
    """
    lines = text.splitlines()
    counts = [len(line.split()) for line in lines]
    chunks: list[Chunk] = []
    i = 0
    n = len(lines)
    while i < n:
        while i < n and counts[i] == 0:
            i += 1
        if i >= n:
            break
        j, words = i, 0
        while j < n and (words == 0 or words + counts[j] <= max_words):
            words += counts[j]
            j += 1
        end = j  # exclusive
        while end - 1 > i and counts[end - 1] == 0:
            end -= 1
        body = "\n".join(lines[i:end]).strip()
        chunks.append(Chunk(path=path, start=i + 1, end=end, text=body))
        if j >= n:
            break
        # step back over trailing lines worth ~overlap_words, but always move forward
        back, k = 0, j
        while k - 1 > i and back + counts[k - 1] <= overlap_words:
            k -= 1
            back += counts[k]
        i = max(k, i + 1)
    return chunks


# ---- embedders --------------------------------------------------------------------


class Embedder(Protocol):
    name: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class HashEmbedder:
    """Signed feature hashing of lowercase tokens. Deterministic and offline, not semantic."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.name = f"hash:{dim}"

    def _one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in _WORD.findall(text.lower()):
            h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=8).digest(), "little")
            vec[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return vec

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._one(text)


class FastEmbedEmbedder:
    """Local ONNX embeddings via fastembed (downloads the model once)."""

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5") -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:  # pragma: no cover - depends on the optional extra
            raise ImportError("fastembed is not installed: uv sync --all-packages --group embeddings") from exc
        self.name = f"fastembed:{model}"
        self._model = TextEmbedding(model_name=model)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [list(map(float, v)) for v in self._model.embed(list(texts), batch_size=64)]

    def embed_query(self, text: str) -> list[float]:
        query_embed = getattr(self._model, "query_embed", None)
        vecs = query_embed([text]) if query_embed else self._model.embed([text])
        return list(map(float, next(iter(vecs))))


class OpenAIEmbedder:
    """OpenAI-compatible embeddings endpoint (OpenAI itself, or Ollama's /v1)."""

    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None, label: str = "openai"):
        from openai import OpenAI

        self.name = f"{label}:{model}"
        self.model = model
        self._client = OpenAI(base_url=base_url, api_key=api_key) if (base_url or api_key) else OpenAI()

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        batch = list(texts)
        for i in range(0, len(batch), 128):
            resp = self._client.embeddings.create(model=self.model, input=[t[:8000] for t in batch[i : i + 128]])
            out += [list(d.embedding) for d in resp.data]
        return out

    def embed_query(self, text: str) -> list[float]:
        return self.embed([text])[0]


def make_embedder(spec: str) -> Embedder:
    """``fastembed:<model>``, ``openai:<model>``, ``ollama:<model>`` or ``hash:<dim>``."""
    provider, _, rest = spec.partition(":")
    if provider == "hash":
        return HashEmbedder(int(rest or 256))
    if provider == "fastembed":
        return FastEmbedEmbedder(rest or "BAAI/bge-small-en-v1.5")
    if provider == "openai":
        return OpenAIEmbedder(rest or "text-embedding-3-small")
    if provider == "ollama":
        base = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        return OpenAIEmbedder(rest or "nomic-embed-text", base_url=base, api_key="ollama", label="ollama")
    raise ValueError(f"unknown embedder {spec!r}; use fastembed:, openai:, ollama: or hash:")


# ---- vector math --------------------------------------------------------------------


def _unit(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def _pack(vec: Sequence[float]) -> bytes:
    return array("f", _unit(vec)).tobytes()


def _unpack(blob: bytes) -> array[float]:
    out = array("f")
    out.frombytes(blob)
    return out


class _Matrix:
    """Row-normalized vectors with a top-k cosine search; numpy when importable."""

    def __init__(self, ids: list[int], rows: list[array[float]]) -> None:
        self.ids = ids
        self._np: Any = None
        try:
            import numpy as np

            self._np = np
            self._m = np.array(rows, dtype="float32") if rows else np.zeros((0, 0), dtype="float32")
        except ImportError:
            self._rows = rows

    def top(self, query: Sequence[float], k: int) -> list[tuple[int, float]]:
        q = _unit(query)
        if not self.ids:
            return []
        if self._np is not None:
            np = self._np
            scores = self._m @ np.asarray(q, dtype="float32")
            k = min(k, len(self.ids))
            idx = np.argpartition(-scores, k - 1)[:k]
            idx = idx[np.argsort(-scores[idx])]
            return [(self.ids[i], float(scores[i])) for i in idx]
        scored = [(self.ids[i], sum(a * b for a, b in zip(row, q, strict=False))) for i, row in enumerate(self._rows)]
        scored.sort(key=lambda t: t[1], reverse=True)
        return scored[:k]


# ---- index ----------------------------------------------------------------------------


def corpus_files(root: Path, glob: str = "*.md") -> list[str]:
    """Root-relative POSIX paths of matching files, skipping dot-paths."""
    out = []
    for p in sorted(root.rglob(glob)):
        rel = p.relative_to(root)
        if p.is_file() and not any(part.startswith(".") for part in rel.parts):
            out.append(rel.as_posix())
    return out


def fingerprint(root: Path, files: Iterable[str]) -> str:
    h = hashlib.sha256()
    for rel in files:
        h.update(rel.encode())
        h.update(hashlib.sha256((root / rel).read_bytes()).digest())
    return h.hexdigest()


class ChunkIndex:
    def __init__(self, db_path: str | Path, embedder: Embedder | None = None) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.executescript(SCHEMA)
        self.embedder = embedder
        self._matrix: _Matrix | None = None

    def close(self) -> None:
        self.conn.close()

    def _meta(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    @property
    def size(self) -> int:
        return int(self.conn.execute("SELECT count(*) FROM chunks").fetchone()[0])

    def build(
        self,
        root: str | Path,
        glob: str = "*.md",
        max_words: int = 250,
        overlap_words: int = 50,
        progress: Callable[[int, int], None] | None = None,
        force: bool = False,
    ) -> bool:
        """(Re)build when the corpus or embedder changed. Returns True when it rebuilt."""
        root = Path(root).resolve()
        files = corpus_files(root, glob)
        fp = fingerprint(root, files)
        emb_name = self.embedder.name if self.embedder else ""
        settings = f"{max_words}/{overlap_words}"
        if (
            not force
            and self._meta("fingerprint") == fp
            and self._meta("embedder") == emb_name
            and self._meta("chunking") == settings
        ):
            return False
        chunks: list[Chunk] = []
        for rel in files:
            text = (root / rel).read_text(encoding="utf-8", errors="replace")
            chunks += chunk_lines(rel, text, max_words, overlap_words)
        with self.conn:
            self.conn.execute("DELETE FROM chunks")
            self.conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('delete-all')")
            self.conn.executemany(
                "INSERT INTO chunks (id, path, start, end, text) VALUES (?,?,?,?,?)",
                [(i, c.path, c.start, c.end, c.text) for i, c in enumerate(chunks, 1)],
            )
            self.conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('rebuild')")
        if self.embedder is not None:
            step = 256
            for i in range(0, len(chunks), step):
                part = chunks[i : i + step]
                vecs = self.embedder.embed([f"{c.path}\n{c.text}" for c in part])
                with self.conn:
                    self.conn.executemany(
                        "UPDATE chunks SET vec=? WHERE id=?",
                        [(_pack(v), i + n) for n, v in enumerate(vecs, 1)],
                    )
                done = min(i + step, len(chunks))
                if progress and (done == len(chunks) or (i // step) % 10 == 0):
                    progress(done, len(chunks))
        with self.conn:
            for key, value in (("fingerprint", fp), ("embedder", emb_name), ("chunking", settings)):
                self.conn.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, value))
        self._matrix = None
        return True

    # ---- rankings ----------------------------------------------------------------------
    def _hits(self, ranked: Sequence[tuple[int, float]]) -> list[ChunkHit]:
        if not ranked:
            return []
        ids = [i for i, _ in ranked]
        rows = {
            r[0]: r[1:]
            for r in self.conn.execute(
                f"SELECT id, path, start, end, text FROM chunks WHERE id IN ({','.join('?' * len(ids))})", ids
            )
        }
        return [ChunkHit(rows[i][0], rows[i][1], rows[i][2], s, rows[i][3]) for i, s in ranked if i in rows]

    def bm25(self, query: str, k: int = 20) -> list[ChunkHit]:
        fts = to_fts_query(query)
        if not fts:
            return []
        sql = "SELECT rowid, bm25(chunks_fts) AS s FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY s LIMIT ?"
        return self._hits([(i, -s) for i, s in self.conn.execute(sql, (fts, k))])

    def vector(self, query: str, k: int = 20) -> list[ChunkHit]:
        if self.embedder is None:
            raise RuntimeError("this index has no embedder; vector search is off")
        if self._matrix is None:
            ids, rows = [], []
            for cid, blob in self.conn.execute("SELECT id, vec FROM chunks WHERE vec IS NOT NULL ORDER BY id"):
                ids.append(cid)
                rows.append(_unpack(blob))
            self._matrix = _Matrix(ids, rows)
        return self._hits(self._matrix.top(self.embedder.embed_query(query), k))

    def hybrid(self, query: str, k: int = 20) -> list[ChunkHit]:
        keyword = self.bm25(query, k * 3)
        semantic = self.vector(query, k * 3)
        by_key = {h.key: h for h in [*semantic, *keyword]}
        fused = rrf([[h.key for h in keyword], [h.key for h in semantic]])
        return [
            ChunkHit(by_key[key].path, by_key[key].start, by_key[key].end, score, by_key[key].text)
            for key, score in fused[:k]
        ]

    def search(self, query: str, k: int = 20, mode: str = "hybrid") -> list[ChunkHit]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        method: Callable[[str, int], list[ChunkHit]] = getattr(self, mode)
        return method(query, k)
