"""Passage index: line-addressed chunks, BM25, hashed vectors, hybrid fusion."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import pytest
from brain_harness.index.chunks import ChunkIndex, HashEmbedder, chunk_lines, make_embedder

ROOT = Path(__file__).resolve().parents[3]
NOTES = ROOT / "evals" / "fixtures" / "notes"


def test_chunks_keep_file_line_ranges():
    text = "\n".join(f"line {i} " + "word " * 9 for i in range(1, 41))  # 40 lines x 11 words
    chunks = chunk_lines("a.md", text, max_words=100, overlap_words=22)
    assert chunks[0].start == 1
    assert chunks[0].end == 9  # 9 lines x 11 words = 99 <= 100
    assert chunks[-1].end == 40
    lines = text.splitlines()
    for c in chunks:
        assert c.text.splitlines()[0].strip() == lines[c.start - 1].strip()
        assert c.text.splitlines()[-1].strip() == lines[c.end - 1].strip()
    # windows overlap and always move forward
    for a, b in pairwise(chunks):
        assert a.start < b.start <= a.end + 1


def test_chunks_skip_blank_lines_and_split_long_lines():
    text = "\n\n" + "x " * 500 + "\n\nshort line\n\n"
    chunks = chunk_lines("b.md", text, max_words=100)
    assert chunks[0].start == 3 and chunks[0].end == 3
    assert chunks[-1].text == "short line"
    assert chunks[-1].start == 5


def test_hash_embedder_is_deterministic():
    e = HashEmbedder(64)
    assert e.embed(["retry policy"]) == e.embed(["retry policy"])
    assert e.embed_query("retry policy") == e.embed(["retry policy"])[0]


def test_make_embedder_rejects_unknown():
    with pytest.raises(ValueError):
        make_embedder("nope:x")
    assert make_embedder("hash:32").name == "hash:32"


@pytest.fixture
def index(tmp_path: Path) -> ChunkIndex:
    idx = ChunkIndex(tmp_path / "idx.sqlite", HashEmbedder(256))
    assert idx.build(NOTES, max_words=40, overlap_words=10)
    return idx


def test_index_rebuilds_only_on_change(index: ChunkIndex, tmp_path: Path):
    assert index.size > 4
    assert not index.build(NOTES, max_words=40, overlap_words=10)
    assert index.build(NOTES, max_words=60, overlap_words=10)


@pytest.mark.parametrize("mode", ["bm25", "vector", "hybrid"])
def test_modes_return_line_addressed_hits(index: ChunkIndex, mode: str):
    hits = index.search("fifteen minute backoff retries", 5, mode)
    assert hits
    top = hits[0]
    assert top.path == "ingest-sync.md"
    lines = (NOTES / top.path).read_text().splitlines()
    assert "backoff" in "\n".join(lines[top.start - 1 : top.end])


def test_bm25_has_no_hits_for_unknown_words(index: ChunkIndex):
    assert index.bm25("zzzqqq") == []
    with pytest.raises(ValueError):
        index.search("x", 3, "nope")


def test_vector_needs_embedder(tmp_path: Path):
    idx = ChunkIndex(tmp_path / "bm25.sqlite")
    idx.build(NOTES)
    assert idx.bm25("Priya")
    with pytest.raises(RuntimeError):
        idx.vector("Priya")
