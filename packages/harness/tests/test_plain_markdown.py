"""Plain Markdown corpora (no frontmatter): list, glob, citations, search and file delivery."""

from __future__ import annotations

from pathlib import Path

import pytest
from brain_harness.agent.citations import check_citation
from brain_harness.agent.output import Citation
from brain_harness.index.chunks import ChunkIndex, HashEmbedder
from brain_harness.tools.knowledge import KnowledgeTools
from okf import Bundle

ROOT = Path(__file__).resolve().parents[3]
NOTES = ROOT / "evals" / "fixtures" / "notes"


@pytest.fixture
def notes() -> Bundle:
    return Bundle.load(NOTES)


def test_list_and_glob_show_plain_markdown(notes: Bundle):
    tools = KnowledgeTools(notes)
    listing = tools.list()
    assert "ingest-sync.md  [markdown]" in listing
    assert "vendor-review.md" in tools.glob("vendor-*.md")


def test_grep_records_plain_files(notes: Bundle):
    tools = KnowledgeTools(notes)
    out = tools.grep("three retries")
    assert "== ingest-sync.md  [markdown]" in out
    assert "ingest-sync.md" in tools.ledger.grep_hits


def test_citations_check_plain_files(notes: Bundle):
    good = Citation(path="ingest-sync.md", start_line=7, end_line=7, quote="cap it at three retries", claim="x")
    assert check_citation(notes, good) is None
    bad = good.model_copy(update={"quote": "cap it at nine retries"})
    assert check_citation(notes, bad) == "quote not found at those lines"
    assert check_citation(notes, good.model_copy(update={"path": "nope.md"})) == "not a file in this bundle"


def test_search_returns_passages_with_lines(notes: Bundle, tmp_path: Path):
    idx = ChunkIndex(tmp_path / "i.sqlite", HashEmbedder(128))
    idx.build(NOTES, max_words=40, overlap_words=10)
    tools = KnowledgeTools(notes, chunk_index=idx, search_mode="bm25")
    out = tools.search("annotate shelf photo")
    first = out.splitlines()[0]
    assert first.startswith("vendor-review.md:L")
    assert "[markdown]" in first


def test_file_delivery_returns_a_pointer(notes: Bundle, tmp_path: Path):
    tools = KnowledgeTools(notes, scratch_dir=tmp_path / "scratch", delivery="file")
    pointer = tools.grep("retr")
    assert pointer.startswith("grep results saved to scratch:grep-")
    name = pointer.split("path='")[1].rstrip("'.")
    saved = tools.read(name)
    assert "three retries" in saved
    # reads stay inline
    assert "fifteen minute backoff" in tools.read("ingest-sync.md")


def test_file_delivery_needs_scratch(notes: Bundle):
    with pytest.raises(ValueError):
        KnowledgeTools(notes, delivery="file")
    with pytest.raises(ValueError):
        KnowledgeTools(notes, delivery="nope")
