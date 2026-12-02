"""Search grid: question loading, scoring, retrieval-only metrics and an offline end-to-end run."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals.search_grid import (
    Span,
    load_questions,
    main,
    markdown_table,
    retrieval_eval,
    score_answer,
    summarize_cell,
)

ROOT = Path(__file__).resolve().parents[2]
NOTES = ROOT / "evals" / "fixtures" / "notes"
EXAMPLE = ROOT / "evals" / "golden" / "search-grid-example.yaml"


def test_example_questions_load_and_gold_quotes_exist():
    items = load_questions(EXAMPLE)
    assert {i["kind"] for i in items} == {"lookup", "paraphrase", "multi-hop", "compare", "absent"}
    for item in items:
        for g in item.get("gold", []):
            lines = (NOTES / g["path"]).read_text().splitlines()
            lo, hi = g["lines"]
            assert g["quote"].lower() in " ".join(lines[lo - 1 : hi]).lower(), item["id"]


def test_questions_need_gold(tmp_path: Path):
    bad = tmp_path / "q.yaml"
    bad.write_text("- {id: a, kind: lookup, question: q}\n")
    with pytest.raises(ValueError):
        load_questions(bad)


def test_span_overlap_has_slack():
    s = Span("a.md", 10, 12)
    assert s.overlaps("a.md", 14, 20)
    assert not s.overlaps("a.md", 16, 20)
    assert not s.overlaps("b.md", 10, 12)
    assert s.overlaps("/a.md", 1, 10, slack=0)


def _record(citations, answer="three retries", abstained=False, cost=0.01):
    return {
        "answer": {"answer": answer, "citations": citations, "abstained": abstained},
        "citation_validity": 1.0,
        "usage": {"cost_usd": cost},
        "tool_calls": {"grep": 2, "read": 1},
        "duration_s": 3.0,
    }


def test_score_answer_cases():
    items = {i["id"]: i for i in load_questions(EXAMPLE)}
    cite = {"path": "ingest-sync.md", "start_line": 7, "end_line": 7, "quote": "q", "claim": "c"}
    s = score_answer(items["ex-lookup-01"], _record([cite]))
    assert s.passed and s.found and s.grounded and s.tool_calls == 3
    wrong_file = score_answer(items["ex-lookup-01"], _record([{**cite, "path": "standup.md"}]))
    assert not wrong_file.passed and not wrong_file.found
    wrong_answer = score_answer(items["ex-lookup-01"], _record([cite], answer="nine"))
    assert wrong_answer.found and not wrong_answer.passed
    compare = score_answer(items["ex-compare-01"], _record([cite], answer="five now"))
    assert not compare.found  # only one of the two files cited
    absent = score_answer(items["ex-absent-01"], _record([], answer="", abstained=True))
    assert absent.passed
    errored = score_answer(items["ex-lookup-01"], {"error": "boom"})
    assert not errored.passed
    summary = summarize_cell([s, wrong_file, absent, errored])
    assert summary["questions"] == 4
    assert summary["abstain_accuracy"] == 1.0
    assert summary["errors"] == ["ex-lookup-01"]


def test_retrieval_eval_with_hashed_vectors(tmp_path: Path):
    from brain_harness.index.chunks import ChunkIndex, HashEmbedder

    idx = ChunkIndex(tmp_path / "i.sqlite", HashEmbedder(256))
    idx.build(NOTES, max_words=40, overlap_words=10)
    rows, summary = retrieval_eval(idx, load_questions(EXAMPLE))
    assert {r["mode"] for r in rows} == {"bm25", "vector", "hybrid"}
    assert len(rows) == 3 * 4  # absent item has no gold
    assert summary["bm25"]["hit@10"] > 0
    assert "| bm25 |" in markdown_table({"retrieval": summary})


def test_main_retrieval_only(tmp_path: Path, capsys):
    out = tmp_path / "out"
    args = ["--corpus", str(NOTES), "--questions", str(EXAMPLE), "--embedder", "hash:128"]
    args += ["--index", str(tmp_path / "i.sqlite"), "--out", str(out)]
    assert main(args) == 0
    summary = json.loads(next(out.glob("*/summary.json")).read_text())
    assert set(summary["retrieval"]) == {"bm25", "vector", "hybrid"}
    assert "Retrieval only" in capsys.readouterr().out


def test_main_agent_grid_offline(tmp_path: Path, monkeypatch):
    pytest.importorskip("pydantic_ai")
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "out"
    args = ["--corpus", str(NOTES), "--questions", str(EXAMPLE), "--embedder", "hash:128", "--model", "test"]
    args += ["--index", str(tmp_path / "i.sqlite"), "--out", str(out), "--limit", "2"]
    assert main(args) == 0
    run = next(out.glob("*"))
    summary = json.loads((run / "summary.json").read_text())
    cells = {(c["arm"], c["delivery"]) for c in summary["cells"]}
    assert cells == {(a, d) for a in ("grep", "vector", "hybrid") for d in ("inline", "file")}
    for cell in summary["cells"]:
        assert cell["summary"]["questions"] == 2
    lines = (run / "test__vector__inline.jsonl").read_text().splitlines()
    record = json.loads(lines[0])["record"]
    assert record.get("arm") == "vector", record
    assert "grep" not in (record.get("tool_calls") or {})
