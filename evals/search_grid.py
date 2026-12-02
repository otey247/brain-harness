"""Grep vs vector vs hybrid search over a Markdown corpus: the search grid.

Two measurements over one golden question set (see evals/SEARCH-GRID.md):

1. Retrieval only (free, no model calls): rank passages with BM25, vectors and
   hybrid fusion and check where the gold lines land (hit@k, MRR).
2. Agent grid: the harness answers every question once per
   model x arm (grep | vector | hybrid) x delivery (inline | file),
   and each answer is scored on whether it cited the gold file and lines and
   contains the expected answer phrase.

Questions, answers and run logs can hold private corpus text. Write results to
a git-ignored folder (the default is ``private/search-grid``).

Usage:
    uv run python -m evals.search_grid --corpus PATH --questions FILE [--model claude:<id> ...]
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

ARMS = ("grep", "vector", "hybrid")
DELIVERIES = ("inline", "file")
RETRIEVERS = ("bm25", "vector", "hybrid")
DEFAULT_EMBEDDER = "fastembed:BAAI/bge-small-en-v1.5"
LOCAL_PROVIDERS = {"ollama", "test"}  # no spend to count
SLACK = 3  # lines of tolerance either side of a gold span
_WS = re.compile(r"\s+")


# ---- questions ----------------------------------------------------------------------


@dataclass(frozen=True)
class Span:
    path: str
    start: int
    end: int

    def overlaps(self, path: str, start: int, end: int, slack: int = SLACK) -> bool:
        return path.lstrip("/") == self.path and start <= self.end + slack and end >= self.start - slack


def load_questions(path: Path) -> list[dict[str, Any]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    items = data.get("items", []) if isinstance(data, dict) else (data or [])
    ids = [i["id"] for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate ids in {path}")
    for item in items:
        if item.get("kind") != "absent" and not item.get("gold"):
            raise ValueError(f"{item['id']}: every non-absent item needs gold spans")
    return items


def gold_spans(item: dict[str, Any]) -> list[Span]:
    return [Span(g["path"].lstrip("/"), int(g["lines"][0]), int(g["lines"][1])) for g in item.get("gold", [])]


# ---- retrieval only ----------------------------------------------------------------------


def retrieval_eval(index: Any, items: list[dict[str, Any]], modes: tuple[str, ...] = RETRIEVERS, k: int = 20):  # type: ignore[no-untyped-def]
    """Rank passages per question; report hit@1/5/10, all-gold@10 and MRR per retriever."""
    rows: list[dict[str, Any]] = []
    for item in items:
        spans = gold_spans(item)
        if not spans:
            continue
        for mode in modes:
            hits = index.search(item["question"], k, mode)
            first = next(
                (r for r, h in enumerate(hits, 1) if any(s.overlaps(h.path, h.start, h.end, 0) for s in spans)), None
            )
            top10 = hits[:10]
            all10 = all(any(s.overlaps(h.path, h.start, h.end, 0) for h in top10) for s in spans)
            kind = item.get("kind", "lookup")
            rows.append({"id": item["id"], "kind": kind, "mode": mode, "rank": first, "all10": all10})
    return rows, summarize_retrieval(rows, modes)


def summarize_retrieval(rows: list[dict[str, Any]], modes: tuple[str, ...]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for mode in modes:
        mine = [r for r in rows if r["mode"] == mode]
        n = len(mine) or 1

        def at(k: int, rs: list[dict[str, Any]] = mine) -> float:
            return round(sum(1 for r in rs if r["rank"] and r["rank"] <= k) / (len(rs) or 1), 3)

        kinds: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in mine:
            kinds[r["kind"]].append(r)
        out[mode] = {
            "questions": len(mine),
            "hit@1": at(1),
            "hit@5": at(5),
            "hit@10": at(10),
            "all_gold@10": round(sum(r["all10"] for r in mine) / n, 3),
            "mrr": round(sum(1 / r["rank"] for r in mine if r["rank"]) / n, 3),
            "hit@10_by_kind": {k: at(10, v) for k, v in sorted(kinds.items())},
        }
    return out


# ---- agent scoring ----------------------------------------------------------------------


def _norm(text: str) -> str:
    return _WS.sub(" ", text).strip().lower()


@dataclass
class GridScore:
    id: str
    kind: str
    passed: bool
    found: bool  # cited every gold file
    grounded: bool  # a valid citation overlaps every gold span
    phrase_hit: bool
    abstained: bool
    citation_validity: float
    cost_usd: float
    tool_calls: int
    duration_s: float
    error: str | None = None
    calls_by_tool: dict[str, int] = field(default_factory=dict)


def score_answer(item: dict[str, Any], record: dict[str, Any]) -> GridScore:
    answer = record.get("answer") or {}
    citations = answer.get("citations") or []
    spans = gold_spans(item)
    cited_paths = {c["path"].lstrip("/") for c in citations}
    found = all(s.path in cited_paths for s in spans)
    grounded = all(any(s.overlaps(c["path"], c["start_line"], c["end_line"]) for c in citations) for s in spans)
    text = _norm(answer.get("answer") or "")
    phrases = item.get("expect_any") or []
    phrase_hit = not phrases or any(_norm(str(p)) in text for p in phrases)
    abstained = bool(answer.get("abstained"))
    error = record.get("error")
    # an absent item passes on abstaining; the rest need the gold file cited and the answer phrase
    passed = bool(abstained if item.get("kind") == "absent" else found and phrase_hit) and not error
    usage = record.get("usage") or {}
    return GridScore(
        id=item["id"],
        kind=item.get("kind", "lookup"),
        passed=passed,
        found=found if spans else False,
        grounded=grounded if spans else False,
        phrase_hit=phrase_hit,
        abstained=abstained,
        citation_validity=record.get("citation_validity") or 0.0,
        cost_usd=float(usage.get("cost_usd") or 0.0),
        tool_calls=sum((record.get("tool_calls") or {}).values()),
        duration_s=float(record.get("duration_s") or 0.0),
        error=error,
        calls_by_tool=dict(record.get("tool_calls") or {}),
    )


def summarize_cell(scores: list[GridScore], unpriced: int = 0) -> dict[str, Any]:
    n = len(scores) or 1
    answerable = [s for s in scores if s.kind != "absent"] or []
    absent = [s for s in scores if s.kind == "absent"]
    kinds: dict[str, list[GridScore]] = defaultdict(list)
    for s in scores:
        kinds[s.kind].append(s)
    m = len(answerable) or 1
    return {
        "questions": len(scores),
        "pass_rate": round(sum(s.passed for s in scores) / n, 3),
        "found_rate": round(sum(s.found for s in answerable) / m, 3),
        "grounded_rate": round(sum(s.grounded for s in answerable) / m, 3),
        "answer_phrase_rate": round(sum(s.phrase_hit for s in answerable) / m, 3),
        "abstain_accuracy": round(sum(s.passed for s in absent) / len(absent), 3) if absent else None,
        "pass_by_kind": {k: round(sum(s.passed for s in v) / len(v), 3) for k, v in sorted(kinds.items())},
        "citation_validity": round(sum(s.citation_validity for s in answerable) / m, 3),
        "cost_usd": round(sum(s.cost_usd for s in scores), 4),
        "cost_per_question_usd": round(sum(s.cost_usd for s in scores) / n, 4),
        "mean_tool_calls": round(sum(s.tool_calls for s in scores) / n, 1),
        "mean_seconds": round(sum(s.duration_s for s in scores) / n, 1),
        "errors": [s.id for s in scores if s.error],
        "unpriced_responses": unpriced,
    }


# ---- grid --------------------------------------------------------------------------------


@dataclass
class Budget:
    """Total spend cap across the grid: no new question starts once it is reached."""

    limit_usd: float
    spent_usd: float = 0.0
    # A failed run reports no usage, but a paid model may still have spent up to the
    # per-question cap (that cap is itself one way a run fails), so count the cap.
    error_charge_usd: float = 0.0

    @property
    def exhausted(self) -> bool:
        return self.spent_usd >= self.limit_usd


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-")


async def run_cell(harness: Any, items: list[dict[str, Any]], concurrency: int, budget: Budget):  # type: ignore[no-untyped-def]
    sem = asyncio.Semaphore(concurrency)

    async def one(item: dict[str, Any]) -> dict[str, Any]:
        async with sem:
            if budget.exhausted:
                return {"error": "skipped: grid budget reached", "skipped": True}
            try:
                result = await harness.ask(item["question"])
                record: dict[str, Any] = json.loads(result.record.to_json())
            except Exception as exc:  # scored as a failure, never hidden
                record = {"error": f"{type(exc).__name__}: {exc}", "charged_usd": budget.error_charge_usd}
                budget.spent_usd += budget.error_charge_usd
                return record
            budget.spent_usd += float((record.get("usage") or {}).get("cost_usd") or 0.0)
            return record

    return await asyncio.gather(*(one(i) for i in items))


def build_settings(args: argparse.Namespace, model: str, scratch: Path, runs: Path) -> Any:
    from brain_harness.config import Settings

    return Settings.model_validate(
        {
            "bundles": {
                "corpus": {"path": str(Path(args.corpus).resolve()), "description": args.description},
            },
            "default_bundle": "corpus",
            "roles": {"planner": {"model": model}},
            "scratch_dir": str(scratch),
            "run_log_dir": str(runs),
            "budgets": {"max_cost_usd": args.per_question_cost},
        }
    )


def markdown_table(summary: dict[str, Any]) -> str:
    lines = []
    if summary.get("retrieval"):
        lines += [
            "## Retrieval only (no model)",
            "",
            "| retriever | hit@1 | hit@5 | hit@10 | all gold@10 | MRR |",
            "|---|---|---|---|---|---|",
        ]
        for mode, r in summary["retrieval"].items():
            lines.append(f"| {mode} | {r['hit@1']} | {r['hit@5']} | {r['hit@10']} | {r['all_gold@10']} | {r['mrr']} |")
        lines.append("")
    if summary.get("cells"):
        lines += [
            "## Agent grid",
            "",
            "| model | arm | delivery | pass | found | grounded | answer | abstain | $/question | calls | s |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for c in summary["cells"]:
            s = c["summary"]
            lines.append(
                f"| {c['model']} | {c['arm']} | {c['delivery']} | {s['pass_rate']} | {s['found_rate']} | "
                f"{s['grounded_rate']} | {s['answer_phrase_rate']} | {s['abstain_accuracy']} | "
                f"{s['cost_per_question_usd']} | {s['mean_tool_calls']} | {s['mean_seconds']} |"
            )
        lines += ["", "Pass by kind:", ""]
        for c in summary["cells"]:
            kinds = ", ".join(f"{k} {v}" for k, v in c["summary"]["pass_by_kind"].items())
            lines.append(f"- {c['model']} / {c['arm']} / {c['delivery']}: {kinds}")
    if summary.get("spent_usd") is not None:
        lines += ["", f"Total spend: ${summary['spent_usd']:.2f} (cap ${summary['max_cost_usd']:.2f})"]
    return "\n".join(lines) + "\n"


def open_index(args: argparse.Namespace, need_vectors: bool) -> Any:
    from brain_harness.index.chunks import ChunkIndex, make_embedder

    corpus = Path(args.corpus).resolve()
    embedder = make_embedder(args.embedder) if need_vectors else None
    key = hashlib.sha256(f"{corpus}|{args.embedder if need_vectors else 'bm25'}".encode()).hexdigest()[:12]
    db = Path(args.index) if args.index else Path(".brain/search-grid") / f"{key}.sqlite"
    index = ChunkIndex(db, embedder)

    def progress(done: int, total: int) -> None:
        print(f"\r  embedding chunks {done}/{total}", end="", file=sys.stderr, flush=True)

    print(f"Indexing {corpus} ({args.embedder if need_vectors else 'BM25 only'}) ...", file=sys.stderr)
    if index.build(corpus, progress=progress):
        print(f"\n  built {index.size} chunks at {db}", file=sys.stderr)
    else:
        print(f"  up to date: {index.size} chunks at {db}", file=sys.stderr)
    return index


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m evals.search_grid", description=__doc__.split("\n\n")[0])
    p.add_argument("--corpus", required=True, help="folder of Markdown files")
    p.add_argument("--questions", required=True, help="golden question YAML (see evals/SEARCH-GRID.md)")
    p.add_argument("--model", action="append", default=[], help="provider:model, repeatable; none = retrieval only")
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--delivery", default=",".join(DELIVERIES))
    p.add_argument("--embedder", default=DEFAULT_EMBEDDER)
    p.add_argument("--index", help="SQLite index path (default .brain/search-grid/<hash>.sqlite)")
    p.add_argument("--limit", type=int, help="only the first N questions (a pilot)")
    p.add_argument("--kinds", help="comma list of kinds to keep, e.g. lookup,paraphrase")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--max-cost", type=float, default=25.0, help="total USD cap for the whole grid")
    p.add_argument("--per-question-cost", type=float, default=0.75, help="USD cap per answer")
    p.add_argument("--out", default="private/search-grid")
    p.add_argument(
        "--description",
        default="Machine-generated meeting transcripts in Markdown, one file per recording; no frontmatter. "
        "Speaker labels are local to each file.",
    )
    args = p.parse_args(argv)

    arms = tuple(a for a in args.arms.split(",") if a)
    deliveries = tuple(d for d in args.delivery.split(",") if d)
    if bad := set(arms) - set(ARMS) or set(deliveries) - set(DELIVERIES):
        p.error(f"unknown arm or delivery: {sorted(bad)}")
    items = load_questions(Path(args.questions))
    if args.kinds:
        keep = set(args.kinds.split(","))
        items = [i for i in items if i.get("kind", "lookup") in keep]
    if args.limit:
        items = items[: args.limit]

    if args.model:
        from brain_harness.models.registry import missing_key, normalize

        missing = {m: k for m in args.model if (k := missing_key(normalize(m)))}
        if missing:
            p.error("missing API keys: " + ", ".join(f"{m} needs {k}" for m, k in missing.items()))

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = Path(args.out) / stamp
    out.mkdir(parents=True, exist_ok=True)
    need_vectors = any(a in {"vector", "hybrid"} for a in arms) or not args.model
    index = open_index(args, need_vectors)

    summary: dict[str, Any] = {"questions": len(items), "embedder": args.embedder if need_vectors else None}
    rows, retrieval = retrieval_eval(index, items, RETRIEVERS if need_vectors else ("bm25",))
    summary["retrieval"] = retrieval
    (out / "retrieval.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    if args.model:
        from brain_harness.agent.loop import Harness

        budget = Budget(args.max_cost)
        cells = []
        for model in args.model:
            local = model.split(":", 1)[0] in LOCAL_PROVIDERS
            budget.error_charge_usd = 0.0 if local else args.per_question_cost
            for arm in arms:
                for delivery in deliveries:
                    name = slug(f"{model}__{arm}__{delivery}")
                    if budget.exhausted:
                        print(f"skip {name}: grid budget reached", file=sys.stderr)
                        continue
                    print(f"Running {name} on {len(items)} questions ...", file=sys.stderr)
                    settings = build_settings(args, model, out / "scratch" / name, out / "runs")
                    harness = Harness(settings, arm=arm, delivery=delivery, chunk_index=index)
                    records = asyncio.run(run_cell(harness, items, args.concurrency, budget))
                    scores = [score_answer(i, r) for i, r in zip(items, records, strict=True)]
                    unpriced = sum(int((r.get("usage") or {}).get("unpriced_responses") or 0) for r in records)
                    cell_summary = summarize_cell(scores, unpriced)
                    if unpriced and not local:
                        print(
                            f"  warning: {unpriced} responses from {model} had no price, so spend is undercounted",
                            file=sys.stderr,
                        )
                    cell = {"model": model, "arm": arm, "delivery": delivery, "summary": cell_summary}
                    cells.append(cell)
                    with (out / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
                        for s, r in zip(scores, records, strict=True):
                            fh.write(json.dumps({"score": asdict(s), "record": r}, default=str) + "\n")
                    s = cell["summary"]
                    print(
                        f"  pass {s['pass_rate']}  found {s['found_rate']}  ${s['cost_usd']:.2f}  "
                        f"(grid ${budget.spent_usd:.2f} of ${budget.limit_usd:.2f})",
                        file=sys.stderr,
                    )
        summary["cells"] = cells
        summary["spent_usd"] = round(budget.spent_usd, 4)
        summary["max_cost_usd"] = args.max_cost

    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    table = markdown_table(summary)
    (out / "summary.md").write_text(table, encoding="utf-8")
    print(table)
    print(f"Results in {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
