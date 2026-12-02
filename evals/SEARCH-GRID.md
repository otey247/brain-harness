# Search grid: grep vs vector vs hybrid

Does an agent find answers in a pile of Markdown better with grep, with vector search, or with both? This experiment answers that on one corpus and one question set, across models.

## What it measures

**1. Retrieval only.** No model calls and no cost. The corpus is cut into overlapping passages (250 words, 50 words of overlap, line-addressed), and each question is ranked three ways:

| Retriever | How it ranks |
|---|---|
| `bm25` | SQLite FTS5 keyword ranking |
| `vector` | cosine similarity of embeddings (default `fastembed:BAAI/bge-small-en-v1.5`, local CPU) |
| `hybrid` | reciprocal rank fusion of the two |

Reported per retriever: hit@1, hit@5, hit@10 (a gold span within the top k), all_gold@10 (every gold span in the top 10) and MRR.

**2. Agent grid.** The harness answers every question once per cell, where a cell is model × arm × delivery.

| Arm | Tools the agent gets |
|---|---|
| `grep` | list, glob, grep, read, frontmatter_query, links |
| `vector` | the same minus grep, plus `search` over vectors |
| `hybrid` | everything, with `search` fusing BM25 and vectors |

| Delivery | What a grep or search call returns |
|---|---|
| `inline` | the results, capped as usual |
| `file` | a pointer to a scratch file holding the results, which the agent reads or greps |

Each answer is scored:

- **pass**: cited every gold file and the answer contains one of the `expect_any` phrases. For an `absent` question, pass means the agent said the corpus does not answer it.
- **grounded**: every gold span is covered by a citation that checks out, within 3 lines.
- **found**: the agent opened every gold file at some point.
- cost per question, tool calls and seconds.

## Question file

YAML with an `items` list. See `golden/search-grid-example.yaml` and the synthetic notes in `fixtures/notes/`.

```yaml
items:
  - id: ex-lookup-01
    kind: lookup            # lookup | paraphrase | multi-hop | compare | absent
    question: How many retries did we agree for the nightly ingestion job?
    expect_paths: [ingest-sync.md]
    gold:
      - {path: ingest-sync.md, lines: [7, 7], quote: "cap it at three retries"}
    expect_any: [three, "3"]
```

Paths are relative to `--corpus`. Line ranges are 1-based and inclusive. `absent` items have no gold.

**Keep real question sets out of git.** They quote the corpus. Put them in `private/` (git-ignored), which is also where results go by default.

## Running it

```bash
uv sync --all-packages --group embeddings        # fastembed + numpy, local embeddings

# Free: retrieval only, no model calls
uv run python -m evals.search_grid --corpus PATH/TO/notes --questions private/questions.yaml

# Agent grid: one or more models, capped at $25 for the whole grid
export ANTHROPIC_API_KEY=...
uv run python -m evals.search_grid --corpus PATH/TO/notes --questions private/questions.yaml \
  --model claude:claude-sonnet-5-5 --model ollama:qwen3:8b --max-cost 25
```

Useful flags:

| Flag | Default | Use |
|---|---|---|
| `--arms` | `grep,vector,hybrid` | run a subset of arms |
| `--delivery` | `inline,file` | `inline` alone halves the grid |
| `--limit N` | all | pilot on the first N questions |
| `--kinds` | all | e.g. `lookup,paraphrase` |
| `--max-cost` | `25` | USD cap for the whole grid; no new question starts once it is reached |
| `--per-question-cost` | `0.75` | USD cap per answer |
| `--embedder` | `fastembed:BAAI/bge-small-en-v1.5` | or `ollama:<model>`, `openai:<model>`, `hash:256` (offline, not semantic) |
| `--index` | `.brain/search-grid/<hash>.sqlite` | the index is reused until the corpus, embedder or chunking changes |
| `--out` | `private/search-grid` | one timestamped folder per run |

Local models run through Ollama's OpenAI-compatible endpoint: set `OLLAMA_BASE_URL` (for example `http://localhost:11434/v1`) and `ollama pull` the model first.

The first run embeds the whole corpus once, which takes a few minutes on a laptop CPU for tens of thousands of passages. Later runs reuse the index.

## Output

Each run writes to `<out>/<timestamp>/`:

- `retrieval.jsonl`: per question and retriever, the rank of each gold span
- `<model>__<arm>__<delivery>.jsonl`: per question, the score and the full run record
- `summary.json` and `summary.md`: the tables, also printed at the end

A failed answer counts as a fail, never as a skip. When a paid model's run fails before reporting usage, the grid charges the per-question cap against `--max-cost`, so the total can only overstate spend.
