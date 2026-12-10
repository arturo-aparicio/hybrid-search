# Local Hybrid Search Lab (`pgvector` + Postgres FTS + RRF + Rerank + MCP + Evals)

A bare-bones, 100% local Python project for building intuition on how hybrid search actually works under the hood—no framework abstractions, no class hierarchies, just readable scripts and tunable knobs.

## Architecture

```
FastAPI Markdown docs (87 files)
  │
  ▼  ingest.py (heading-aware chunking + optional breadcrumb context)
Postgres 17 + pgvector (Docker)
  ├── HNSW vector index  (BAAI/bge-small-en-v1.5, 384-dim cosine)
  └── GIN FTS index      (weighted tsvector: A=title, B=heading, C=body)
  │
  ▼  search.py
  ├── Vector leg (top 20) ──┐
  │                         ├──► Reciprocal Rank Fusion (top 20)
  └── FTS leg (top 20)    ──┘          │
                                       ▼
                     Cross-encoder rerank (BAAI/bge-reranker-base)
                                       │
                                       ▼
                                   Top 5 chunks
                                       │
                  ┌────────────────────┴────────────────────┐
                  ▼                                         ▼
           mcp_server.py                             evals/eval.py
     stdio MCP tool: search_docs          Ollama (qwen2.5:7b) answer + judge
```

## Project Layout

| File | Purpose |
|---|---|
| `config.py` | All tunable knobs in one place (all overridable via env vars) |
| `docker-compose.yml` | Local `pgvector/pgvector:pg17` container on `localhost:5432` |
| `schema.sql` | Bare SQL schema with `vector(384)` HNSW index and weighted `tsvector` GIN index |
| `fetch_docs.py` | Sparse-clones FastAPI English `tutorial/` + `advanced/` Markdown docs into `data/docs/` |
| `ingest.py` | Heading-aware Markdown chunker, local embedding, Postgres loader |
| `search.py` | Pure functions: `vector_search`, `keyword_search`, `rrf_merge`, `rerank`, `hybrid_search` + CLI |
| `mcp_server.py` | Thin `mcp` v2 (`MCPServer`) stdio server exposing `search_docs` |
| `app.py` | Tiny zero-dependency local web UI (`http://127.0.0.1:8000`) for query & answers |
| `evals/golden.jsonl` | 30 real FastAPI questions (`exact_api`, `conceptual`, `nuance`) with reference answers & source pages |
| `evals/eval.py` | Scores retrieval Hit@K, MRR, LLM-judged answer correctness, and citation presence |
| `evals/baseline.json` | Saved baseline run + per-question diagnostics |

## Prerequisites

- Docker Desktop (or compatible Docker runtime)
- [uv](https://docs.astral.sh/uv/) (Python 3.12 managed automatically)
- [Ollama](https://ollama.com/) running locally with `qwen2.5:7b` (for Step 5 evals)

## Quickstart

```bash
# 1. Start local Postgres + pgvector
docker compose up -d --wait

# 2. Install Python dependencies
uv sync --python 3.12

# 3. Fetch the FastAPI Markdown doc set (87 files -> data/docs/)
uv run python fetch_docs.py

# 4. Chunk, embed, and load into pgvector + FTS (~5-13s on Apple Silicon)
uv run python ingest.py

# 5. Query from the CLI (shows rerank, RRF, vector rank/score, keyword rank/score)
uv run python search.py "how do lifespan dependencies work?"
uv run python search.py "max_body_size 413" --mode keyword --no-rerank

# 5b. Or launch the tiny local web UI (http://127.0.0.1:8000)
HF_HUB_OFFLINE=1 uv run python app.py

# 6. Run evals (make sure `ollama serve` is running and `ollama pull qwen2.5:7b` is done)
uv run python evals/eval.py --retrieval-only                 # fast (~2s) retrieval ablation
uv run python evals/eval.py --save evals/my_experiment.json --compare evals/baseline.json
```

> **Tip (100% air-gapped offline runs):** Once `BAAI/bge-small-en-v1.5` and `BAAI/bge-reranker-base` are cached locally, export `HF_HUB_OFFLINE=1` to skip HuggingFace Hub update checks on startup.

## Connecting the `search_docs` MCP Tool (Claude Desktop)

`mcp_server.py` runs over **stdio** and exposes one tool:

```
search_docs(query: str, top_k: int = 5, mode: str = "hybrid", use_reranker: bool = True)
```

Add this to `~/Library/Application Support/Claude/claude_desktop_config.json` (macOS GUI apps don't inherit your shell `PATH`, so use the absolute path to `uv`):

```json
{
  "mcpServers": {
    "hybrid-docs-search": {
      "command": "/Users/victoriaaparicio/.local/bin/uv",
      "args": [
        "run",
        "--directory",
        "/Users/victoriaaparicio/Projects/hybrid-search",
        "python",
        "mcp_server.py"
      ],
      "env": {
        "HF_HUB_OFFLINE": "1"
      }
    }
  }
}
```

Then restart Claude Desktop (making sure the `hybrid-search-pg` Docker container is running). Logs appear in `~/Library/Logs/Claude/mcp-server-hybrid-docs-search.log`.

## Baseline Results (30 Golden Questions)

Saved in `evals/baseline.json` using default knobs (`SPLIT_HEADING_LEVEL=3`, `MAX_CHUNK_CHARS=1200`, `CHUNK_OVERLAP_CHARS=200`, `PREPEND_CONTEXT=True`, `bge-small-en-v1.5`, `bge-reranker-base`, `qwen2.5:7b`):

| Metric | Baseline (`hybrid` + rerank) |
|---|---|
| Retrieval Hit@5 | **100.0%** (30/30) |
| MRR | **0.983** (29/30 at rank #1) |
| Answer Correctness (LLM judge avg) | **81.7%** (63.3% full pass) |
| Citation Presence | **83.3%** any retrieved (80.0% expected source) |

### Retrieval Ablation (`--retrieval-only` vs Baseline)

| Mode | Reranker | Hit@5 | Overall MRR | Conceptual MRR |
|---|---:|---:|---:|---:|
| `keyword` (Postgres FTS) | No | 83.3% | 0.739 | 0.750 |
| `vector` (`bge-small-en-v1.5`) | No | 100.0% | 0.936 | 0.808 |
| `hybrid` (1:1 RRF) | No | 96.7% | 0.867 | 0.767 |
| `hybrid` (RRF top-20 → rerank) | **Yes** | **100.0%** | **0.983** | **0.950** |

Notice a key real-world retrieval takeaway: naive 1:1 RRF *without* a reranker slightly hurt MRR compared to pure vector (`0.867` vs `0.936`) because noisy keyword matches pulled down strong semantic matches. Using hybrid RRF to assemble a high-recall top-20 pool and letting the cross-encoder rerank them beat every single-stage method (`0.983` MRR).

## Knobs & Experiments to Try

Every knob lives in `config.py` and can be overridden via environment variables:

```bash
# 1. Compare RRF fusion weights without reranking
VECTOR_WEIGHT=1.0 KEYWORD_WEIGHT=0.3 USE_RERANKER=false uv run python evals/eval.py --retrieval-only --compare evals/baseline.json

# 2. See what happens when you turn off heading/page breadcrumbs in chunks
PREPEND_CONTEXT=false uv run python ingest.py
uv run python evals/eval.py --retrieval-only --compare evals/baseline.json

# 3. Test smaller vs larger chunk sizes (re-ingests in ~5s)
MAX_CHUNK_CHARS=500 CHUNK_OVERLAP_CHARS=100 uv run python ingest.py
uv run python evals/eval.py --save evals/chunk500.json --compare evals/baseline.json

# 4. Try a tiny fast reranker
RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2 uv run python evals/eval.py --retrieval-only --compare evals/baseline.json

# 5. Inspect why specific answers scored 0.5 or missed citations
uv run python -c "import json; r=json.load(open('evals/baseline.json'))['results']; print('\n'.join(f'Q{x[\"id\"]}: score={x[\"judge\"][\"score\"]} cite={x[\"citations\"][\"has_citation\"]} | {x[\"judge\"][\"reason\"]}' for x in r if x['judge']['score'] < 1.0 or not x['citations']['has_citation']))"
```

## Implementation Notes Worth Reading

- **Why OR-joined `plainto_tsquery` in `search.py`?** Postgres `plainto_tsquery()` joins every query word with `&` (`AND`), so natural-language questions frequently return 0 rows. Replacing `' & '` with `' | '` preserves Postgres stemming and stopword filtering while giving BM25-like recall scored by `ts_rank_cd(..., 1)` (length-normalized).
- **Weighted `tsvector` in `schema.sql`:** `page_title` (`A`), `heading_path` (`B`), and `content` (`C`) are automatically maintained via a `GENERATED ALWAYS AS ... STORED` column.
- **Changing embedding dimensions:** `ingest.py` drops and recreates `chunks` using `config.EMBED_DIM`, so swapping `BAAI/bge-small-en-v1.5` (384) to `BAAI/bge-base-en-v1.5` (768) only requires updating `EMBED_MODEL` and `EMBED_DIM` and re-running `ingest.py`.
