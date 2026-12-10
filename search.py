"""Step 3a: Bare-bones hybrid search (pgvector + Postgres FTS + RRF + cross-encoder rerank)."""

import argparse

import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import CrossEncoder, SentenceTransformer

import config

_embed_model: SentenceTransformer | None = None
_rerank_model: CrossEncoder | None = None


def get_embed_model() -> SentenceTransformer:
    global _embed_model
    if _embed_model is None:
        _embed_model = SentenceTransformer(config.EMBED_MODEL)
    return _embed_model


def get_rerank_model() -> CrossEncoder:
    global _rerank_model
    if _rerank_model is None:
        _rerank_model = CrossEncoder(config.RERANK_MODEL)
    return _rerank_model


def embed_query(query: str) -> list[float]:
    model = get_embed_model()
    # BGE v1.5 models were trained with this instruction prefix for short retrieval queries.
    text = query
    name = config.EMBED_MODEL.lower()
    if "bge-" in name and "v1.5" in name:
        text = f"Represent this sentence for searching relevant passages: {query}"
    vec = model.encode(text, normalize_embeddings=True, show_progress_bar=False)
    return vec.tolist()


def vector_search(conn: psycopg.Connection, query: str, limit: int) -> list[dict]:
    """Dense semantic retrieval via pgvector HNSW cosine similarity."""
    qvec = embed_query(query)
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, source_path, page_title, heading_path, content,
                   1 - (embedding <=> %s::vector) AS score
            FROM chunks
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (qvec, qvec, limit),
        )
        rows = cur.fetchall()

    return [
        {
            "id": r[0],
            "source_path": r[1],
            "page_title": r[2],
            "heading_path": r[3],
            "content": r[4],
            "vector_score": float(r[5]),
            "vector_rank": rank,
        }
        for rank, r in enumerate(rows, start=1)
    ]


def keyword_search(conn: psycopg.Connection, query: str, limit: int) -> list[dict]:
    """
    Keyword retrieval via Postgres FTS (GIN index + weighted tsvector + ts_rank_cd).

    Why OR-joined plainto_tsquery?
    plainto_tsquery() joins all terms with AND ('&'), so natural-language questions
    often return 0 hits. Replacing '&' with '|' gives BM25-like recall across any
    matching stemmed terms while ts_rank_cd naturally boosts chunks matching more terms.
    Normalization flag 1 divides by 1 + log(document length).
    """
    with conn.cursor() as cur:
        cur.execute(
            f"""
            WITH q AS (
                SELECT NULLIF(
                    replace(plainto_tsquery('{config.FTS_LANGUAGE}', %s)::text, ' & ', ' | '),
                    ''
                )::tsquery AS tsq
            )
            SELECT c.id, c.source_path, c.page_title, c.heading_path, c.content,
                   ts_rank_cd(c.fts, q.tsq, 1) AS score
            FROM chunks c, q
            WHERE q.tsq IS NOT NULL AND c.fts @@ q.tsq
            ORDER BY score DESC
            LIMIT %s
            """,
            (query, limit),
        )
        rows = cur.fetchall()

    return [
        {
            "id": r[0],
            "source_path": r[1],
            "page_title": r[2],
            "heading_path": r[3],
            "content": r[4],
            "keyword_score": float(r[5]),
            "keyword_rank": rank,
        }
        for rank, r in enumerate(rows, start=1)
    ]


def rrf_merge(
    vec_hits: list[dict],
    kw_hits: list[dict],
    rrf_k: int = config.RRF_K,
    vec_weight: float = config.VECTOR_WEIGHT,
    kw_weight: float = config.KEYWORD_WEIGHT,
) -> list[dict]:
    """Reciprocal Rank Fusion: score = w_vec / (k + rank_vec) + w_kw / (k + rank_kw)."""
    merged: dict[int, dict] = {}

    for hit in vec_hits:
        doc = merged.setdefault(hit["id"], {**hit, "rrf_score": 0.0})
        doc["vector_rank"] = hit["vector_rank"]
        doc["vector_score"] = hit["vector_score"]
        doc["rrf_score"] += vec_weight / (rrf_k + hit["vector_rank"])

    for hit in kw_hits:
        doc = merged.setdefault(hit["id"], {**hit, "rrf_score": 0.0})
        doc["keyword_rank"] = hit["keyword_rank"]
        doc["keyword_score"] = hit["keyword_score"]
        doc["rrf_score"] += kw_weight / (rrf_k + hit["keyword_rank"])

    return sorted(merged.values(), key=lambda d: d["rrf_score"], reverse=True)


def rerank(query: str, candidates: list[dict], top_k: int) -> list[dict]:
    """Cross-encoder reranking over (query, chunk_content) pairs."""
    if not candidates:
        return []
    model = get_rerank_model()
    pairs = [(query, c["content"]) for c in candidates]
    scores = model.predict(pairs, show_progress_bar=False)
    for cand, score in zip(candidates, scores):
        cand["rerank_score"] = float(score)
    return sorted(candidates, key=lambda d: d["rerank_score"], reverse=True)[:top_k]


def hybrid_search(
    query: str,
    top_k: int | None = None,
    mode: str | None = None,
    use_reranker: bool | None = None,
    candidate_k: int | None = None,
    rerank_top_n: int | None = None,
) -> list[dict]:
    """Run vector, keyword, or hybrid search, merge via RRF, optionally rerank top 20 -> top 5."""
    top_k = top_k if top_k is not None else config.FINAL_TOP_K
    mode = (mode or config.SEARCH_MODE).lower()
    use_reranker = config.USE_RERANKER if use_reranker is None else use_reranker
    candidate_k = candidate_k if candidate_k is not None else config.CANDIDATE_K
    rerank_top_n = rerank_top_n if rerank_top_n is not None else config.RERANK_TOP_N

    if mode not in {"hybrid", "vector", "keyword"}:
        raise ValueError(f"Invalid mode={mode!r}. Expected 'hybrid', 'vector', or 'keyword'.")

    with psycopg.connect(config.DATABASE_URL) as conn:
        register_vector(conn)
        vec_hits = vector_search(conn, query, limit=candidate_k) if mode in {"hybrid", "vector"} else []
        kw_hits = keyword_search(conn, query, limit=candidate_k) if mode in {"hybrid", "keyword"} else []

    if mode == "hybrid":
        candidates = rrf_merge(vec_hits, kw_hits)[:rerank_top_n]
    elif mode == "vector":
        candidates = vec_hits[:rerank_top_n]
    else:
        candidates = kw_hits[:rerank_top_n]

    if use_reranker:
        return rerank(query, candidates, top_k=top_k)
    return candidates[:top_k]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Query the local hybrid search index.")
    parser.add_argument("query", help="Search query")
    parser.add_argument("--top-k", type=int, default=config.FINAL_TOP_K)
    parser.add_argument("--mode", choices=["hybrid", "vector", "keyword"], default=config.SEARCH_MODE)
    parser.add_argument("--no-rerank", action="store_true", help="Skip cross-encoder reranking")
    args = parser.parse_args()

    results = hybrid_search(
        args.query,
        top_k=args.top_k,
        mode=args.mode,
        use_reranker=not args.no_rerank,
    )

    print(f"\nQuery: {args.query}")
    print(f"Mode: {args.mode} | Reranker: {not args.no_rerank} | Returned: {len(results)}\n")
    for i, r in enumerate(results, start=1):
        scores = []
        if "rerank_score" in r:
            scores.append(f"rerank={r['rerank_score']:.3f}")
        if "rrf_score" in r:
            scores.append(f"rrf={r['rrf_score']:.4f}")
        if "vector_rank" in r:
            scores.append(f"vec=#{r['vector_rank']} ({r['vector_score']:.3f})")
        if "keyword_rank" in r:
            scores.append(f"kw=#{r['keyword_rank']} ({r['keyword_score']:.3f})")

        preview = r["content"].replace("\n", " ")[:220]
        print(f"[{i}] {r['source_path']} | {r['heading_path']}")
        print(f"    {' | '.join(scores)}")
        print(f"    {preview}...\n")
