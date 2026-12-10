"""Step 3b: Thin stdio MCP server exposing hybrid search as the `search_docs` tool."""

import json
import os

# Keep HuggingFace / tokenizer noise off stdout (MCP stdio uses stdout for JSON-RPC).
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

from mcp.server.mcpserver import MCPServer

import config
from search import hybrid_search

mcp = MCPServer("hybrid-docs-search")


@mcp.tool()
def search_docs(
    query: str,
    top_k: int = config.FINAL_TOP_K,
    mode: str = config.SEARCH_MODE,
    use_reranker: bool = config.USE_RERANKER,
) -> str:
    """
    Search the local FastAPI documentation using hybrid search (pgvector + Postgres FTS + RRF)
    and optional cross-encoder reranking.

    Args:
        query: Natural-language question or API keyword query.
        top_k: Number of final chunks to return (default 5).
        mode: Retrieval mode - "hybrid", "vector", or "keyword".
        use_reranker: Whether to rerank the top 20 merged candidates with the cross-encoder.
    """
    hits = hybrid_search(query=query, top_k=top_k, mode=mode, use_reranker=use_reranker)
    payload = [
        {
            "rank": i,
            "source_path": h["source_path"],
            "page_title": h["page_title"],
            "heading_path": h["heading_path"],
            "scores": {
                k: round(h[k], 4)
                for k in ("rerank_score", "rrf_score", "vector_score", "keyword_score")
                if k in h
            },
            "ranks": {
                k: h[k]
                for k in ("vector_rank", "keyword_rank")
                if k in h
            },
            "content": h["content"],
        }
        for i, h in enumerate(hits, start=1)
    ]
    return json.dumps(payload, indent=2)


if __name__ == "__main__":
    mcp.run(transport="stdio")
