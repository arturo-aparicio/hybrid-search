"""Step 5: Evaluate retrieval hit rate, LLM-judged answer correctness, and citation presence."""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import httpx

# Allow running directly as `uv run python evals/eval.py`
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from search import hybrid_search

GOLDEN_PATH = Path(__file__).resolve().parent / "golden.jsonl"


def ollama_chat(model: str, system: str, user: str, json_mode: bool = False) -> str:
    payload: dict = {
        "model": model,
        "stream": False,
        "options": {"temperature": 0},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    if json_mode:
        payload["format"] = "json"

    resp = httpx.post(f"{config.OLLAMA_URL}/api/chat", json=payload, timeout=120.0)
    resp.raise_for_status()
    return resp.json()["message"]["content"].strip()


def generate_answer(question: str, chunks: list[dict]) -> str:
    context_blocks = []
    for i, c in enumerate(chunks, start=1):
        context_blocks.append(
            f"[{i}] source: {c['source_path']} | section: {c['heading_path']}\n{c['content']}"
        )
    context = "\n\n---\n\n".join(context_blocks)

    system = (
        "You answer FastAPI questions using ONLY the provided documentation excerpts. "
        "Be concise and accurate (2-4 sentences). "
        "Always cite the exact source file path(s) you used in square brackets, "
        "for example [tutorial/background-tasks.md]. "
        "If the excerpts do not contain the answer, say you do not know."
    )
    user = f"Documentation excerpts:\n\n{context}\n\nQuestion: {question}"
    return ollama_chat(config.LLM_MODEL, system=system, user=user)


def judge_answer(question: str, expected: str, actual: str) -> dict:
    system = (
        "You are a strict technical evaluator grading a RAG system's answer against a reference answer. "
        "Return ONLY valid JSON with keys: "
        '"score" (number: 1.0 if accurate and covers the key facts, 0.5 if partially correct or missing a key detail, 0.0 if wrong or refused), '
        '"correct" (boolean: true only if score == 1.0), '
        '"reason" (one short sentence).'
    )
    user = (
        f"Question: {question}\n\n"
        f"Expected answer: {expected}\n\n"
        f"System answer: {actual}"
    )
    raw = ollama_chat(config.JUDGE_MODEL, system=system, user=user, json_mode=True)
    try:
        parsed = json.loads(raw)
        score = float(parsed.get("score", 0.0))
        score = max(0.0, min(1.0, score))
        return {
            "score": score,
            "correct": bool(parsed.get("correct", score >= 1.0)),
            "reason": str(parsed.get("reason", "")),
        }
    except (json.JSONDecodeError, ValueError, TypeError):
        return {"score": 0.0, "correct": False, "reason": f"Judge parse error: {raw[:120]}"}


def check_citations(answer: str, retrieved_sources: list[str], expected_sources: list[str]) -> dict:
    cited_retrieved = [s for s in set(retrieved_sources) if s in answer]
    cited_expected = [s for s in set(expected_sources) if s in answer]
    return {
        "has_citation": len(cited_retrieved) > 0,
        "has_expected_citation": len(cited_expected) > 0,
        "cited_sources": sorted(cited_retrieved),
    }


def active_config_snapshot() -> dict:
    return {
        "SEARCH_MODE": config.SEARCH_MODE,
        "USE_RERANKER": config.USE_RERANKER,
        "EMBED_MODEL": config.EMBED_MODEL,
        "RERANK_MODEL": config.RERANK_MODEL,
        "CANDIDATE_K": config.CANDIDATE_K,
        "RERANK_TOP_N": config.RERANK_TOP_N,
        "FINAL_TOP_K": config.FINAL_TOP_K,
        "RRF_K": config.RRF_K,
        "VECTOR_WEIGHT": config.VECTOR_WEIGHT,
        "KEYWORD_WEIGHT": config.KEYWORD_WEIGHT,
        "MAX_CHUNK_CHARS": config.MAX_CHUNK_CHARS,
        "CHUNK_OVERLAP_CHARS": config.CHUNK_OVERLAP_CHARS,
        "SPLIT_HEADING_LEVEL": config.SPLIT_HEADING_LEVEL,
        "PREPEND_CONTEXT": config.PREPEND_CONTEXT,
        "LLM_MODEL": config.LLM_MODEL,
        "JUDGE_MODEL": config.JUDGE_MODEL,
    }


def run_eval(
    golden_path: Path = GOLDEN_PATH,
    limit: int | None = None,
    retrieval_only: bool = False,
) -> dict:
    items = [json.loads(line) for line in golden_path.read_text().splitlines() if line.strip()]
    if limit:
        items = items[:limit]

    t0 = time.perf_counter()
    results = []

    for idx, item in enumerate(items, start=1):
        q = item["question"]
        expected_sources = item["expected_sources"]
        hits = hybrid_search(q)
        retrieved_sources = [h["source_path"] for h in hits]

        first_match_rank = next(
            (r for r, src in enumerate(retrieved_sources, start=1) if src in expected_sources),
            None,
        )
        hit = first_match_rank is not None
        rr = 1.0 / first_match_rank if first_match_rank else 0.0

        row = {
            "id": item["id"],
            "category": item.get("category", "general"),
            "question": q,
            "expected_sources": expected_sources,
            "retrieved_sources": retrieved_sources,
            "hit": hit,
            "first_match_rank": first_match_rank,
            "reciprocal_rank": round(rr, 4),
        }

        if not retrieval_only:
            answer = generate_answer(q, hits)
            judgment = judge_answer(q, item["expected_answer"], answer)
            citations = check_citations(answer, retrieved_sources, expected_sources)
            row.update(
                {
                    "expected_answer": item["expected_answer"],
                    "answer": answer,
                    "judge": judgment,
                    "citations": citations,
                }
            )
            status = (
                f"hit={'Y' if hit else 'N'}(#{first_match_rank or '-'}) "
                f"judge={judgment['score']:.1f} "
                f"cite={'Y' if citations['has_citation'] else 'N'}"
            )
        else:
            status = f"hit={'Y' if hit else 'N'}(#{first_match_rank or '-'})"

        print(f"[{idx:02d}/{len(items):02d}] {status} | {q[:72]}")
        results.append(row)

    n = len(results)
    summary: dict = {
        "num_questions": n,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "retrieval_hit_rate": round(sum(r["hit"] for r in results) / n, 4),
        "mrr": round(sum(r["reciprocal_rank"] for r in results) / n, 4),
    }

    if not retrieval_only:
        summary.update(
            {
                "answer_score_avg": round(sum(r["judge"]["score"] for r in results) / n, 4),
                "answer_pass_rate": round(sum(r["judge"]["correct"] for r in results) / n, 4),
                "citation_presence_rate": round(sum(r["citations"]["has_citation"] for r in results) / n, 4),
                "expected_citation_rate": round(
                    sum(r["citations"]["has_expected_citation"] for r in results) / n, 4
                ),
            }
        )

    # Category breakdown (exact_api vs conceptual vs nuance)
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        by_cat[r["category"]].append(r)

    summary["by_category"] = {}
    for cat, rows in sorted(by_cat.items()):
        cat_stats = {
            "count": len(rows),
            "hit_rate": round(sum(r["hit"] for r in rows) / len(rows), 4),
            "mrr": round(sum(r["reciprocal_rank"] for r in rows) / len(rows), 4),
        }
        if not retrieval_only:
            cat_stats["answer_score_avg"] = round(sum(r["judge"]["score"] for r in rows) / len(rows), 4)
        summary["by_category"][cat] = cat_stats

    return {"config": active_config_snapshot(), "summary": summary, "results": results}


def print_summary(report: dict, baseline_path: Path | None = None) -> None:
    s = report["summary"]
    c = report["config"]
    print("\n================ EVAL SUMMARY ================")
    print(f"Mode: {c['SEARCH_MODE']} | Reranker: {c['USE_RERANKER']} | Top-K: {c['FINAL_TOP_K']} | RRF_K: {c['RRF_K']}")
    print(f"Questions: {s['num_questions']} | Elapsed: {s['elapsed_seconds']}s")
    print(f"Retrieval Hit@{c['FINAL_TOP_K']}: {s['retrieval_hit_rate']*100:5.1f}%  |  MRR: {s['mrr']:.3f}")
    if "answer_score_avg" in s:
        print(
            f"Answer Correctness: {s['answer_score_avg']*100:5.1f}% avg "
            f"({s['answer_pass_rate']*100:5.1f}% full pass)"
        )
        print(
            f"Citation Presence:  {s['citation_presence_rate']*100:5.1f}% any retrieved "
            f"({s['expected_citation_rate']*100:5.1f}% expected source)"
        )

    print("\nBy category:")
    for cat, stats in s["by_category"].items():
        extra = f" | ans={stats['answer_score_avg']*100:5.1f}%" if "answer_score_avg" in stats else ""
        print(f"  {cat:12s} (n={stats['count']:2d}): hit={stats['hit_rate']*100:5.1f}% | mrr={stats['mrr']:.3f}{extra}")

    if baseline_path and baseline_path.exists():
        base = json.loads(baseline_path.read_text())["summary"]
        print(f"\nDelta vs {baseline_path.name}:")
        for key in ("retrieval_hit_rate", "mrr", "answer_score_avg", "citation_presence_rate"):
            if key in s and key in base:
                diff = s[key] - base[key]
                print(f"  {key:24s}: {base[key]:.3f} -> {s[key]:.3f} ({diff:+.3f})")
    print("==============================================\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run hybrid search & RAG evaluation.")
    parser.add_argument("--golden", type=Path, default=GOLDEN_PATH)
    parser.add_argument("--limit", type=int, default=None, help="Run only first N questions")
    parser.add_argument("--retrieval-only", action="store_true", help="Skip Ollama answer + judge (fast ablation)")
    parser.add_argument("--save", type=Path, default=None, help="Save JSON report to path")
    parser.add_argument("--compare", type=Path, default=None, help="Compare summary against a saved baseline JSON")
    args = parser.parse_args()

    report = run_eval(golden_path=args.golden, limit=args.limit, retrieval_only=args.retrieval_only)
    print_summary(report, baseline_path=args.compare)

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Saved report to {args.save}")
