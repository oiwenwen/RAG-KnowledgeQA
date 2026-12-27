"""BM25 offline, or compare methods on a deterministic RGB Chinese sample."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.embedding_cache import cached_vectors
from evaluation.run_evaluation import MODES, retrieve_mode
from rag_system.config import settings
from rag_system.retrieval import KeywordIndex, RetrievalEngine, question_clauses
from rag_system.service import KnowledgeService, SYSTEM_VERSION


def passage_set(passages: list[str]) -> set[str]:
    return {" ".join(passage.split()) for passage in passages if passage.strip()}


def candidate_pool(record: dict):
    positive = passage_set(record["positive"])
    negative = passage_set(record["negative"])
    conflicts = positive & negative
    # Fix tie order independently of the original positive and negative order.
    candidates = sorted(positive ^ negative, key=lambda text: hashlib.sha256(text.encode()).digest())
    relevant = positive - conflicts
    details = {"id": record["id"], "candidate_count": len(candidates),
               "relevant_count": len(relevant), "conflicting_passages": len(conflicts)}
    if not relevant or not (negative - conflicts):
        details["skipped"] = "requires both relevant and nonrelevant passages"
    return candidates, relevant, details


def score(details, relevant, ranked):
    hits = [rank for rank, text in enumerate(ranked, 1) if text in relevant]
    return details | {"relevant_ranks": hits, "recall_at_k": len(hits) / len(relevant),
                      "reciprocal_rank_at_k": 1 / hits[0] if hits else 0.0}


def evaluate_case(record: dict, top_k: int) -> dict:
    candidates, relevant, details = candidate_pool(record)
    if "skipped" in details:
        return details
    ranking = KeywordIndex(candidates).search(record["query"], top_k)
    return score(details, relevant, [candidates[i] for i, _ in ranking])


def compare_sample(records, count, top_k, offset=0):
    ordered = sorted(records, key=lambda r: hashlib.sha256(str(r["id"]).encode()).digest())
    sample = ordered[offset:offset + count]
    pools = [(r["query"], *candidate_pool(r)) for r in sample]
    texts = list(dict.fromkeys(t for query, pool, _, meta in pools if "skipped" not in meta
                               for t in [query, *pool, *question_clauses(query)]))
    vectors = dict(zip(texts, cached_vectors(texts)))
    rows = {mode: [] for mode in MODES}
    for query, candidates, relevant, details in pools:
        if "skipped" in details:
            for output in rows.values():
                output.append(details)
            continue
        normalized = KnowledgeService._normalize([vectors[t] for t in candidates])
        engine = RetrievalEngine([{"content": t, "vector": v} for t, v in zip(candidates, normalized)])
        parts = [vectors[t] for t in engine.coverage_queries(query, top_k)]
        for mode in MODES:
            ranked = retrieve_mode(engine, query, vectors[query], mode, top_k, parts)
            rows[mode].append(score(details, relevant, [r["content"] for r in ranked]))
    return rows


def summarize(rows):
    scored = [row for row in rows if "skipped" not in row]
    if not scored:
        raise ValueError("The dataset has no eligible questions")
    count = len(scored)
    return {
        "dataset_questions": len(rows), "scored_questions": count, "skipped_questions": len(rows) - count,
        "conflicting_passages": sum(row["conflicting_passages"] for row in rows),
        "mean_candidate_count": round(sum(row["candidate_count"] for row in scored) / count, 2),
        "hit_rate_at_1": round(sum(1 in row["relevant_ranks"] for row in scored) / count, 4),
        "hit_rate_at_k": round(sum(bool(row["relevant_ranks"]) for row in scored) / count, 4),
        "mean_recall_at_k": round(sum(row["recall_at_k"] for row in scored) / count, 4),
        "mean_reciprocal_rank_at_k": round(sum(row["reciprocal_rank_at_k"] for row in scored) / count, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval on labeled RGB Chinese candidate pools")
    parser.add_argument("input", type=Path, help="path to RGB data/zh_refine.json")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--compare-sample", type=int,
                        help="send N public RGB questions and their passages to the embedding API, reuse cache")
    parser.add_argument("--sample-offset", type=int, default=0, help="skip this many records in the fixed hash order")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "rgb_retrieval_results.json")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")

    raw = args.input.read_bytes()
    records = []
    for line_number, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            if (not isinstance(record["query"], str) or not isinstance(record["positive"], list)
                    or not isinstance(record["negative"], list)):
                raise ValueError("expected a query string and two lists of passages")
            records.append(record)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            parser.error(f"Invalid RGB record on line {line_number}: {exc}")
    if args.sample_offset < 0 or (args.sample_offset and not args.compare_sample):
        parser.error("--sample-offset requires --compare-sample and a nonnegative offset")
    if args.compare_sample is not None and not 1 <= args.compare_sample <= len(records) - args.sample_offset:
        parser.error("sample must fit in the records left after --sample-offset")
    try:
        if args.compare_sample:
            rows = compare_sample(records, args.compare_sample, args.top_k, args.sample_offset)
            summary = {mode: summarize(output) for mode, output in rows.items()}
        else:
            rows = [evaluate_case(r, args.top_k) for r in records]
            summary = summarize(rows)
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        parser.error(str(exc))
    result = {
        "system_version": SYSTEM_VERSION, "mode": "comparison" if args.compare_sample else "bm25", "top_k": args.top_k,
        "protocol": "retrieval within the labeled positive and negative passages supplied for each query",
        "source": "https://github.com/chen700564/RGB/blob/master/data/zh_refine.json",
        "paper": "https://doi.org/10.1609/AAAI.V38I16.29728",
        "license": "CC BY-NC-SA 4.0", "dataset_sha256": hashlib.sha256(raw).hexdigest(),
        "summary": summary, "details": rows,
    }
    if args.compare_sample:
        result.update(sample_size=args.compare_sample, sample_offset=args.sample_offset,
                      selection="ascending SHA256 of UTF-8 string ID",
                      embedding_model=settings.embedding_model, similarity_threshold=settings.similarity_threshold)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Results saved to: {args.output}")


if __name__ == "__main__":
    main()
