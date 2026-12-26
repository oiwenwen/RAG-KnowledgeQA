"""Offline retrieval evaluation on the labeled passages supplied with RGB Chinese."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_system.retrieval import KeywordIndex
from rag_system.service import SYSTEM_VERSION


def passage_set(passages: list[str]) -> set[str]:
    return {" ".join(passage.split()) for passage in passages if passage.strip()}


def evaluate_case(record: dict, top_k: int) -> dict:
    query = record["query"]
    positive = passage_set(record["positive"])
    negative = passage_set(record["negative"])
    conflicts = positive & negative
    # Fix tie order independently of the original positive and negative order.
    candidates = sorted(positive ^ negative, key=lambda text: hashlib.sha256(text.encode()).digest())
    relevant = positive - conflicts
    details = {"id": record["id"], "candidate_count": len(candidates),
               "relevant_count": len(relevant), "conflicting_passages": len(conflicts)}
    if not relevant or not (negative - conflicts):
        return details | {"skipped": "requires both relevant and nonrelevant passages"}

    ranking = KeywordIndex(candidates).search(query, top_k)
    hits = [rank for rank, (index, _) in enumerate(ranking, 1) if candidates[index] in relevant]
    return details | {"relevant_ranks": hits, "recall_at_k": len(hits) / len(relevant),
                      "reciprocal_rank_at_k": 1 / hits[0] if hits else 0.0}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BM25 against the labeled RGB Chinese candidate pools")
    parser.add_argument("input", type=Path, help="path to RGB data/zh_refine.json")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "rgb_retrieval_results.json")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")

    raw = args.input.read_bytes()
    rows = []
    for line_number, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(evaluate_case(json.loads(line), args.top_k))
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            parser.error(f"Invalid RGB record on line {line_number}: {exc}")
    scored = [row for row in rows if "skipped" not in row]
    if not scored:
        parser.error("The dataset has no eligible questions")

    count = len(scored)
    summary = {
        "dataset_questions": len(rows), "scored_questions": count, "skipped_questions": len(rows) - count,
        "conflicting_passages": sum(row["conflicting_passages"] for row in rows),
        "mean_candidate_count": round(sum(row["candidate_count"] for row in scored) / count, 2),
        "hit_rate_at_1": round(sum(1 in row["relevant_ranks"] for row in scored) / count, 4),
        "hit_rate_at_k": round(sum(bool(row["relevant_ranks"]) for row in scored) / count, 4),
        "mean_recall_at_k": round(sum(row["recall_at_k"] for row in scored) / count, 4),
        "mean_reciprocal_rank_at_k": round(sum(row["reciprocal_rank_at_k"] for row in scored) / count, 4),
    }
    result = {
        "system_version": SYSTEM_VERSION, "mode": "bm25", "top_k": args.top_k,
        "protocol": "retrieval within the labeled positive and negative passages supplied for each query",
        "source": "https://github.com/chen700564/RGB/blob/master/data/zh_refine.json",
        "paper": "https://doi.org/10.1609/AAAI.V38I16.29728",
        "license": "CC BY-NC-SA 4.0", "dataset_sha256": hashlib.sha256(raw).hexdigest(),
        "summary": summary, "details": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Results saved to: {args.output}")


if __name__ == "__main__":
    main()
