from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_system.config import settings
from rag_system.database import Database
from rag_system.documents import parse_document
from rag_system.retrieval import RetrievalEngine
from rag_system.service import ABSTAIN_TEXT, SYSTEM_VERSION, KnowledgeService


MODES = ("vector", "bm25", "hybrid", "hybrid_rerank")


def evidence_coverage(results: list[dict], question: dict) -> tuple[float | None, float | None]:
    evidence = question["evidence"]
    def matches(item, expected):
        return (item["filename"] == expected["file"]
                and "".join(expected["term"].split()) in "".join(item["content"].split()))
    if not evidence:
        return None, None
    ranks = []
    for expected in evidence:
        for rank, item in enumerate(results, 1):
            if matches(item, expected):
                ranks.append(1.0 / rank)
                break
        else:
            ranks.append(0.0)
    return sum(rank > 0 for rank in ranks) / len(ranks), sum(ranks) / len(ranks)


def prepare_demo(directory: str | None) -> tuple[KnowledgeService | None, RetrievalEngine]:
    paths = sorted((ROOT / "demo_data").glob("*.md"))
    if directory is not None:
        service = KnowledgeService(database=Database(Path(directory) / "knowledge.db"))
        service.db.ensure_initial_admin()
        admin, = service.db.users()
        for path in paths:
            service.add_document(path, admin["id"])
        return service, service.retrieval_engine()

    chunks = []
    for path in paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        for ordinal, (content, page_number) in enumerate(parse_document(path)):
            chunks.append({"filename": path.name, "content": content, "sha256": digest,
                           "ordinal": ordinal, "page_number": page_number})
    return None, RetrievalEngine(chunks)


def evaluate_generation(service: KnowledgeService, question: dict) -> dict:
    answer, sources, usage, elapsed = service.answer(question["question"], None, f"eval-{question['id']}", [])
    unanswerable = question["type"] == "unanswerable"
    abstained = ABSTAIN_TEXT in answer
    compact = "".join(answer.lower().split())
    terms_correct = all("".join(term.lower().split()) in compact for term in question["expected_terms"])
    citation_ids = [int(number) for number in re.findall(r"\[(\d+)\]", answer)]
    citation_valid = bool(citation_ids) and all(1 <= number <= len(sources) for number in citation_ids)
    cited = [sources[number - 1] for number in dict.fromkeys(citation_ids)] if citation_valid else []
    coverage, _ = evidence_coverage(cited, question)
    return {
        "id": question["id"], "type": question["type"], "answer": answer,
        "answer_correct_by_terms": abstained if unanswerable else terms_correct,
        "abstention_correct": abstained if unanswerable else None,
        "citation_valid": citation_valid if not unanswerable else None,
        "cited_evidence_recall": coverage,
        "latency_ms": elapsed, "usage": usage,
    }


def evaluate(questions, engine, service, modes, generate) -> dict:
    outputs = {mode: [] for mode in modes}
    generation_results = []
    needs_vector = any(mode != "bm25" for mode in modes)

    for idx, question in enumerate(questions, 1):
        vector = None
        embed_ms = 0.0
        if needs_vector:
            started = time.perf_counter()
            vector = service.provider.embed_query(question["question"])
            embed_ms = (time.perf_counter() - started) * 1000
        for mode in outputs:
            started = time.perf_counter()
            results = engine.retrieve(
                question["question"], vector, mode="hybrid" if mode == "hybrid_rerank" else mode,
                rerank=(mode == "hybrid_rerank"),
                top_k=settings.top_k, threshold=settings.similarity_threshold,
            )
            local_ms = (time.perf_counter() - started) * 1000
            coverage, reciprocal_rank = evidence_coverage(results, question)
            outputs[mode].append({
                "id": question["id"], "type": question["type"],
                "evidence_recall": coverage, "evidence_mrr": reciprocal_rank,
                "all_evidence_hit": coverage == 1.0 if coverage is not None else None,
                "latency_ms": round(local_ms + (0.0 if mode == "bm25" else embed_ms), 3),
                "local_retrieval_ms": round(local_ms, 3),
                "retrieved": [{key: row[key] for key in ("filename", "ordinal", "page_number")} for row in results],
            })
        if generate:
            generation_results.append(evaluate_generation(service, question))
        print(f"[{idx:02d}/{len(questions)}] {question['id']} complete", flush=True)

    def average(records, field):
        values = [r[field] for r in records if r[field] is not None]
        return round(sum(values) / len(values), 4) if values else None

    summary = {
        mode: {
            "evidence_recall_at_k": average(rows, "evidence_recall"),
            "evidence_mrr": average(rows, "evidence_mrr"),
            "all_evidence_hit_rate_at_k": average(rows, "all_evidence_hit"),
            "mean_latency_ms": average(rows, "latency_ms"),
            "mean_local_retrieval_ms": average(rows, "local_retrieval_ms"),
            "answerable_questions": sum(r["evidence_recall"] is not None for r in rows),
        }
        for mode, rows in outputs.items()
    }
    result = {"summary": summary, "retrieval_details": outputs}
    if generate:
        answerable = [r for r in generation_results if r["type"] != "unanswerable"]
        unanswerable = [r for r in generation_results if r["type"] == "unanswerable"]
        result["generation_summary"] = {
            "answer_term_accuracy": average(answerable, "answer_correct_by_terms"),
            "citation_valid_rate": average(answerable, "citation_valid"),
            "cited_evidence_recall": average(answerable, "cited_evidence_recall"),
            "abstention_accuracy": average(unanswerable, "abstention_correct"),
            "details": generation_results,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the reproducible RAG evaluation set")
    parser.add_argument("--questions", type=Path, default=ROOT / "evaluation" / "questions.jsonl")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--demo-corpus", action="store_true", help="use the bundled, isolated demo documents")
    parser.add_argument("--generate", action="store_true", help="also call the generation API for all questions")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "evaluation_results.json")
    args = parser.parse_args()

    questions_data = args.questions.read_bytes()
    questions = [json.loads(line) for line in questions_data.decode("utf-8-sig").splitlines() if line.strip()]
    if not questions:
        raise SystemExit("The evaluation set is empty.")
    needs_provider = args.generate or any(mode != "bm25" for mode in args.modes)
    directory_context = TemporaryDirectory(prefix="rag-evaluation-") if args.demo_corpus and needs_provider else nullcontext()
    with directory_context as directory:
        started = time.perf_counter()
        if args.demo_corpus:
            service, engine = prepare_demo(directory)
        else:
            service = KnowledgeService()
            engine = service.retrieval_engine()
        if not engine.chunks:
            raise SystemExit("Knowledge base is empty. Import documents or add --demo-corpus.")
        corpus_ms = (time.perf_counter() - started) * 1000
        index_ms = None
        dimension = None
        if needs_provider:
            started = time.perf_counter()
            dimension = engine.vectors[1].d
            index_ms = (time.perf_counter() - started) * 1000

        result = evaluate(questions, engine, service, args.modes, args.generate)
        if args.generate and not args.demo_corpus and service.retrieval_engine() is not engine:
            raise SystemExit("The knowledge base changed during evaluation. Re-run with a fixed corpus.")
        documents = sorted({(row["filename"], row["sha256"]) for row in engine.chunks})
        result["configuration"] = {
            "system_version": SYSTEM_VERSION,
            "questions_sha256": hashlib.sha256(questions_data).hexdigest(),
            "question_count": len(questions), "corpus": "demo" if args.demo_corpus else "workspace",
            "documents": [{"filename": name, "sha256": digest} for name, digest in documents],
            "chunk_count": len(engine.chunks), "top_k": settings.top_k,
            "similarity_threshold": settings.similarity_threshold,
            "embedding_model_config": settings.embedding_model if needs_provider else None,
            "embedding_dimension": dimension,
            "generation_model": settings.generation_model if args.generate else None,
            "chunk_size": settings.chunk_size if args.demo_corpus else None,
            "chunk_overlap": settings.chunk_overlap if args.demo_corpus else None,
            "corpus_setup_ms": round(corpus_ms, 3),
            "vector_index_build_ms": round(index_ms, 3) if index_ms is not None else None,
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    print(f"Results saved to: {args.output}")


if __name__ == "__main__":
    main()

