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
from evaluation.embedding_cache import cached_vectors


RERANKERS = {"legacy_cosine": "cosine", "hybrid_rerank": "balanced", "clause_coverage": "coverage"}
MODES = ("vector", "bm25", "hybrid", *RERANKERS)
ENTERPRISE = ROOT / "evaluation" / "enterprise"
QUESTION_SETS = {
    "original": ROOT / "evaluation" / "questions.jsonl",
    "dev": ENTERPRISE / "dev.jsonl",
    "heldout": ENTERPRISE / "heldout.jsonl",
    "challenge": ENTERPRISE / "challenge.jsonl",
}


def question_data(split: str | None, custom_path: Path | None) -> bytes:
    if split == "all":
        return b"\n".join(path.read_bytes().removeprefix(b"\xef\xbb\xbf").rstrip()
                          for path in QUESTION_SETS.values())
    return (custom_path or QUESTION_SETS[split or "original"]).read_bytes()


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


def prepare_demo(directory: str | None, *, expanded=False) -> tuple[KnowledgeService | None, RetrievalEngine]:
    paths = sorted((ROOT / "demo_data").glob("*.md"))
    if expanded:
        paths.extend(sorted((ENTERPRISE / "documents").glob("*.md")))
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


def validate_labels(questions, chunks):
    ids = set()
    for item in questions:
        if item["id"] in ids or not item["question"].strip():
            raise ValueError(f"重复编号或空问题 {item['id']}")
        ids.add(item["id"])
        missing = item["type"] == "unanswerable"
        if missing != (not item["evidence"]) or missing != (not item["expected_terms"]):
            raise ValueError(f"题型与标注不一致 {item['id']}")
        if item.get("category") == "cross_file" and len({e["file"] for e in item["evidence"]}) < 2:
            raise ValueError(f"跨文件题至少需要两个文件 {item['id']}")
        if not missing and (any(not e["term"].strip() for e in item["evidence"])
                            or evidence_coverage(chunks, item)[0] != 1.0):
            raise ValueError(f"标注原文在当前切分结果中不完整 {item['id']}")


def retrieve_mode(engine, question, vector, mode, top_k, clause_vectors=None):
    rerank = mode in RERANKERS
    return engine.retrieve(
        question, vector, mode="hybrid" if rerank else mode,
        rerank=rerank, top_k=top_k, threshold=settings.similarity_threshold,
        reranker=RERANKERS.get(mode, "balanced"), clause_vectors=clause_vectors,
    )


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
        "cited_all_evidence": coverage == 1.0 if coverage is not None else None,
        "cited_sources": [{"number": number, "filename": sources[number - 1]["filename"],
                           "ordinal": sources[number - 1]["ordinal"]}
                          for number in dict.fromkeys(citation_ids)] if citation_valid else [],
        "latency_ms": elapsed, "usage": usage,
    }


def retrieval_summary(rows):
    scored = [r for r in rows if r["evidence_recall"] is not None]
    return {
        "hit_at_1": average(scored, "hit_at_1"),
        "evidence_recall_at_k": average(scored, "evidence_recall"),
        "evidence_mrr": average(scored, "evidence_mrr"),
        "all_evidence_hit_rate_at_k": average(scored, "all_evidence_hit"),
        "mean_latency_ms": average(rows, "latency_ms"),
        "mean_local_retrieval_ms": average(rows, "local_retrieval_ms"),
        "answerable_questions": len(scored),
    }


def average(records, field):
    values = [r[field] for r in records if r[field] is not None]
    return round(sum(values) / len(values), 4) if values else None


def evaluate(questions, engine, service, modes, generate, query_vectors=None) -> dict:
    outputs = {mode: [] for mode in modes}
    generation_results = []
    needs_vector = any(mode != "bm25" for mode in modes)

    for idx, question in enumerate(questions, 1):
        text = question["question"]
        parts = engine.coverage_queries(text, settings.top_k) if "clause_coverage" in modes else []
        vector = None
        clause_vectors = []
        embed_ms = 0.0
        if query_vectors is not None:
            vector = query_vectors[text]
            clause_vectors = [query_vectors[part] for part in parts]
        elif needs_vector:
            started = time.perf_counter()
            if parts:
                vector, *clause_vectors = service.provider.embed_documents([text, *parts])
                if len(clause_vectors) != len(parts):
                    raise ValueError("分句向量返回数量不符")
            else:
                vector = service.provider.embed_query(text)
            embed_ms = (time.perf_counter() - started) * 1000
        for mode in outputs:
            started = time.perf_counter()
            results = retrieve_mode(engine, text, vector, mode, settings.top_k, clause_vectors)
            local_ms = (time.perf_counter() - started) * 1000
            coverage, reciprocal_rank = evidence_coverage(results, question)
            first, _ = evidence_coverage(results[:1], question)
            cached = query_vectors is not None and mode != "bm25"
            outputs[mode].append({
                "id": question["id"], "type": question["type"],
                "category": question.get("category", question["type"]),
                "clause_count": len(parts) if mode == "clause_coverage" else 0,
                "hit_at_1": first > 0 if first is not None else None,
                "evidence_recall": coverage, "evidence_mrr": reciprocal_rank,
                "all_evidence_hit": coverage == 1.0 if coverage is not None else None,
                "latency_ms": None if cached else round(local_ms + (0.0 if mode == "bm25" else embed_ms), 3),
                "local_retrieval_ms": round(local_ms, 3),
                "retrieved": [{key: row[key] for key in (
                    "filename", "ordinal", "page_number", "cosine_score", "lexical_score",
                    "matched_codes", "code_score", "clause_score", "rerank_score", "supplement_for_clause",
                ) if key in row} for row in results],
            })
        if generate:
            generation_results.append(evaluate_generation(service, question))
        print(f"[{idx:02d}/{len(questions)}] {question['id']} complete", flush=True)

    summary = {mode: retrieval_summary(rows) for mode, rows in outputs.items()}
    result = {"summary": summary, "retrieval_details": outputs}
    result["by_category"] = {
        mode: {category: retrieval_summary([r for r in rows if r["category"] == category])
               for category in sorted({r["category"] for r in rows})}
        for mode, rows in outputs.items()
    }
    if generate:
        answerable = [r for r in generation_results if r["type"] != "unanswerable"]
        unanswerable = [r for r in generation_results if r["type"] == "unanswerable"]
        result["generation_summary"] = {
            "mode": next(k for k, v in RERANKERS.items() if v == settings.hybrid_reranker),
            "answer_term_accuracy": average(answerable, "answer_correct_by_terms"),
            "citation_valid_rate": average(answerable, "citation_valid"),
            "cited_evidence_recall": average(answerable, "cited_evidence_recall"),
            "cited_all_evidence_rate": average(answerable, "cited_all_evidence"),
            "mean_answer_ms": average(generation_results, "latency_ms"),
            "abstention_accuracy": average(unanswerable, "abstention_correct"),
            "details": generation_results,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the reproducible RAG evaluation set")
    parser.add_argument("--questions", type=Path)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    corpus = parser.add_mutually_exclusive_group()
    corpus.add_argument("--demo-corpus", action="store_true", help="use the bundled, isolated demo documents")
    corpus.add_argument("--expanded-corpus", action="store_true",
                        help="use expanded documents with an explicit --questions file")
    corpus.add_argument("--enterprise", choices=(*QUESTION_SETS, "all"),
                        help="use expanded documents with one question set or all 127 questions")
    parser.add_argument("--cache-embeddings", action="store_true",
                        help="reuse batched vectors locally for bundled retrieval comparisons only")
    parser.add_argument("--generate", action="store_true", help="also call the generation API for all questions")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "evaluation_results.json")
    args = parser.parse_args()

    bundled = bool(args.demo_corpus or args.enterprise or args.expanded_corpus)
    if args.expanded_corpus and not args.questions:
        parser.error("--expanded-corpus requires --questions")
    if args.enterprise and args.questions:
        parser.error("--enterprise selects a fixed set of questions")
    if args.cache_embeddings and (not bundled or args.questions or args.generate):
        parser.error("--cache-embeddings is only for built-in retrieval sets without --generate")
    questions_data = question_data(args.enterprise, args.questions)
    questions = [json.loads(line) for line in questions_data.decode("utf-8-sig").splitlines() if line.strip()]
    if not questions:
        raise SystemExit("The evaluation set is empty.")
    needs_provider = args.generate or any(mode != "bm25" for mode in args.modes)
    live = bundled and needs_provider and not args.cache_embeddings
    directory_context = TemporaryDirectory(prefix="rag-evaluation-") if live else nullcontext()
    with directory_context as directory:
        started = time.perf_counter()
        query_vectors = None
        if bundled:
            service, engine = prepare_demo(directory, expanded=not args.demo_corpus)
            if not args.questions or args.expanded_corpus:
                validate_labels(questions, engine.chunks)
            if args.cache_embeddings and needs_provider:
                texts = [row["content"] for row in engine.chunks] + [q["question"] for q in questions]
                if "clause_coverage" in args.modes:
                    texts.extend(part for q in questions for part in engine.coverage_queries(q["question"], settings.top_k))
                vectors = cached_vectors(texts)
                for row, value in zip(engine.chunks, KnowledgeService._normalize(vectors[:len(engine.chunks)])):
                    row["vector"] = value
                query_vectors = dict(zip(texts[len(engine.chunks):], vectors[len(engine.chunks):]))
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

        result = evaluate(questions, engine, service, args.modes, args.generate, query_vectors)
        if args.generate and not bundled and service.retrieval_engine() is not engine:
            raise SystemExit("The knowledge base changed during evaluation. Re-run with a fixed corpus.")
        documents = sorted({(row["filename"], row["sha256"]) for row in engine.chunks})
        result["configuration"] = {
            "system_version": SYSTEM_VERSION,
            "questions_sha256": hashlib.sha256(questions_data).hexdigest(),
            "question_count": len(questions), "corpus": "demo" if args.demo_corpus else "enterprise" if bundled else "workspace",
            "split": args.enterprise, "cached_embeddings": query_vectors is not None,
            "documents": [{"filename": name, "sha256": digest} for name, digest in documents],
            "chunk_count": len(engine.chunks), "top_k": settings.top_k,
            "similarity_threshold": settings.similarity_threshold,
            "embedding_model_config": settings.embedding_model if needs_provider else None,
            "embedding_dimension": dimension,
            "generation_model": settings.generation_model if args.generate else None,
            "chunk_size": settings.chunk_size if bundled else None,
            "chunk_overlap": settings.chunk_overlap if bundled else None,
            "corpus_setup_ms": round(corpus_ms, 3),
            "vector_index_build_ms": round(index_ms, 3) if index_ms is not None else None,
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    print(f"Results saved to: {args.output}")


if __name__ == "__main__":
    main()

