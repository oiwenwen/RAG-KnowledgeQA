import json
from unittest.mock import Mock

import pytest

from evaluation import embedding_cache, run_rgb_retrieval as rgb
from evaluation.run_evaluation import ENTERPRISE, ROOT, evaluate, prepare_demo, question_data, validate_labels
from rag_system.retrieval import RetrievalEngine


def test_enterprise_corpus_and_annotations():
    _, engine = prepare_demo(None, expanded=True)
    assert len({r["filename"] for r in engine.chunks}) == 56
    assert len(engine.chunks) > 56
    all_questions = []
    for name in ("dev", "heldout", "challenge"):
        rows = [json.loads(line) for line in (ENTERPRISE / f"{name}.jsonl").read_text("utf8").splitlines()]
        assert len(rows) == (12 if name == "challenge" else 30)
        assert sum(q["category"] == "cross_file" for q in rows) == 12
        assert sum(q["type"] == "unanswerable" for q in rows) == (0 if name == "challenge" else 6)
        all_questions.extend(rows)
    original = (ROOT / "evaluation" / "questions.jsonl").read_text("utf8")
    all_questions.extend(json.loads(line) for line in original.splitlines())
    assert len({q["question"] for q in all_questions}) == 127
    combined = [json.loads(line) for line in question_data("all", None).splitlines()]
    assert {q["id"]: q for q in all_questions} == {q["id"]: q for q in combined}
    assert len(combined) == 127
    verification = [json.loads(line) for line in (ENTERPRISE / "verification.jsonl").read_text("utf8").splitlines()]
    assert len(verification) == 10
    assert len({r["question"] for r in combined + verification}) == 137
    validate_labels(combined + verification, engine.chunks)
    validate_labels(all_questions, engine.chunks)
    with pytest.raises(ValueError, match="标注原文"):
        validate_labels(all_questions, [])
    with pytest.raises(ValueError, match="跨文件"):
        validate_labels([dict(all_questions[0], category="cross_file")], engine.chunks)


def test_metrics_separate_first_hit_partial_coverage_and_no_answer():
    chunks = [{"filename": "A", "content": "alpha", "ordinal": 0, "page_number": None}]
    questions = [
        {"id": "1", "question": "alpha", "type": "multi",
         "evidence": [{"file": "A", "term": "alpha"}, {"file": "B", "term": "beta"}]},
        {"id": "2", "question": "gamma", "type": "unanswerable", "evidence": []},
    ]
    result = evaluate(questions, RetrievalEngine(chunks), None, ["bm25"], False)
    summary = result["summary"]["bm25"]
    assert summary["answerable_questions"] == 1
    assert summary["hit_at_1"] == 1
    assert summary["evidence_recall_at_k"] == 0.5
    assert summary["all_evidence_hit_rate_at_k"] == 0
    assert result["retrieval_details"]["bm25"][1]["hit_at_1"] is None


def test_cache_deduplicates_preserves_order_and_separates_endpoints(tmp_path, monkeypatch):
    cache = tmp_path / "test.sqlite3"
    provider = Mock()
    provider.embed_documents.return_value = [[1, 0], [0, 1]]
    assert embedding_cache.cached_vectors(["a", "b", "a"], cache, provider=provider) == [[1, 0], [0, 1], [1, 0]]
    assert embedding_cache.cached_vectors(["b", "a"], cache) == [[0, 1], [1, 0]]
    provider.embed_documents.assert_called_once_with(["a", "b"])
    monkeypatch.setenv("DASHSCOPE_BASE_URL", "https://other.example")
    provider.embed_documents.return_value = []
    with pytest.raises(ValueError, match="数量"):
        embedding_cache.cached_vectors(["a"], cache, provider=provider)


def test_rgb_sample_reuses_offline_protocol_and_is_order_independent(monkeypatch):
    records = [{"id": idx, "query": "one", "positive": ["one", "both"], "negative": ["two", "both"]}
               for idx in range(5)]
    monkeypatch.setattr(rgb, "cached_vectors", lambda texts: [[1, 0] if t == "one" else [0, 1] for t in texts])
    results = rgb.compare_sample(records, 3, 2)
    assert results == rgb.compare_sample(list(reversed(records)), 3, 2)
    rest = rgb.compare_sample(records, 2, 2, offset=3)
    assert {r["id"] for r in rest["bm25"]}.isdisjoint(r["id"] for r in results["bm25"])
    assert len(results["bm25"]) == 3
    for row in results["bm25"]:
        assert row == rgb.evaluate_case(records[row["id"]], 2)
    assert rgb.summarize(results["vector"])["hit_rate_at_1"] == 1
    assert rgb.summarize(results["hybrid_rerank"])["conflicting_passages"] == 3
    assert results["clause_coverage"] == results["hybrid_rerank"]
