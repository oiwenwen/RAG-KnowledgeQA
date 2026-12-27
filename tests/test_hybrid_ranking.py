import pytest

from rag_system.retrieval import RetrievalEngine, identifiers, relative_scores
from rag_system.service import KnowledgeService


def index(phrases, vectors):
    encoded = KnowledgeService._normalize(vectors)
    return RetrievalEngine([
        {"document_id": str(i), "content": text, "vector": value}
        for i, (text, value) in enumerate(zip(phrases, encoded, strict=True))
    ])


def test_cosine_counterexample_and_rollback():
    engine = index(["unrelated", "another", "ABC914"], [[1, 0], [0.9, 0.4], [0.6, 0.8]])
    for options, expected in [
        ({"mode": "vector", "rerank": False}, "unrelated"),
        ({"mode": "bm25", "rerank": False}, "ABC914"),
        ({"rerank": False}, "ABC914"),
        ({"reranker": "cosine"}, "unrelated"),
        ({}, "ABC914"),
    ]:
        hit, = engine.retrieve("ABC914", [1, 0], top_k=1, threshold=0.32, **options)
        assert hit["content"] == expected
    assert hit["cosine_score"] == pytest.approx(0.6)
    assert hit["rerank_score"] > 1
    assert hit["matched_codes"] == ["ABC914"]
    assert all("matched_codes" not in doc for doc in engine.chunks)


def test_distinct_code_suffixes_and_multiple_ids():
    assert identifiers("PD710 与 pd 710 c。PD-710C，LP 402 报 E271") == ["PD710", "PD710C", "LP402", "E271"]
    assert not identifiers("500 元，30 天，6 小时，2026 年")
    engine = index(["PD710C", "PD710", "PD711"], [[1, 0]] * 3)
    hit = engine.retrieve("pd-710", [1, 0])[0]
    assert hit["content"] == "PD710"
    assert hit["matched_codes"] == ["PD710"]


def test_code_recall_outside_vector_pool_and_semantic_floor():
    # The text of the identifier is split differently, so the ordinary tokens do not overlap.
    engine = index(["other"] * 8 + ["AB-999"], [[1, 0]] * 8 + [[0.8, 0.6]])
    winner, = engine.retrieve("ab999", [1, 0], top_k=1)
    assert winner["content"] == "AB-999"
    assert engine.retrieve("ab999", [1, 0], top_k=1, threshold=0.9)[0]["content"] == "other"
    assert not engine.retrieve("ab999", [1, 0], document_ids=["8"], threshold=0.9)
    assert not engine.retrieve("ab999", [1, 0], document_ids=[])


def test_supplementary_candidates_obey_document_scope():
    engine = index(["隐藏资料 AB-999 故障报修联系电话", "公开资料 操作说明"], [[1, 0], [0.8, 0.6]])
    rows = engine.retrieve("AB999 怎么办？故障报修联系电话是多少？", [1, 0], document_ids=["1"])
    assert [row["document_id"] for row in rows] == ["1"]
    assert "matched_codes" not in rows[0]


def test_common_keywords_are_discounted_only_for_full_query():
    scores = {0: 10, 1: 9, 2: 9, 3: 8, 4: 8, 5: 7, 6: -1}
    assert relative_scores(scores, discount_common=True) == {0: 0.2, 1: 0.1, 2: 0.1}
    assert relative_scores(scores)[0] == 1
    assert relative_scores({0: -1, 1: 0}) == {}


def test_two_clauses_restore_lexical_leader_only_with_agreement(monkeypatch):
    engine = index(["a", "b", "c", "d", "e", "f"], [[1, 0]] * 6)
    combined = "设备怎么开机？要找谁维修？"
    scores = {
        combined: [(0, 10), (1, 9), (2, 9), (3, 8), (4, 8)],
        "设备怎么开机": [(1, 10)],
        "要找谁维修": [(0, 10)],
    }
    monkeypatch.setattr(engine.keyword, "search", lambda q, limit, allowed: scores[q])
    first = engine.retrieve(combined, [1, 0])[0]
    assert first["lexical_score"] == 1.0
    assert first["clause_score"] == 1.0
    scores["要找谁维修"] = [(2, 10)]
    rows = engine.retrieve(combined, [1, 0], top_k=6)
    assert next(r for r in rows if r["document_id"] == "0")["lexical_score"] == pytest.approx(0.2)


def test_clause_supplement_respects_scope_floor_and_first_result():
    engine = index(["alpha", "beta", "gamma", "delta"], [[1, 0], [0.98, 0.2], [0.6, 0.8], [0.25, 0.96]])
    question = "操作步骤有哪些？后续谁来审批？"
    options = dict(top_k=2, threshold=0.32, clause_vectors=[[1, 0], [0, 1]])
    original = engine.retrieve(question, [1, 0], reranker="balanced", **options)
    improved = engine.retrieve(question, [1, 0], reranker="coverage", **options)
    assert [r["content"] for r in original] == ["alpha", "beta"]
    assert improved[0] == original[0]
    assert improved[1]["content"] == "gamma" and improved[1]["supplement_for_clause"] == 2
    assert engine.retrieve(question, [1, 0], reranker="coverage", document_ids=["0", "1", "3"],
                           **options) == original
    assert all("supplement_for_clause" not in r for r in engine.chunks)


def test_lexical_confirmation_protects_an_already_covered_clause():
    engine = index(["alpha XYZ123", "parking garage", "gamma", "delta", "epsilon"],
                   [[1, 0], [0.92, 0.39], [0.6, 0.8], [0, 1], [0, 1]])
    # The last eligible passage is stronger in isolation, but the second passage
    # already matches both the full question and the parking clause.
    rows = engine.retrieve("XYZ123办理流程有哪些？parking garage?", [1, 0], reranker="coverage",
                           clause_vectors=[[1, 0], [0, 1]], top_k=2)
    assert [r["content"] for r in rows] == ["alpha XYZ123", "parking garage"]
    assert not any("supplement_for_clause" in r for r in rows)


def test_near_tie_does_not_displace_existing_evidence():
    engine = index(["alpha", "beta", "gamma"], [[1, 0], [0.8, 0.6], [0.79, 0.61]])
    rows = engine.retrieve("设备保修多久？哪些情况除外？", [1, 0], reranker="coverage",
                           clause_vectors=[[1, 0], [0, 1]], top_k=2)
    assert [r["content"] for r in rows] == ["alpha", "beta"]


def test_clause_batching_and_fallback(tmp_path, monkeypatch):
    from dataclasses import replace
    from unittest.mock import Mock

    from rag_system.config import settings
    from rag_system.database import Database

    monkeypatch.setattr("rag_system.service.settings", replace(settings, hybrid_reranker="coverage",
                                                              similarity_threshold=0.32))
    engine = index(["alpha", "beta", "gamma"], [[1, 0], [0.98, 0.2], [0.6, 0.8]])
    provider = Mock()
    provider.embed_documents.return_value = [[1, 0], [1, 0], [0, 1]]
    provider.embed_query.return_value = [1, 0]
    service = KnowledgeService(provider, Database(tmp_path / "knowledge.db"))
    monkeypatch.setattr(service, "retrieval_engine", lambda: engine)
    text = "如何操作设备？换机谁来审批？"
    assert service.retrieve(text, top_k=2)[1]["content"] == "gamma"
    provider.embed_documents.assert_called_once_with([text, "如何操作设备", "换机谁来审批"])
    provider.embed_query.assert_not_called()
    assert service.retrieve(text, top_k=2, document_ids=["0", "1"])[1]["content"] == "beta"
    assert service.retrieve("单个问题", top_k=2)[1]["content"] == "beta"
    assert service.retrieve(text, top_k=1)[0]["content"] == "alpha"
    assert provider.embed_documents.call_count == 1
    assert len(engine.coverage_queries("问题一号？问题二号；问题三号！问题四号。问题五号？", 2)) == 4
    for invalid in [[], [[1, 0], [1, 0], [0, 0]], [[1, 0], [1], [0, 1]]]:
        provider.embed_documents.return_value = invalid
        assert service.retrieve(text, top_k=2)[1]["content"] == "beta"
    provider.embed_documents.side_effect = RuntimeError("provider unavailable")
    assert service.retrieve(text, top_k=2)[1]["content"] == "beta"
    provider.embed_query.side_effect = RuntimeError("无法连接")
    with pytest.raises(RuntimeError, match="无法连接"):
        service.retrieve(text, top_k=2)
