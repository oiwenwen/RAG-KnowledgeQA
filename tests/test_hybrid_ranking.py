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
