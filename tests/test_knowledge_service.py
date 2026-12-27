import codecs
import json
from unittest.mock import Mock

import pytest
from docx import Document

from rag_system.database import Database
from rag_system.documents import parse_document
from rag_system.retrieval import RetrievalEngine
from rag_system.service import KnowledgeService, SYSTEM_VERSION
from rag_system.versions import locate_sentence, number_changes


@pytest.fixture
def knowledge(tmp_path):
    database = Database(tmp_path / "knowledge.db")
    database.create_user("reader", "fixture-password", "user")
    user = database.authenticate("reader", "fixture-password")
    provider = Mock()
    provider.embed_documents.side_effect = lambda texts: [[1.0, 0.0] for _ in texts]
    provider.embed_query.return_value = [1.0, 0.0]
    provider.generate.return_value = ("每晚 450 元 [1]。", {})
    return KnowledgeService(provider, database), user


@pytest.mark.parametrize("mode", ["vector", "bm25", "hybrid"])
def test_scope_applies_before_candidate_limit(mode):
    exact, weaker = KnowledgeService._normalize([[1, 0], [0.8, 0.6]])
    chunks = [{"document_id": "out", "content": "hotel hotel hotel", "vector": exact}
              for _ in range(20)]
    chunks.append({"document_id": "in", "content": "hotel policy", "vector": weaker})
    engine = RetrievalEngine(chunks)
    results = engine.retrieve("hotel", [1, 0], mode=mode, top_k=1, rerank=False, document_ids=["in"])
    assert [row["document_id"] for row in results] == ["in"]
    assert not engine.retrieve("hotel", [1, 0], mode=mode, document_ids=[])


def test_selected_versions_survive_replacement_deletion_and_refusal(knowledge, tmp_path):
    service, user = knowledge
    for title, text in [("old", "住宿限额 450 元"), ("new", "住宿限额 500 元"), ("other", "机票规则")]:
        path = tmp_path / f"{title}.md"
        path.write_text(text, encoding="utf-8")
        service.add_document(path, user["id"])
    docs = {row["filename"]: row for row in service.db.documents()}
    old = docs["old.md"]["id"]
    other = docs["other.md"]["id"]
    service.answer("住宿限额？", user, "travel", document_ids=[old, other])
    prompt = service.provider.generate.call_args.args[0]
    assert "450 元" in prompt and "机票规则" in prompt and "500 元" not in prompt
    replacement = tmp_path / "revised.md"
    replacement.write_text("住宿限额 510 元", encoding="utf-8")
    service.replace_document(old, replacement, user["id"])
    assert "510 元" in service.retrieve("住宿", document_ids=[old])[0]["content"]
    service.provider.embed_query.return_value = [-1, 0]
    _, sources, *_ = service.answer("住宿限额？", user, "travel", document_ids=[old])
    assert not sources
    service.delete_document(other)
    with pytest.raises(ValueError, match="已删除"):
        service.answer("住宿限额？", user, "travel", document_ids=[old, other])
    before, after = Database(service.db.path).conversation(user["id"], "travel")
    assert json.loads(before["scope"])[0]["sha256"] == docs["old.md"]["sha256"]
    assert "450 元" in before["snapshot"]
    assert json.loads(after["scope"])[0]["filename"] == "revised.md"


def test_cache_follows_committed_updates_and_preserves_old_citations(knowledge, tmp_path):
    service, user = knowledge
    old = tmp_path / "manual.md"
    old.write_text("其他城市住宿报销每晚不超过 450 元。", encoding="utf-8")
    service.add_document(old, user["id"])
    engine = service.retrieval_engine()
    doc_id = service.db.documents()[0]["id"]
    answer, sources, *_ = service.answer("住宿报销限额？", user, "old")
    old_turn, = service.db.conversation(user["id"], "old")
    assert "450 元" in answer and "450 元" in sources[0]["content"]
    assert service.retrieval_engine() is engine
    assert service.retrieval_engine().vectors is engine.vectors

    writer = KnowledgeService(service.provider, Database(service.db.path))
    updated = tmp_path / "manual-v2.md"
    updated.write_text("其他城市住宿报销每晚不超过 500 元。", encoding="utf-8")
    writer.replace_document(doc_id, updated, user["id"])
    assert "500 元" in service.search_documents("住宿报销", doc_id)[0]["content"]
    assert service.retrieval_engine() is not engine
    assert service.db.conversation(user["id"], "old") == [old_turn]
    assert service.db.knowledge_releases()[0]["system_version"] == SYSTEM_VERSION
    saved = json.loads(old_turn["snapshot"])[0]
    assert saved["document_id"] == doc_id
    assert service.db.previous_document_id(saved["sha256"]) == doc_id
    latest = service.db.documents()[0]
    texts = service.db.document_text(doc_id, latest["sha256"])
    current, _ = locate_sentence(saved["content"], texts)
    assert number_changes(saved["content"], current) == [("450", "500")]
    assert not service.db.document_text(doc_id, saved["sha256"])

    writer.delete_document(doc_id)
    assert service.search_documents("住宿报销") == []
    assert service.db.conversation(user["id"], "old") == [old_turn]


def test_exact_code_snapshot_keeps_cosine_separate_from_rank(knowledge, tmp_path):
    service, user = knowledge
    card = tmp_path / "model.md"
    card.write_text("ZR-802 充电需 4 小时。", encoding="utf-8")
    service.add_document(card, user["id"])
    service.provider.generate.return_value = ("充电需 4 小时 [1]。", {})
    service.answer("zr802 充电多久？", user, "device")
    turn, = service.db.conversation(user["id"], "device")
    item, = json.loads(turn["snapshot"])
    assert item["matched_codes"] == ["ZR802"]
    assert item["cosine_score"] == 1
    assert item["rerank_score"] > item["cosine_score"]
    service.provider.embed_query.assert_called_once()


def test_clause_supplement_survives_in_cited_snapshot(knowledge, tmp_path, monkeypatch):
    from dataclasses import replace
    from rag_system.config import settings

    monkeypatch.setattr("rag_system.service.settings", replace(
        settings, top_k=2, hybrid_reranker="coverage", similarity_threshold=0.32))
    service, user = knowledge
    vectors = {"alpha": [1, 0], "beta": [0.98, 0.2], "gamma": [0.6, 0.8]}
    service.provider.embed_documents.side_effect = lambda texts: [vectors[t.strip()] for t in texts]
    for name in vectors:
        path = tmp_path / f"{name}.md"
        path.write_text(name, encoding="utf-8")
        service.add_document(path, user["id"])
    service.provider.embed_documents.side_effect = None
    service.provider.embed_documents.return_value = [[1, 0], [1, 0], [0, 1]]
    service.provider.generate.return_value = ("alpha [1]。gamma [2]。", {})
    service.answer("如何操作设备？换机谁来审批？", user, "parts")
    turn, = service.db.conversation(user["id"], "parts")
    first, second = json.loads(turn["snapshot"])
    assert first["filename"] == "alpha.md" and first["supplement_for_clause"] is None
    assert second["filename"] == "gamma.md" and second["supplement_for_clause"] == 2
    assert second["citation"] == 2


def test_preview_is_local_and_bound_to_both_versions(knowledge, tmp_path):
    service, user = knowledge
    original = tmp_path / "original.md"
    original.write_text("住宿规定。其他城市每晚 450 元。", encoding="utf-8")
    service.add_document(original, user["id"])
    doc_id = service.db.documents()[0]["id"]
    updated = tmp_path / "new.md"
    updated.write_text("住宿规定。其他城市每晚 500 元。", encoding="utf-8")
    files = set(service.uploads_dir.iterdir())
    preview, diff = service.preview_replacement(doc_id, updated)
    assert diff == {"added": 1, "removed": 1, "examples": [("其他城市每晚 450 元。", "其他城市每晚 500 元。")]}
    assert not service.db.knowledge_releases()
    assert set(service.uploads_dir.iterdir()) == files
    changed = "住宿规定。其他城市每晚 520 元。"
    updated.write_text(changed, encoding="utf-8")
    with pytest.raises(ValueError, match="预览后资料已变化"):
        service.replace_document(doc_id, updated, user["id"], preview=preview)
    assert service.provider.embed_documents.call_count == 1
    assert set(service.uploads_dir.iterdir()) == files
    service.replace_document(doc_id, updated, user["id"])
    updated.write_text("住宿规定。其他城市每晚 500 元。", encoding="utf-8")
    with pytest.raises(ValueError, match="预览后资料已变化"):
        service.replace_document(doc_id, updated, user["id"], preview=preview)
    assert service.db.all_chunks()[0]["content"] == changed


def test_duplicate_replacement_keeps_local_diff_and_skips_embedding(knowledge, tmp_path):
    service, user = knowledge
    original = tmp_path / "original.md"
    original.write_text("上限 450 元。", encoding="utf-8")
    service.add_document(original, user["id"])
    doc_id = service.db.documents()[0]["id"]
    existing = tmp_path / "already-published.md"
    existing.write_text("上限 500 元。", encoding="utf-8")
    service.add_document(existing, user["id"])
    candidate = tmp_path / "renamed.md"
    candidate.write_bytes(existing.read_bytes())
    engine = service.retrieval_engine()
    files = set(service.uploads_dir.iterdir())
    service.provider.embed_documents.reset_mock()
    preview, diff = service.preview_replacement(doc_id, candidate)
    for state in (None, preview):
        with pytest.raises(ValueError, match="已作为其他文档入库"):
            service.replace_document(doc_id, candidate, user["id"], preview=state)
    service.provider.embed_documents.assert_not_called()
    assert diff["examples"] == [("上限 450 元。", "上限 500 元。")]
    assert preview["duplicate_filename"] == existing.name
    assert service.retrieval_engine() is engine
    assert set(service.uploads_dir.iterdir()) == files
    assert not service.db.knowledge_releases()


def test_duplicate_rechecked_after_preview_and_during_embedding(knowledge, tmp_path):
    service, user = knowledge
    original = tmp_path / "current.md"
    original.write_text("现行条款。", encoding="utf-8")
    service.add_document(original, user["id"])
    doc_id = service.db.documents()[0]["id"]
    candidate = tmp_path / "candidate.md"
    candidate.write_text("待发布条款。", encoding="utf-8")
    preview, _ = service.preview_replacement(doc_id, candidate)
    assert preview["duplicate_filename"] is None

    writer = KnowledgeService(Mock(), Database(service.db.path))
    writer.provider.embed_documents.return_value = [[1.0, 0.0]]

    def publish_during_embedding(texts):
        writer.add_document(candidate, user["id"])
        return [[1.0, 0.0] for _ in texts]

    service.provider.embed_documents.reset_mock()
    service.provider.embed_documents.side_effect = publish_during_embedding
    # First attempt collides during embedding. On retry the preview is stale.
    for _ in range(2):
        with pytest.raises(ValueError, match="已作为其他文档入库"):
            service.replace_document(doc_id, candidate, user["id"], preview=preview)
    service.provider.embed_documents.assert_called_once()
    assert len(list(service.uploads_dir.iterdir())) == 2
    assert not service.db.knowledge_releases()
    assert {doc["id"]: doc["filename"] for doc in service.db.documents()}[doc_id] == original.name


def test_version_alignment_avoids_ambiguous_or_rewritten_terms():
    old = "其他城市每晚 450 元。"
    candidates = [{"content": "其他城市每晚 500 元。其他城市每晚 550 元。", "page_number": 2}]
    assert locate_sentence(old, candidates) is None
    assert locate_sentence(old, [{"content": "一线城市每晚 600 元。", "page_number": 1}]) is None
    assert number_changes("上限 600 元，其他 450 元。", "上限 600 元，其他 500 元。") == [("450", "500")]


def test_existing_index_migrates_and_keyword_search_works_without_api(knowledge, tmp_path, monkeypatch):
    service, user = knowledge
    for title, text in [("leave.md", "试用期可以申请年假。"), ("product.md", "Quartz license requires a subscription.")]:
        document = tmp_path / title
        document.write_text(text, encoding="utf-8")
        service.add_document(document, user["id"])
    with service.db.connect() as connection:
        connection.execute("DROP TABLE knowledge_index_state")

    offline = KnowledgeService(database=Database(service.db.path))
    monkeypatch.setattr("rag_system.service.DashScopeProvider", Mock(side_effect=AssertionError("API used")))
    lookup = {row["filename"]: row["id"] for row in offline.db.documents()}
    assert [row["filename"] for row in offline.search_documents("年假")] == ["leave.md"]
    assert offline.search_documents("年假", lookup["product.md"]) == []
    assert offline.search_documents("absentword") == []
    assert offline.retrieve("quartz", mode="bm25", rerank=False)[0]["filename"] == "product.md"


def test_bad_embeddings_leave_active_index_and_uploads_unchanged(knowledge, tmp_path):
    service, user = knowledge
    active = tmp_path / "active.md"
    active.write_text("试用期三个月。", encoding="utf-8")
    service.add_document(active, user["id"])
    engine = service.retrieval_engine()
    committed_files = set(service.uploads_dir.iterdir())
    candidate = tmp_path / "different.md"
    candidate.write_text("试用期六个月。", encoding="utf-8")
    for vectors, error in [([], "返回数量"), ([[1.0, 2.0, 3.0]], "维度不同"),
                           ([[float("nan"), 0.0]], "无效或零向量")]:
        service.provider.embed_documents.side_effect = None
        service.provider.embed_documents.return_value = vectors
        with pytest.raises(ValueError, match=error):
            service.add_document(candidate, user["id"])
        assert service.retrieval_engine() is engine
        assert set(service.uploads_dir.iterdir()) == committed_files

    service.provider.embed_query.return_value = [1.0, 2.0, 3.0]
    with pytest.raises(ValueError, match="向量维度不同"):
        service.retrieve("试用期")
    assert "三个月" in service.search_documents("试用期")[0]["content"]


def test_document_formats_preserve_text_and_table_order(tmp_path):
    path = tmp_path / "policy.docx"
    document = Document()
    document.add_paragraph("标准条款见下表。")
    cells = document.add_table(rows=1, cols=3).rows[0].cells
    cells[0].merge(cells[1]).text = "其他城市"
    cells[2].text = "500 元"
    document.add_paragraph("以上为每晚限额。")
    document.save(path)
    assert parse_document(path) == [("标准条款见下表。\n其他城市 | 500 元\n以上为每晚限额。", None)]

    for encoding in ("gb18030", "utf-16", "utf-8-sig"):
        text = tmp_path / "policy.txt"
        text.write_bytes("试用期三个月。\r\n需提交书面申请。".encode(encoding))
        assert parse_document(text) == [("试用期三个月。\n需提交书面申请。", None)]
    text.write_bytes(codecs.BOM_UTF8 + b"\x00\x01")
    with pytest.raises(ValueError, match="无法读取文本编码"):
        parse_document(text)
