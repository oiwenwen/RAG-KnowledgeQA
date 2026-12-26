import codecs
from unittest.mock import Mock

import pytest
from docx import Document

from rag_system.database import Database
from rag_system.documents import parse_document
from rag_system.service import KnowledgeService, SYSTEM_VERSION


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

    writer.delete_document(doc_id)
    assert service.search_documents("住宿报销") == []
    assert service.db.conversation(user["id"], "old") == [old_turn]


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
