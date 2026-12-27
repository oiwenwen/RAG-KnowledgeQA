from unittest.mock import Mock
from zipfile import ZipFile

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from rag_system.database import Database
from rag_system.documents import document_pages, parse_document
from rag_system.service import KnowledgeService


@pytest.mark.parametrize("name,expected", [
    ("broken.docx", "无法解析 DOCX"),
    ("renamed.docx", "无法解析 DOCX"),
    ("broken.pdf", "无法解析 PDF"),
    ("locked.pdf", "PDF 需要密码"),
])
def test_file_errors_are_actionable_before_embedding(tmp_path, name, expected):
    provider = Mock()
    provider.embed_documents.return_value = [[1.0, 0.0]]
    db = Database(tmp_path / "knowledge.db")
    db.ensure_initial_admin()
    admin = db.users()[0]["id"]
    service = KnowledgeService(provider, db)
    original = tmp_path / "working.txt"
    original.write_text("有效的原文。", encoding="utf-8")
    service.add_document(original, admin)
    provider.embed_documents.reset_mock()
    document, = db.documents()
    files = set(service.uploads_dir.iterdir())
    source = tmp_path / name
    if name == "locked.pdf":
        writer = PdfWriter()
        writer.add_blank_page(width=300, height=300)
        writer.encrypt("test-fixture-only")
        writer.write(str(source))
    elif name == "renamed.docx":
        with ZipFile(source, "w") as archive:
            archive.writestr("notes.txt", "not a DOCX")
    else:
        source.write_bytes(b"broken")

    for operation in (
        lambda: service.add_document(source, admin),
        lambda: service.preview_replacement(document["id"], source),
        lambda: service.replace_document(document["id"], source, admin),
    ):
        with pytest.raises(ValueError, match=expected) as failure:
            operation()
        assert str(tmp_path) not in str(failure.value)
        assert set(service.uploads_dir.iterdir()) == files
    provider.embed_documents.assert_not_called()
    assert db.documents() == [document]
    assert db.knowledge_releases() == []


def test_unreadable_file_does_not_expose_local_path(tmp_path):
    with pytest.raises(ValueError, match="无法读取文件") as failure:
        document_pages(tmp_path / "missing.pdf")
    assert str(tmp_path) not in str(failure.value)


def test_pdf_skips_blank_page_without_losing_page_number(tmp_path):
    path = tmp_path / "manual.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=300, height=300)
    writer.write(str(path))
    with pytest.raises(ValueError, match="OCR"):
        parse_document(path)
    page = writer.add_blank_page(width=300, height=300)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page["/Resources"][NameObject("/Font")] = DictionaryObject({NameObject("/F1"): font})
    content = DecodedStreamObject()
    content.set_data(b"BT /F1 12 Tf 20 200 Td (Device Manual) Tj ET")
    page.replace_contents(content)
    writer.write(str(path))
    assert parse_document(path) == [("Device Manual", 2)]
