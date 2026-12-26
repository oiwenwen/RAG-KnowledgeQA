from __future__ import annotations

from pathlib import Path
import re

from docx import Document as WordDocument
from docx.table import Table
from pypdf import PdfReader

from rag_system.config import settings

SUPPORTED = {".txt", ".md", ".pdf", ".docx"}


def read_text(path: Path) -> str:
    data = path.read_bytes()
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        encodings = ("utf-16",)
    elif data.startswith(b"\xef\xbb\xbf"):
        encodings = ("utf-8-sig",)
    else:
        encodings = ("utf-8", "gb18030")
    for encoding in encodings:
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError:
            continue
        if "\x00" not in text:
            return text.replace("\r\n", "\n").replace("\r", "\n")
    raise ValueError("无法读取文本编码，请将文件另存为 UTF-8 后重新上传")


def word_text(path: Path) -> str:
    blocks = []
    for item in WordDocument(str(path)).iter_inner_content():
        if isinstance(item, Table):
            for row in item.rows:
                cells = {cell._tc: cell.text for cell in row.cells}
                blocks.append(" | ".join(cells.values()))
        else:
            blocks.append(item.text)
    return "\n".join(blocks)


def document_pages(path: Path) -> list[tuple[str, int | None]]:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"不支持的格式：{suffix or '无扩展名'}")
    if suffix in {".txt", ".md"}:
        pages = [(read_text(path), None)]
    elif suffix == ".pdf":
        reader = PdfReader(str(path))
        pages = [(page.extract_text() or "", i + 1) for i, page in enumerate(reader.pages)]
    else:
        pages = [(word_text(path), None)]

    return pages


def parse_document(path: Path) -> list[tuple[str, int | None]]:
    pages = document_pages(path)
    if settings.chunk_size < 1 or not 0 <= settings.chunk_overlap < settings.chunk_size:
        raise ValueError("分块配置无效：CHUNK_OVERLAP 必须小于 CHUNK_SIZE，且不为负数")
    # The splitters package can also initialize optional local model dependencies.
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]
    )
    output: list[tuple[str, int | None]] = []
    for text, page in pages:
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if not text:
            continue
        output.extend((chunk.strip(), page) for chunk in splitter.split_text(text) if chunk.strip())
    if not output:
        raise ValueError("文档中没有可索引的文本，扫描版 PDF 请先进行 OCR")
    return output

