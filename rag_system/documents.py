from __future__ import annotations

from pathlib import Path
import re
from zipfile import BadZipFile

from docx import Document as WordDocument
from docx.opc.exceptions import OpcError
from docx.table import Table
from lxml.etree import XMLSyntaxError
from pypdf import PdfReader
from pypdf.errors import DependencyError, FileNotDecryptedError, PyPdfError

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
    # Own the handle so a broken ZIP cannot keep the staged file locked on Windows.
    with path.open("rb") as stream:
        document = WordDocument(stream)
    for item in document.iter_inner_content():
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
    try:
        if suffix in {".txt", ".md"}:
            return [(read_text(path), None)]
        if suffix == ".pdf":
            try:
                with path.open("rb") as stream:
                    reader = PdfReader(stream)
                    return [(page.extract_text() or "", i + 1) for i, page in enumerate(reader.pages)]
            except FileNotDecryptedError as exc:
                raise ValueError("PDF 需要密码，请提供获准使用的无密码版本。") from exc
            except DependencyError as exc:
                raise ValueError("当前环境不支持此 PDF 的加密格式，请提供获准使用的无密码版本。") from exc
            except (PyPdfError, ValueError, KeyError, NotImplementedError) as exc:
                raise ValueError("无法解析 PDF，请检查文件是否完整，或重新导出为 PDF 后上传。") from exc
        try:
            return [(word_text(path), None)]
        except (OpcError, BadZipFile, XMLSyntaxError, KeyError, ValueError) as exc:
            raise ValueError("无法解析 DOCX，请在 Word 或 WPS 中打开并另存为 DOCX 后上传。") from exc
    except OSError as exc:
        raise ValueError("无法读取文件，请确认文件存在且可读后重试。") from exc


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

