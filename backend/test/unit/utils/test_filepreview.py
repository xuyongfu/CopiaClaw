"""文件预览类型识别、渲染与截断行为的单元测试。"""
from __future__ import annotations

from io import BytesIO

import pytest
from docx import Document

from copiaclaw.utils.filepreview import (
    MAX_TEXT_PREVIEW_CHARS,
    detect_preview_type,
    is_office_pdf_preview_file,
    render_preview,
)


def _build_docx_bytes(text: str) -> bytes:
    """用 python-docx 构造包含一段文本的最小 docx 字节流。"""
    document = Document()
    document.add_paragraph(text)
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


@pytest.mark.parametrize(
    ("renderer", "expected_third"),
    [
        (detect_preview_type, "当前文件是二进制文件，暂不支持预览"),
        (render_preview, None),
    ],
)
def test_docx_is_not_treated_as_markdown_preview(renderer, expected_third):
    """docx 文件在 detect_preview_type 与 render_preview 中均判定为 unsupported，不被当作 Markdown 文本预览。"""
    result = renderer("demo.docx", _build_docx_bytes("Docx preview"))

    if isinstance(result, tuple):
        preview_type, supported, third = result
    else:
        preview_type, supported, third = result.preview_type, result.supported, result.content

    assert preview_type == "unsupported"
    assert supported is False
    assert third == expected_third


def test_render_preview_truncates_long_markdown():
    """超长 Markdown 文本按 MAX_TEXT_PREVIEW_CHARS 截断，并回传截断标记与上限。"""
    result = render_preview("note.md", ("x" * (MAX_TEXT_PREVIEW_CHARS + 1)).encode("utf-8"))

    assert result.preview_type == "markdown"
    assert result.supported is True
    assert result.truncated is True
    assert result.limit == MAX_TEXT_PREVIEW_CHARS
    assert len(result.content) == MAX_TEXT_PREVIEW_CHARS


def test_render_preview_returns_complete_binary_result_from_signature():
    """按 PDF 字节签名识别二进制 PDF，返回原始字节、媒体类型与文件名。"""
    content = b"%PDF-1.4\npreview"

    result = render_preview("report.bin", content)

    assert result.content == content
    assert result.preview_type == "pdf"
    assert result.supported is True
    assert result.media_type == "application/pdf"
    assert result.filename == "report.bin"


def test_render_preview_keeps_unsupported_binary_content_hidden():
    """无法识别的二进制内容不返回原始字节，并标记不支持预览。"""
    result = render_preview("archive.bin", b"\x00binary")

    assert result.content is None
    assert result.preview_type == "unsupported"
    assert result.supported is False


def test_office_pdf_preview_scope_only_includes_docx_and_pptx():
    """Office 转 PDF 预览范围仅包含 docx 与 pptx，排除 xlsx 及旧版 doc/ppt。"""
    assert is_office_pdf_preview_file("demo.docx") is True
    assert is_office_pdf_preview_file("demo.pptx") is True
    assert is_office_pdf_preview_file("demo.xlsx") is False
    assert is_office_pdf_preview_file("demo.doc") is False
    assert is_office_pdf_preview_file("demo.ppt") is False
