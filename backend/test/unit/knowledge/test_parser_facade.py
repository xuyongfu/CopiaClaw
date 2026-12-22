"""解析器门面测试：覆盖处理器缓存键与清理、能力元数据一致性、MinerU/RapidOCR/统一解析链路、Office/Docling 转换与图片上传、OCR 引擎选择及事件循环非阻塞。"""
from __future__ import annotations

import asyncio
import base64
import re
import shutil
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import copiaclaw.knowledge.parser.factory as factory_module
import copiaclaw.knowledge.parser.unified as parser_unified
from docx import Document
from PIL import Image

from copiaclaw.knowledge.parser.base import DocumentParserException
from copiaclaw.knowledge.parser.capabilities import PARSER_CAPABILITIES
from copiaclaw.knowledge.parser.factory import DocumentProcessorFactory
from copiaclaw.knowledge.parser.mineru import MinerUParser
from copiaclaw.knowledge.parser.mineru_official import MinerUOfficialParser
from copiaclaw.knowledge.parser.rapid_ocr import RapidOCRParser
from copiaclaw.services.ocr_service import parse_document

PARSER_FIXTURES = Path(__file__).parents[2] / "data"


def test_factory_cache_key_does_not_contain_credential():
    """处理器缓存键以引擎标识开头且不包含 api_key 等凭据内容。"""
    cache_key = DocumentProcessorFactory._build_cache_key("deepseek_ocr", {"api_key": "top-secret"})

    assert cache_key.startswith("deepseek_ocr|")
    assert "top-secret" not in cache_key


def test_clear_cache_can_target_single_engine(monkeypatch: pytest.MonkeyPatch):
    """clear_cache 可按引擎前缀只清理对应缓存项，保留其他引擎。"""
    first = SimpleNamespace()
    second = SimpleNamespace()
    monkeypatch.setattr(
        factory_module,
        "_PROCESSOR_CACHE",
        {"rapid_ocr|one": first, "mineru_ocr|two": second},
    )

    DocumentProcessorFactory.clear_cache("rapid_ocr")

    assert factory_module._PROCESSOR_CACHE == {"mineru_ocr|two": second}


def test_parser_capabilities_match_concrete_parser_classes():
    """能力注册表的服务名、显示名和扩展名与具体解析器类声明一致。"""
    capability = PARSER_CAPABILITIES["rapid_ocr"]

    assert capability.service_name == RapidOCRParser.service_name
    assert capability.display_name == RapidOCRParser.display_name
    assert list(capability.supported_extensions) == RapidOCRParser.supported_extensions
    assert all(item.service_name == engine_id for engine_id, item in PARSER_CAPABILITIES.items())
    assert all(item.display_name for item in PARSER_CAPABILITIES.values())


def test_mineru_parser_normalizes_trailing_slash():
    """MinerU 解析器规范化服务器 URL 末尾斜杠并生成正确解析端点。"""
    parser = MinerUParser(server_url="http://mineru-api:30001/")

    assert parser.server_url == "http://mineru-api:30001"
    assert parser.parse_endpoint == "http://mineru-api:30001/file_parse"


def test_mineru_official_health_check_does_not_create_task(monkeypatch: pytest.MonkeyPatch):
    """MinerU 官方解析器健康检查只报告 configured，不创建远程解析任务。"""
    monkeypatch.setattr(
        "copiaclaw.knowledge.parser.mineru_official.requests.post",
        lambda *args, **kwargs: pytest.fail("健康检查不应创建解析任务"),
    )

    health = MinerUOfficialParser(api_key="test-key").check_health()

    assert health["status"] == "configured"


def test_mineru_official_parsing_uses_shared_zip_processor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """MinerU 官方解析下载结果 ZIP 后复用共享 ZIP 处理器提取 Markdown，并在处理后删除临时包。"""
    file_path = tmp_path / "mineru.pdf"
    file_path.write_bytes(b"pdf")
    zip_path = tmp_path / "result.zip"
    zip_path.write_bytes(b"zip")
    parser = MinerUOfficialParser(api_key="test-key")

    monkeypatch.setattr(parser, "_upload_file", lambda *args, **kwargs: "batch-id")
    monkeypatch.setattr(
        parser,
        "_poll_batch_result",
        lambda *args, **kwargs: {"state": "done", "full_zip_url": "https://example.test/result.zip"},
    )
    monkeypatch.setattr(parser, "_download_zip", lambda *args, **kwargs: str(zip_path))
    processed_paths: list[str] = []

    def _process_zip_file(zip_file_path: str, **kwargs) -> str:
        """记录传入 ZIP 路径并返回固定 Markdown 文本。"""
        del kwargs
        processed_paths.append(zip_file_path)
        return "parsed markdown"

    monkeypatch.setattr(
        "copiaclaw.knowledge.parser.mineru_official.process_zip_file_sync",
        _process_zip_file,
    )

    assert parser.process_file(str(file_path)) == "parsed markdown"
    assert processed_paths == [str(zip_path)]
    assert not zip_path.exists()


def test_mineru_official_does_not_fallback_when_shared_zip_processing_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """共享 ZIP 处理失败时直接包装为 DocumentParserException，不静默回退，并清理临时 ZIP。"""
    file_path = tmp_path / "mineru.pdf"
    file_path.write_bytes(b"pdf")
    zip_path = tmp_path / "result.zip"
    zip_path.write_bytes(b"zip")
    parser = MinerUOfficialParser(api_key="test-key")

    monkeypatch.setattr(parser, "_upload_file", lambda *args, **kwargs: "batch-id")
    monkeypatch.setattr(
        parser,
        "_poll_batch_result",
        lambda *args, **kwargs: {"state": "done", "full_zip_url": "https://example.test/result.zip"},
    )
    monkeypatch.setattr(parser, "_download_zip", lambda *args, **kwargs: str(zip_path))

    def _raise_zip_processing_error(*args, **kwargs):
        """抛出异常模拟畸形结果压缩包。"""
        del args, kwargs
        raise RuntimeError("malformed result archive")

    monkeypatch.setattr(
        "copiaclaw.knowledge.parser.mineru_official.process_zip_file_sync",
        _raise_zip_processing_error,
    )

    with pytest.raises(DocumentParserException, match="malformed result archive"):
        parser.process_file(str(file_path))

    assert not zip_path.exists()


def test_rapid_ocr_health_check_does_not_load_model(monkeypatch: pytest.MonkeyPatch):
    """RapidOCR 健康检查不初始化模型即返回 healthy。"""
    monkeypatch.setattr(
        "copiaclaw.knowledge.parser.rapid_ocr.RapidOCR",
        lambda *args, **kwargs: pytest.fail("健康检查不应加载 OCR 模型"),
    )

    health = RapidOCRParser().check_health()

    assert health["status"] == "healthy"


def _build_pdf(file_path: Path, text: str | list[str]) -> None:
    """用标准库构造带文本的最小 PDF，避免测试引入额外 PDF 依赖。"""
    pages = [text] if isinstance(text, str) else text
    kids = " ".join(f"{4 + index * 2} 0 R" for index in range(len(pages)))
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    ]
    for index, page_text in enumerate(pages):
        escaped = page_text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
        objects.extend(
            [
                (
                    f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
                    f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + index * 2} 0 R >>"
                ).encode(),
                b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
            ]
        )
    pdf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for object_number, object_body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{object_number} 0 obj\n".encode())
        pdf.extend(object_body)
        pdf.extend(b"\nendobj\n")

    xref_offset = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode())
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode())
    pdf.extend(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n".encode())
    pdf.extend(f"startxref\n{xref_offset}\n%%EOF\n".encode())
    file_path.write_bytes(pdf)


def _build_docx(file_path: Path, text: str) -> None:
    """用 python-docx 构造仅含单段文本的 DOCX 文件。"""
    document = Document()
    document.add_paragraph(text)
    document.save(str(file_path))


def test_pdfreader_preserves_page_order_blank_pages_and_trimming(tmp_path: Path):
    """文本提取保留空页分隔并去除逐页首尾空白。"""
    from copiaclaw.knowledge.parser.unified import pdfreader

    file_path = tmp_path / "pages.pdf"
    _build_pdf(file_path, ["  First page  ", "", "Last page"])
    assert pdfreader(file_path) == "First page\n\n\n\nLast page"


def test_pdfreader_rejects_corrupt_pdf(tmp_path: Path):
    """损坏 PDF 显式失败，不返回伪成功空文本。"""
    from pypdf.errors import PdfReadError
    from copiaclaw.knowledge.parser.unified import pdfreader

    file_path = tmp_path / "broken.pdf"
    file_path.write_bytes(b"%PDF-1.4\ninvalid")
    with pytest.raises(PdfReadError):
        pdfreader(file_path)


def _build_png(file_path: Path) -> None:
    """用 PIL 构造纯白前景的 PNG 测试图片。"""
    image = Image.new("RGB", (120, 80), "white")
    image.save(str(file_path))


@pytest.mark.asyncio
async def test_parse_document_pdf_returns_markdown_text(tmp_path: Path):
    """parse_document 对 PDF 返回包含原文内容的 Markdown 文本。"""
    file_path = tmp_path / "parser_test.pdf"
    _build_pdf(file_path, "Parser PDF content")

    markdown = await parse_document(str(file_path), params={"ocr_engine": "disable"})

    assert "Parser" in markdown
    assert "content" in markdown


@pytest.mark.asyncio
async def test_unified_zip_parser_returns_markdown_string(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """统一解析入口对 ZIP 调用 _process_zip_file 并返回 Markdown 字符串。"""
    archive = tmp_path / "parser_test.zip"
    with zipfile.ZipFile(archive, "w") as zip_file:
        zip_file.writestr("full.md", "# ZIP content")

    async def _process_zip_file(*args, **kwargs) -> str:
        """ZIP 处理桩，返回固定 Markdown 内容。"""
        del args, kwargs
        return "# ZIP content"

    monkeypatch.setattr(parser_unified, "_process_zip_file", _process_zip_file)

    markdown = await parser_unified.parse_resolved_document(
        str(archive),
        params={"image_bucket": "images", "image_prefix": "kb/test"},
    )

    assert markdown == "# ZIP content"
    assert isinstance(markdown, str)


@pytest.mark.asyncio
async def test_parse_document_docx_returns_markdown_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Docling 转换不可用时 parse_document 回退到 python-docx 并返回文档文本。"""
    file_path = tmp_path / "parser_test.docx"
    _build_docx(file_path, "Parser DOCX content")

    # 避免测试依赖 docling 行为，直接验证统一 parser 可回退到 python-docx。
    def _raise_docling_error(*args, **kwargs):
        """强制 Docling 转换失败以验证 python-docx 回退。"""
        raise RuntimeError("force fallback to python-docx")

    monkeypatch.setattr(parser_unified, "_convert_with_docling", _raise_docling_error)

    markdown = await parse_document(str(file_path))

    assert "Parser DOCX content" in markdown


@pytest.mark.parametrize(
    ("filename", "expected_fragments"),
    [
        ("测试文档.docx", ("20XX个人述职报告", "测试表格")),
        ("测试演示.pptx", ("BUSINESS REPORT TEMPLATE", "工作内容回顾")),
        ("测试表格.xlsx", ("个人所得税计算",)),
        ("测试旧表格.xls", ("Docling Slim", "53")),
    ],
)
def test_slim_office_backends_convert_real_fixtures(
    filename: str,
    expected_fragments: tuple[str, ...],
) -> None:
    """精简 Office 后端转换真实 DOCX/PPTX/XLSX/XLS fixture，输出包含预期文本与表格片段。"""
    if filename.endswith(".xls") and shutil.which("libreoffice") is None:
        pytest.skip("旧版 Excel fixture 需要 LibreOffice 转换器")

    document = parser_unified._convert_office_document(PARSER_FIXTURES / filename)

    markdown = document.export_to_markdown()

    assert markdown.strip()
    assert all(fragment in markdown for fragment in expected_fragments)


def test_slim_office_backend_unloads_after_conversion_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Office 转换失败时仍调用 backend.unload 释放资源后向上抛出原异常。"""
    unloaded = False

    class FailingBackend:
        """转换必失败并记录 unload 调用的 Office 后端桩。"""
        def convert(self):
            """抛出异常模拟转换失败。"""
            raise RuntimeError("conversion failed")

        def unload(self):
            """记录资源卸载被调用。"""
            nonlocal unloaded
            unloaded = True

    input_document = SimpleNamespace(valid=True, _backend=FailingBackend())
    monkeypatch.setattr(parser_unified, "InputDocument", lambda *_args: input_document)

    with pytest.raises(RuntimeError, match="conversion failed"):
        parser_unified._convert_office_document(tmp_path / "failure.docx")

    assert unloaded


def test_slim_docx_preserves_embedded_image_bytes_and_markdown_position(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DOCX 内嵌图片按原始字节上传，并在 Markdown 中保持图片与前后文本的相对位置。"""
    uploaded_images: list[bytes] = []

    def _capture_upload(image_data, filename, bucket_name, object_prefix):
        """记录上传图片字节并返回固定图片 URL。"""
        del filename, bucket_name, object_prefix
        uploaded_images.append(image_data)
        return "https://example.test/docx-image.png"

    monkeypatch.setattr(parser_unified, "_upload_image_to_minio", _capture_upload)

    markdown = parser_unified._convert_with_docling(PARSER_FIXTURES / "测试文档.docx")

    assert len(uploaded_images) == 1
    assert uploaded_images[0].startswith(b"\x89PNG\r\n\x1a\n")
    assert re.search(
        r"20XX个人述职报告[\s\S]+!\[image_\d+\.png\]\(https://example\.test/docx-image\.png\)"
        r"[\s\S]+测试图片",
        markdown,
    )


@pytest.mark.asyncio
async def test_pdf_never_enters_office_backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """PDF 解析不进入 Office 转换后端，直接沿 PDF 路径生成文本。"""
    file_path = tmp_path / "parser_test.pdf"
    _build_pdf(file_path, "Existing PDF path")
    monkeypatch.setattr(
        parser_unified,
        "_convert_office_document",
        lambda *_args, **_kwargs: pytest.fail("PDF 不得进入 Office backend"),
    )

    markdown = await parse_document(str(file_path), params={"ocr_engine": "disable"})

    assert "Existing PDF path" in markdown


def test_lock_excludes_full_docling_and_torch_runtime() -> None:
    """uv.lock 不包含完整版 docling 与 torch 运行时依赖，确保使用精简后端。"""
    lock_text = (Path(__file__).parents[3] / "uv.lock").read_text(encoding="utf-8")
    package_names = set(re.findall(r'^name = "([^"]+)"$', lock_text, flags=re.MULTILINE))

    assert {
        "docling",
        "docling-ibm-models",
        "docling-parse",
        "torch",
        "torchvision",
    }.isdisjoint(package_names)


def test_convert_csv_to_markdown_preserves_column_dtypes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CSV 转 Markdown 时保留列数据类型，超大整数列仍按 int64 转表。"""
    file_path = tmp_path / "parser_test.csv"
    file_path.write_text("id,score\n9007199254740993,2.5\n", encoding="utf-8")
    captured_dtypes: list[dict[str, object]] = []
    original_to_markdown = pd.DataFrame.to_markdown

    def _capture_dtypes(dataframe: pd.DataFrame, *args, **kwargs) -> str:
        """记录 DataFrame 列 dtypes 后调用原始 to_markdown。"""
        captured_dtypes.append(dataframe.dtypes.to_dict())
        return original_to_markdown(dataframe, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_markdown", _capture_dtypes)

    markdown = parser_unified._convert_csv_to_markdown(file_path)

    assert markdown
    assert str(captured_dtypes[0]["id"]) == "int64"


def test_convert_with_docling_reinserts_image_links_in_document_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Docling 导出中的图片占位符按文档顺序替换为上传图片链接，远程图片不重复上传。"""
    file_path = tmp_path / "parser_test.docx"
    file_path.write_bytes(b"fake docx")
    first_image = base64.b64encode(b"first image").decode()
    second_image = base64.b64encode(b"second image").decode()
    fake_doc = SimpleNamespace(
        pictures=[
            SimpleNamespace(image=SimpleNamespace(uri=f"data:image/png;base64,{first_image}")),
            SimpleNamespace(image=SimpleNamespace(uri="https://example.test/remote.png")),
            SimpleNamespace(image=SimpleNamespace(uri=f"data:image/png;base64,{second_image}")),
        ],
        export_to_markdown=lambda: "before\n<!-- image -->\nremote\n<!-- image -->\nbetween\n<!-- image -->\nafter",
    )
    uploaded_images: list[bytes] = []

    def _fake_upload_image_to_minio(image_data, filename, bucket_name, object_prefix):
        """记录上传图片字节并返回递增编号的测试 URL。"""
        uploaded_images.append(image_data)
        return f"https://example.test/{len(uploaded_images)}.png"

    monkeypatch.setattr(parser_unified, "_convert_office_document", lambda _path: fake_doc)
    monkeypatch.setattr(parser_unified, "_upload_image_to_minio", _fake_upload_image_to_minio)
    image_timestamps = iter([1.0, 2.0])
    monkeypatch.setattr(parser_unified.time, "time", lambda: next(image_timestamps))

    markdown = parser_unified._convert_with_docling(file_path)

    assert uploaded_images == [b"first image", b"second image"]
    assert markdown == (
        "before\n"
        "![image_1000000.png](https://example.test/1.png)\n"
        "remote\n"
        "\n"
        "between\n"
        "![image_2000000.png](https://example.test/2.png)\n"
        "after"
    )


def test_convert_with_docling_keeps_image_placeholder_when_upload_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """图片上传失败时保留可读的本地图片占位文本，不中断文档转换。"""
    file_path = tmp_path / "parser_test.docx"
    file_path.write_bytes(b"fake docx")
    image = base64.b64encode(b"image data").decode()
    fake_doc = SimpleNamespace(
        pictures=[SimpleNamespace(image=SimpleNamespace(uri=f"data:image/png;base64,{image}"))],
        export_to_markdown=lambda: "before\n<!-- image -->\nafter",
    )

    def _raise_upload_error(*args, **kwargs):
        """抛出异常模拟图片上传失败。"""
        raise RuntimeError("upload failed")

    monkeypatch.setattr(parser_unified, "_convert_office_document", lambda _path: fake_doc)
    monkeypatch.setattr(parser_unified, "_upload_image_to_minio", _raise_upload_error)
    monkeypatch.setattr(parser_unified.time, "time", lambda: 1.0)

    markdown = parser_unified._convert_with_docling(file_path)

    assert markdown == "before\n[图片: image_1000000.png]\nafter"


@pytest.mark.asyncio
async def test_parse_document_png_returns_markdown_text_with_mocked_ocr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """parse_document 对图片走异步 OCR 路径并返回识别出的 Markdown 文本。"""
    file_path = tmp_path / "parser_test.png"
    _build_png(file_path)

    async def _fake_parse_image_async(file, params=None):
        """返回固定图片 OCR 文本。"""
        return "Parser PNG content"

    async def _resolve_params(params=None, db=None):
        """原样返回传入的 OCR 参数。"""
        del db
        return params or {}

    monkeypatch.setattr(parser_unified, "parse_image_async", _fake_parse_image_async)
    monkeypatch.setattr("copiaclaw.services.ocr_service.resolve_ocr_task_params", _resolve_params)

    markdown = await parse_document(str(file_path), params={"ocr_engine": "rapid_ocr"})

    assert "Parser PNG content" in markdown


def test_parse_image_ignores_ocr_engine_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """parse_image 以 ocr_engine 选择处理器并透传 params 扁平字段，忽略 ocr_engine_config。"""
    file_path = tmp_path / "parser_test.png"
    _build_png(file_path)
    captured = {}

    def _fake_process_file(processor_type, file, params=None, processor_kwargs=None):
        """记录处理器类型、文件和参数并返回固定 OCR 文本。"""
        captured["processor_type"] = processor_type
        captured["file"] = file
        captured["params"] = params
        return "OCR content"

    monkeypatch.setattr(DocumentProcessorFactory, "process_file", _fake_process_file)

    result = parser_unified.parse_image(
        str(file_path),
        params={
            "ocr_engine": "mineru_ocr",
            "backend": "old-backend",
            "ocr_engine_config": {"backend": "pipeline", "formula_enable": False},
        },
    )

    assert result == "OCR content"
    assert captured["processor_type"] == "mineru_ocr"
    assert captured["file"] == str(file_path)
    assert captured["params"]["backend"] == "old-backend"
    assert "formula_enable" not in captured["params"]


def test_parse_image_ignores_enable_ocr(tmp_path: Path) -> None:
    """parse_image 在 ocr_engine=disable 时忽略 enable_ocr 并拒绝执行。"""
    file_path = tmp_path / "parser_test.png"
    _build_png(file_path)

    with pytest.raises(ValueError, match="必须启用OCR"):
        parser_unified.parse_image(str(file_path), params={"ocr_engine": "disable", "enable_ocr": "rapid_ocr"})


def test_low_level_pdf_parser_requires_resolved_ocr_engine(tmp_path: Path) -> None:
    """低层 parse_pdf 缺少已解析 OCR 引擎参数时显式报错并引导使用 parse_document。"""
    file_path = tmp_path / "parser_test.pdf"
    _build_pdf(file_path, "Parser PDF content")

    with pytest.raises(ValueError, match="请通过 parse_document"):
        parser_unified.parse_pdf(str(file_path), params={})


@pytest.mark.asyncio
async def test_parse_document_docx_does_not_block_event_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """耗时的 DOCX 转换在工作线程执行，事件循环任务可在解析完成前继续推进。"""
    file_path = tmp_path / "parser_test_async.docx"
    file_path.write_bytes(b"fake docx")
    completion_order: list[str] = []

    def _slow_docling_conversion(*args, **kwargs) -> str:
        """模拟耗时 Docling 转换并返回固定 Markdown。"""
        time.sleep(0.1)
        return "Async DOCX content"

    async def _parse_document() -> None:
        """执行 parse_document 并在完成后记录顺序。"""
        await parse_document(str(file_path))
        completion_order.append("parse")

    async def _record_event_loop_progress() -> None:
        """短休眠后记录事件循环推进顺序。"""
        await asyncio.sleep(0.01)
        completion_order.append("event_loop")

    monkeypatch.setattr(parser_unified, "_convert_with_docling", _slow_docling_conversion)

    await asyncio.gather(_parse_document(), _record_event_loop_progress())

    assert completion_order == ["event_loop", "parse"]


@pytest.mark.asyncio
async def test_parse_document_uses_config_default_ocr_when_engine_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """未显式指定 ocr_engine 时使用系统配置的默认 OCR 引擎处理文档。"""
    file_path = tmp_path / "parser_test.pdf"
    _build_pdf(file_path, "Parser PDF content")
    captured = {}

    def _fake_process_file(processor_type, file, params=None, processor_kwargs=None):
        """记录处理器类型、文件与参数并返回固定 OCR 文本。"""
        captured["processor_type"] = processor_type
        captured["file"] = file
        captured["params"] = params
        return "default OCR content"

    async def _build_processor_kwargs(db, engine_id):
        """返回空的处理器构造参数。"""
        del db, engine_id
        return {}

    async def _system_options_get(_option, _db=None):
        """返回默认 OCR 引擎配置。"""
        return {"default_ocr_engine": "mineru_ocr"}

    monkeypatch.setattr("copiaclaw.config.options.Option.get", _system_options_get)
    monkeypatch.setattr(DocumentProcessorFactory, "process_file", _fake_process_file)
    monkeypatch.setattr("copiaclaw.services.ocr_service._build_processor_kwargs", _build_processor_kwargs)

    result = await parse_document(str(file_path), params={}, db=object())

    assert result == "default OCR content"
    assert captured["processor_type"] == "mineru_ocr"
    assert captured["file"] == str(file_path)


def test_parse_pdf_keeps_explicit_disable_when_default_ocr_enabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """即使系统默认启用 OCR，显式 ocr_engine=disable 仍保持关闭并直接提取 PDF 文本。"""
    file_path = tmp_path / "parser_test.pdf"
    _build_pdf(file_path, "Parser PDF content")
    result = parser_unified.parse_pdf(str(file_path), params={"ocr_engine": "disable"})

    assert "Parser PDF content" in result


def test_rapid_ocr_resolves_model_dir_from_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """RapidOCR 从 RAPIDOCR_MODEL_DIR 环境变量解析模型目录并确保目录存在。"""
    target_dir = tmp_path / "custom_models"
    monkeypatch.setenv("RAPIDOCR_MODEL_DIR", str(target_dir))
    parser = RapidOCRParser()
    params = parser._get_model_params()

    assert params["Global.model_root_dir"] == str(target_dir)
    assert target_dir.exists()

def test_rapid_ocr_process_pdf_closes_document_when_rendering_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """PDF 渲染抛异常时仍必须关闭 PdfDocument 句柄。"""
    from copiaclaw.knowledge.parser.base import OCRException

    pdf_path = tmp_path / "broken.pdf"
    pdf_path.write_bytes(b"%PDF-1.7")
    closed: list[bool] = []

    class FailingDocument:
        """渲染阶段抛错并记录 close 调用的 PDF 文档替身。"""

        def __init__(self, _path: str):
            """保存打开路径。"""
            self._path = _path

        def __len__(self):
            """返回单页长度。"""
            return 1

        def __getitem__(self, _index):
            """模拟页面渲染前异常。"""
            raise RuntimeError("render failed")

        def close(self):
            """记录关闭动作。"""
            closed.append(True)

    monkeypatch.setattr("copiaclaw.knowledge.parser.rapid_ocr.pdfium.PdfDocument", FailingDocument)
    parser = RapidOCRParser()

    with pytest.raises(OCRException, match="PDF OCR 处理失败"):
        parser.process_pdf(str(pdf_path))

    assert closed == [True]


def test_pp_structure_layout_api_preserves_json_error_detail(monkeypatch: pytest.MonkeyPatch):
    """PP-Structure-V3 非 200 响应优先保留可解析的 JSON 错误详情。"""
    from copiaclaw.knowledge.parser.pp_structure_v3 import PPStructureV3Parser

    class FailingResponse:
        """返回 500 与 JSON 错误对象的响应替身。"""
        status_code = 500
        text = "fallback plain text"

        def json(self):
            """返回结构化错误载荷。"""
            return {"error": "layout detail"}

    monkeypatch.setattr(
        "copiaclaw.knowledge.parser.pp_structure_v3.requests.post",
        lambda *_args, **_kwargs: FailingResponse(),
    )
    parser = PPStructureV3Parser()

    with pytest.raises(DocumentParserException) as exc_info:
        parser._call_layout_api("inline-input")

    assert "layout detail" in str(exc_info.value)
