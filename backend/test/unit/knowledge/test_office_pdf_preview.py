"""Office/二进制文件预览测试：覆盖 Office 转 PDF 预览与缓存、非 docx/pptx 拒绝、二进制渲染、超大文件预检及文件夹拒绝。"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from copiaclaw.knowledge import preview
from copiaclaw.knowledge.base import KnowledgeBase
from copiaclaw.utils.filepreview import MAX_BINARY_PREVIEW_SIZE_BYTES


class FakeKnowledgeBase(KnowledgeBase):
    """KnowledgeBase 抽象方法的最小桩实现，用于预览条目测试。"""
    @property
    def kb_type(self) -> str:
        """返回桩知识库类型标识。"""
        return "fake"

    async def _create_kb_instance(self, kb_id: str, embedding_model_spec: str | None):
        """返回空的底层实例。"""
        return None

    async def _initialize_kb_instance(self, instance) -> None:
        """初始化钩子为空实现。"""
        pass

    async def index_file(self, kb_id: str, file_id: str, operator_id: str | None = None) -> dict:
        """返回空的索引结果。"""
        return {}

    async def aquery(self, query_text: str, kb_id: str, **kwargs) -> list[dict]:
        """返回空的检索结果。"""
        return []

    def get_query_params_config(self, kb_id: str, **kwargs) -> dict:
        """返回空的查询参数配置。"""
        return {"options": []}

    async def delete_file(self, kb_id: str, file_id: str) -> None:
        """文件删除桩。"""
        pass

    async def get_file_basic_info(self, kb_id: str, file_id: str) -> dict:
        """返回空的基本文件信息。"""
        return {}

    async def get_file_content(self, kb_id: str, file_id: str) -> dict:
        """返回空的文件内容。"""
        return {}

    async def get_file_info(self, kb_id: str, file_id: str) -> dict:
        """返回空的文件信息。"""
        return {}


class FakeMinioClient:
    """内存 MinIO 桩，按 (bucket, object) 保存对象并记录预览转换上传。"""
    KB_BUCKETS = {"parsed": "knowledgebases"}

    def __init__(self) -> None:
        """初始化内存对象字典。"""
        self.objects: dict[tuple[str, str], bytes] = {}

    async def astat_file(self, bucket_name: str, object_name: str) -> int | None:
        """返回对象字节大小，对象不存在时返回 None。"""
        content = self.objects.get((bucket_name, object_name))
        return len(content) if content is not None else None

    async def adownload_file(self, bucket_name: str, object_name: str) -> bytes:
        """返回指定对象的字节内容。"""
        return self.objects[(bucket_name, object_name)]

    async def aupload_file(
        self,
        bucket_name: str,
        object_name: str,
        data: bytes,
        content_type: str | None = None,
    ) -> SimpleNamespace:
        """断言 application/pdf 内容类型、保存对象并返回带 URL 的结果对象。"""
        assert content_type == "application/pdf"
        self.objects[(bucket_name, object_name)] = data
        return SimpleNamespace(url=f"http://localhost:9000/{bucket_name}/{object_name}")


def make_file_record(**overrides) -> SimpleNamespace:
    """根据覆盖字段构造预览测试用的文件记录命名空间对象。"""
    values = {
        "file_id": "file1",
        "kb_id": "db1",
        "filename": "demo.docx",
        "original_filename": None,
        "path": "minio://knowledgebases/db1/upload/demo.docx",
        "minio_url": None,
        "file_size": None,
        "is_folder": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def stub_file_record(monkeypatch: pytest.MonkeyPatch, record: SimpleNamespace) -> None:
    """将 preview.KnowledgeFileRepository 替换为按 file_id 返回指定记录的桩。"""
    async def get_by_file_id(file_id: str):
        """断言请求的 file_id 并返回桩文件记录。"""
        assert file_id == record.file_id
        return record

    monkeypatch.setattr(
        preview,
        "KnowledgeFileRepository",
        lambda: SimpleNamespace(get_by_file_id=get_by_file_id),
    )


def test_office_file_entry_exposes_logical_file_availability(tmp_path) -> None:
    """知识库文件条目只暴露逻辑文件可用性，不包含预览模式字段。"""
    kb = FakeKnowledgeBase(str(tmp_path))
    file_meta = {
        "file_id": "file1",
        "kb_id": "db1",
        "filename": "demo.docx",
        "path": "minio://knowledgebases/db1/upload/demo.docx",
        "status": "parsed",
    }

    entry = kb._knowledge_file_entry("db1", "file1", file_meta)

    assert "preview_modes" not in entry
    assert "default_preview_mode" not in entry


@pytest.mark.asyncio
async def test_read_office_pdf_preview_converts_and_caches_pdf(monkeypatch: pytest.MonkeyPatch) -> None:
    """docx 预览按需转换为 PDF 并缓存到 MinIO，后续请求复用缓存且不重复转换。"""
    stub_file_record(monkeypatch, make_file_record())
    minio_client = FakeMinioClient()
    minio_client.objects[("knowledgebases", "db1/upload/demo.docx")] = b"office"
    convert_calls = 0

    async def fake_convert(filename: str, content: bytes) -> bytes:
        """断言传入文件名与原文件内容并返回转换后的 PDF 字节。"""
        nonlocal convert_calls
        convert_calls += 1
        assert filename == "demo.docx"
        assert content == b"office"
        return b"%PDF-1.4\nconverted"

    monkeypatch.setattr(preview, "get_minio_client", lambda: minio_client)
    monkeypatch.setattr(preview, "convert_office_to_pdf", fake_convert)

    response = await preview.read_knowledge_file_preview("db1", "file1")
    cached_response = await preview.read_knowledge_file_preview("db1", "file1")

    assert response["preview_type"] == "pdf"
    assert response["supported"] is True
    assert response["binary"] is True
    assert response["content"] == b"%PDF-1.4\nconverted"
    assert response["media_type"] == "application/pdf"
    assert cached_response["content"] == b"%PDF-1.4\nconverted"
    assert minio_client.objects[("knowledgebases", "db1/preview/file1.pdf")] == b"%PDF-1.4\nconverted"
    assert convert_calls == 1


@pytest.mark.asyncio
async def test_non_docx_pptx_office_files_do_not_get_pdf_preview(monkeypatch: pytest.MonkeyPatch) -> None:
    """xlsx 等非 docx/pptx 的 Office 文件不提供 PDF 预览，返回 unsupported。"""
    stub_file_record(
        monkeypatch,
        make_file_record(filename="demo.xlsx", path="minio://knowledgebases/db1/upload/demo.xlsx"),
    )
    minio_client = FakeMinioClient()
    minio_client.objects[("knowledgebases", "db1/upload/demo.xlsx")] = b"PK\x03\x04excel"
    monkeypatch.setattr(preview, "get_minio_client", lambda: minio_client)

    response = await preview.read_knowledge_file_preview("db1", "file1")

    assert response["preview_type"] == "unsupported"
    assert response["supported"] is False


@pytest.mark.asyncio
async def test_read_binary_preview_uses_complete_renderer_result(monkeypatch: pytest.MonkeyPatch) -> None:
    """二进制文件预览直接返回渲染器给出的完整 PDF 结果及元数据。"""
    stub_file_record(monkeypatch, make_file_record(filename="report.bin", file_size=16))
    minio_client = FakeMinioClient()
    content = b"%PDF-1.4\nreport"
    minio_client.objects[("knowledgebases", "db1/upload/demo.docx")] = content
    monkeypatch.setattr(preview, "get_minio_client", lambda: minio_client)

    response = await preview.read_knowledge_file_preview("db1", "file1")

    assert response["content"] == content
    assert response["preview_type"] == "pdf"
    assert response["supported"] is True
    assert response["media_type"] == "application/pdf"
    assert response["binary"] is True
    assert response["filename"] == "report.bin"


@pytest.mark.asyncio
async def test_read_file_preview_rejects_large_original_before_download(monkeypatch: pytest.MonkeyPatch) -> None:
    """原始文件超过大小上限时在访问 MinIO 前返回 unsupported 并带 limit。"""
    stub_file_record(
        monkeypatch,
        make_file_record(filename="large.pdf", file_size=MAX_BINARY_PREVIEW_SIZE_BYTES + 1),
    )

    def fail_minio_access():
        """超大文件预检应拒绝访问 MinIO，被调用即断言失败。"""
        raise AssertionError("large preview should not access MinIO")

    monkeypatch.setattr(preview, "get_minio_client", fail_minio_access)

    response = await preview.read_knowledge_file_preview("db1", "file1")

    assert response["preview_type"] == "unsupported"
    assert response["supported"] is False
    assert response["limit"] == MAX_BINARY_PREVIEW_SIZE_BYTES


@pytest.mark.asyncio
async def test_read_file_preview_rejects_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    """文件夹记录请求预览时抛出 ValueError 拒绝。"""
    stub_file_record(monkeypatch, make_file_record(is_folder=True))

    with pytest.raises(ValueError, match="folder"):
        await preview.read_knowledge_file_preview("db1", "file1")
