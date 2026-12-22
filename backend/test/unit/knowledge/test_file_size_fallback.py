"""测试 MinIO 文件大小查询及 `KnowledgeBase.add_file_record` 中的大小回退逻辑。"""
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


@pytest.mark.unit
class TestMinIOClientStatFile:
    """测试 `MinIOClient.stat_file` 与 `astat_file` 方法。"""

    def test_stat_file_returns_size(self):
        """`stat_file` 返回 MinIO 报告的指定 bucket 与对象路径的对象大小。"""
        from copiaclaw.storage.minio.client import MinIOClient

        client = MinIOClient()
        mock_stat = MagicMock()
        mock_stat.size = 1024
        client._client = MagicMock()
        client._client.stat_object.return_value = mock_stat

        result = client.stat_file("knowledgebases", "db/upload/test.pdf")
        assert result == 1024
        client._client.stat_object.assert_called_once_with(
            bucket_name="knowledgebases", object_name="db/upload/test.pdf"
        )

    def test_stat_file_returns_none_when_not_found(self):
        """当 MinIO 返回 404 `NoSuchKey` 响应时，`stat_file` 返回 `None`。"""
        from io import BytesIO

        from minio.error import S3Error
        from urllib3 import HTTPResponse

        from copiaclaw.storage.minio.client import MinIOClient

        client = MinIOClient()
        client._client = MagicMock()
        resp = HTTPResponse(BytesIO(b""), status=404)
        client._client.stat_object.side_effect = S3Error(
            resp, "NoSuchKey", "Not found", "resource", "request_id", "host_id"
        )

        result = client.stat_file("knowledgebases", "db/upload/missing.pdf")
        assert result is None

    @pytest.mark.asyncio
    async def test_astat_file_returns_size(self):
        """`astat_file` 异步返回 MinIO 中的对象大小。"""
        from copiaclaw.storage.minio.client import MinIOClient

        client = MinIOClient()
        mock_stat = MagicMock()
        mock_stat.size = 2048
        client._client = MagicMock()
        client._client.stat_object.return_value = mock_stat

        result = await client.astat_file("knowledgebases", "db/upload/test.pdf")
        assert result == 2048


@pytest.mark.unit
class TestAddFileRecordSizeFallback:
    """测试未提供大小时 `add_file_record` 从 MinIO 填充大小。"""

    def _make_test_kb(self, work_dir="/tmp/test_kb"):
        """创建一个具体的 `KnowledgeBase` 子类，其抽象后端操作均为桩实现。"""
        from copiaclaw.knowledge.base import KnowledgeBase

        class TestKB(KnowledgeBase):
            """用于验证 `add_file_record` 元数据处理的最小 `KnowledgeBase` 实现。"""
            @property
            def kb_type(self):
                """返回桩知识库类型标识符。"""
                return "test"

            async def _create_kb_instance(self, kb_id, embedding_model_spec: str | None):
                """空操作的后端实例创建。"""
                pass

            async def _initialize_kb_instance(self, instance):
                """空操作的后端初始化。"""
                pass

            async def _persist_file_meta(self, file_id, meta):
                """空操作的文件元数据持久化。"""
                pass

            async def index_file(self, kb_id, file_id, operator_id=None):
                """返回空的索引结果。"""
                return {}

            async def aquery(self, query_text, kb_id, **kwargs):
                """返回空的检索结果列表。"""
                return []

            async def delete_file(self, kb_id, file_id):
                """空操作的文件删除。"""
                pass

            async def get_file_basic_info(self, kb_id, file_id):
                """返回空的基本文件元数据。"""
                return {}

            async def get_file_content(self, kb_id, file_id):
                """返回空的文件内容元数据。"""
                return {}

            async def get_file_info(self, kb_id, file_id):
                """返回空的文件信息。"""
                return {}

            async def get_query_params_config(self, kb_id, **kwargs):
                """返回空的查询参数配置。"""
                return {"type": "test", "options": []}

        kb = TestKB(work_dir=work_dir)
        return kb

    @pytest.mark.asyncio
    async def test_add_file_record_fetches_size_from_minio_when_missing(self):
        """调用方未提供 `file_sizes` 时，`add_file_record` 通过 MinIO `astat_file` 填充元数据大小。"""
        kb = self._make_test_kb()

        item = "minio://knowledgebases/db1/upload/test_1234567890123.pdf"
        params = {
            "content_type": "file",
            "content_hashes": {item: "abc123"},
        }

        mock_minio = AsyncMock()
        mock_minio.astat_file.return_value = 9999

        with patch("copiaclaw.storage.minio.get_minio_client", return_value=mock_minio):
            metadata = await kb.add_file_record(
                "db1",
                item,
                params=params,
                additional_params={},
            )

            assert metadata["size"] == 9999
            mock_minio.astat_file.assert_called_once()

    @pytest.mark.asyncio
    async def test_add_file_record_keeps_provided_size(self):
        """`add_file_record` 保留调用方提供的文件大小且不查询 MinIO。"""
        kb = self._make_test_kb()

        item = "minio://knowledgebases/db1/upload/test_1234567890123.pdf"
        params = {
            "content_type": "file",
            "content_hashes": {item: "abc123"},
            "file_sizes": {item: 5555},
        }

        mock_minio = AsyncMock()

        with patch("copiaclaw.storage.minio.get_minio_client", return_value=mock_minio):
            metadata = await kb.add_file_record(
                "db1",
                item,
                params=params,
                additional_params={},
            )

            assert metadata["size"] == 5555
            mock_minio.astat_file.assert_not_called()

    @pytest.mark.asyncio
    async def test_add_file_record_size_fallback_handles_error_gracefully(self):
        """MinIO stat 失败时保持元数据大小未设置，而不是使 `add_file_record` 失败。"""
        kb = self._make_test_kb()

        item = "minio://knowledgebases/db1/upload/test_1234567890123.pdf"
        params = {
            "content_type": "file",
            "content_hashes": {item: "abc123"},
        }

        mock_minio = AsyncMock()
        mock_minio.astat_file.side_effect = Exception("MinIO connection error")

        with patch("copiaclaw.storage.minio.get_minio_client", return_value=mock_minio):
            metadata = await kb.add_file_record(
                "db1",
                item,
                params=params,
                additional_params={},
            )

            assert metadata.get("size") is None
