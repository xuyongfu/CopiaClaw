"""知识库更新与统计修复测试：覆盖 create_database 字段持久化、stats 刷新及 repair_missing_file_stats 修复逻辑。"""
import types
from unittest.mock import AsyncMock

import pytest

from copiaclaw.knowledge.base import KnowledgeBase
from copiaclaw.knowledge.chunking.ragflow_like.nlp import count_tokens
from copiaclaw.knowledge.manager import KnowledgeBaseManager
from copiaclaw.knowledge.read_models import KnowledgeBaseDetail


class FakeKnowledgeBase(KnowledgeBase):
    """KnowledgeBase 抽象方法的最小桩实现，用于知识库管理器测试。"""
    @property
    def kb_type(self) -> str:
        """返回桩知识库类型标识。"""
        return "fake"

    async def _create_kb_instance(self, slug: str, embedding_model_spec: str | None):
        """返回空的底层实例。"""
        return None

    async def _initialize_kb_instance(self, instance) -> None:
        """初始化钩子为空实现。"""
        pass

    async def index_file(self, slug: str, file_id: str, operator_id: str | None = None) -> dict:
        """索引文件桩，返回空字典。"""
        return {}

    async def aquery(self, query_text: str, slug: str, **kwargs) -> list[dict]:
        """检索桩，返回空列表。"""
        return []

    def get_query_params_config(self, slug: str, **kwargs) -> dict:
        """返回空的查询参数配置。"""
        return {"options": []}

    async def delete_file(self, slug: str, file_id: str) -> None:
        """文件删除桩。"""
        pass

    async def get_file_basic_info(self, slug: str, file_id: str) -> dict:
        """返回空的基本文件信息。"""
        return {}

    async def get_file_content(self, slug: str, file_id: str) -> dict:
        """返回空的文件内容。"""
        return {}

    async def get_file_info(self, slug: str, file_id: str) -> dict:
        """返回空的文件信息。"""
        return {}


def make_kb(tmp_path):
    """基于临时目录构造 FakeKnowledgeBase 实例。"""
    return FakeKnowledgeBase(str(tmp_path))


class FakeKnowledgeBaseRepository:
    """知识库仓储桩：保存行数据与额外参数更新，refresh_stats 用真实文件仓储计算统计。"""
    def __init__(self, additional_params: dict | None = None):
        """初始化桩仓储的行数据与刷新调用记录。"""
        self.row = types.SimpleNamespace(additional_params=additional_params or {})
        self.update_calls = []

    async def get_by_kb_id(self, kb_id: str):
        """仅对 db 返回桩行，其余返回 None。"""
        return self.row if kb_id == "db" else None

    async def refresh_stats(self, kb_id: str):
        """计算文件统计并合并到 additional_params，记录刷新调用。"""
        assert kb_id == "db"
        from copiaclaw.repositories.knowledge_file_repository import KnowledgeFileRepository

        stats = await KnowledgeFileRepository().get_kb_file_stats(kb_id)
        self.update_calls.append({"stats": stats})
        self.row.additional_params = {**self.row.additional_params, "stats": stats}
        return self.row


def make_file_record(file_id: str, meta: dict):
    """根据元数据字典构造文件记录命名空间对象。"""
    return types.SimpleNamespace(
        file_id=file_id,
        kb_id=meta.get("kb_id"),
        parent_id=meta.get("parent_id"),
        filename=meta.get("filename", ""),
        file_type=meta.get("file_type"),
        path=meta.get("path"),
        minio_url=meta.get("minio_url"),
        markdown_file=meta.get("markdown_file"),
        status=meta.get("status"),
        content_hash=meta.get("content_hash"),
        file_size=meta.get("size", meta.get("file_size")),
        chunk_count=meta.get("chunk_count", 0),
        token_count=meta.get("token_count", 0),
        content_type=meta.get("content_type"),
        processing_params=meta.get("processing_params"),
        is_folder=meta.get("is_folder", False),
        error_message=meta.get("error"),
        created_by=meta.get("created_by"),
        updated_by=meta.get("updated_by"),
        created_at=None,
        updated_at=None,
        original_filename=meta.get("original_filename"),
    )


class FakeFileRepository:
    """文件仓储桩：支持按库列出、游标分页、字段更新与文件统计聚合。"""
    def __init__(self, records: dict[str, types.SimpleNamespace]):
        """保存文件记录映射并初始化更新调用记录。"""
        self.records = records
        self.update_calls = []

    async def list_by_kb_id(self, kb_id: str):
        """返回指定知识库下的全部文件记录。"""
        return [record for record in self.records.values() if record.kb_id == kb_id]

    async def list_by_kb_id_after(
        self,
        kb_id: str,
        *,
        after_file_id: str | None = None,
        limit: int = 500,
        files_only: bool = False,
    ):
        """按 file_id 稳定排序并支持游标与仅文件过滤的分页查询。"""
        records = [
            record
            for record in self.records.values()
            if record.kb_id == kb_id
            and (not after_file_id or record.file_id > after_file_id)
            and (not files_only or not record.is_folder)
        ]
        records.sort(key=lambda record: record.file_id)
        return records[:limit]

    async def update_fields(self, *, file_id: str, data: dict, kb_id: str | None = None):
        """按 file_id（及可选 kb_id）更新记录字段并记录调用。"""
        record = self.records.get(file_id)
        if record is None or (kb_id and record.kb_id != kb_id):
            return None
        for key, value in data.items():
            setattr(record, key, value)
        self.update_calls.append((file_id, kb_id, dict(data)))
        return record

    async def get_kb_file_stats(self, kb_id: str):
        """按文件状态与是否为文件夹聚合行数、大小、chunk/token 及待处理计数。"""
        records = [record for record in self.records.values() if record.kb_id == kb_id]
        files = [record for record in records if not record.is_folder]
        return {
            "row_count": len(records),
            "file_count": len(files),
            "folder_count": len(records) - len(files),
            "total_size": sum(int(record.file_size or 0) for record in files),
            "chunk_count": sum(int(record.chunk_count or 0) for record in files),
            "token_count": sum(int(record.token_count or 0) for record in files),
            "pending_parse_count": sum(1 for record in files if record.status == "uploaded"),
            "pending_index_count": sum(1 for record in files if record.status in {"parsed", "error_indexing"}),
            "processing_count": sum(
                1 for record in files if record.status in {"processing", "waiting", "parsing", "indexing"}
            ),
        }


def make_file_records(files: dict[str, dict]) -> dict[str, types.SimpleNamespace]:
    """批量将元数据字典转换为文件记录映射。"""
    return {file_id: make_file_record(file_id, meta) for file_id, meta in files.items()}


async def test_create_database_persists_allowed_record_fields(tmp_path, monkeypatch):
    """create_database 只持久化允许的字段：share_config/created_by 放在顶层而不混入 additional_params。"""
    created_payloads = []

    class FakeKnowledgeBaseRepository:
        """记录 create(payload) 的知识库仓储桩，update 被调用即失败。"""
        async def get_by_kb_id(self, kb_id):
            """返回 None 表示库名尚未被占用。"""
            return None

        async def create(self, payload):
            """记录创建载荷并返回对应命名空间对象。"""
            created_payloads.append(payload)
            return types.SimpleNamespace(**payload)

        async def update(self, kb_id, data):
            """create_database 不应走 update，被调用即断言失败。"""
            raise AssertionError("create_database should insert new database metadata")

    monkeypatch.setattr(
        "copiaclaw.repositories.knowledge_base_repository.KnowledgeBaseRepository",
        FakeKnowledgeBaseRepository,
    )

    manager = KnowledgeBaseManager(str(tmp_path))
    kb = FakeKnowledgeBase(str(tmp_path))
    share_config = {
        "version": 2,
        "read_scope": {"access_level": "user", "department_ids": [], "user_uids": ["root"]},
        "manage_scope": None,
    }

    async def database_name_available(_database_name: str) -> bool:
        """库名存在性检查桩，固定返回 False。"""
        return False

    monkeypatch.setattr(manager, "database_name_exists", database_name_available)
    monkeypatch.setattr(manager, "_get_or_create_kb_instance", AsyncMock(return_value=kb))
    monkeypatch.setattr(
        "copiaclaw.knowledge.manager.KnowledgeBaseFactory.is_type_supported",
        classmethod(lambda cls, _kb_type: True),
    )
    monkeypatch.setattr(
        "copiaclaw.models.providers.cache.model_cache.get_model_info",
        lambda _spec: types.SimpleNamespace(model_type="embedding"),
    )

    async def get_database_info(kb_id: str):
        """返回构造好的知识点详情用于 create_database 结果断言。"""
        return KnowledgeBaseDetail(
            kb_id=kb_id,
            name="New database",
            description="New description",
            kb_type="fake",
            embedding_model_spec="provider:embedding",
            llm_model_spec=None,
            query_params={},
            additional_params={"auto_generate_questions": False},
            share_config=share_config,
            created_by="root",
            created_at=None,
        )

    monkeypatch.setattr(manager, "get_database_info", get_database_info)

    result = await manager.create_database(
        "New database",
        "New description",
        kb_type="fake",
        embedding_model_spec="provider:embedding",
        share_config=share_config,
        created_by="root",
        auto_generate_questions=False,
    )

    assert len(created_payloads) == 1
    payload = created_payloads[0]
    assert payload["share_config"] == share_config
    assert payload["created_by"] == "root"
    assert "share_config" not in payload["additional_params"]
    assert "created_by" not in payload["additional_params"]
    assert result.kb_id.startswith("kb_")
    assert not hasattr(kb, "_runtime_configs")


async def test_manager_refresh_database_stats_persists_metadata(tmp_path, monkeypatch):
    """_refresh_database_stats 汇总文件统计并持久化到 additional_params，忽略文件夹记录。"""
    manager = KnowledgeBaseManager(str(tmp_path))
    records = make_file_records(
        {
            "file-1": {"kb_id": "db", "filename": "alpha.md", "chunk_count": 2, "token_count": 10},
            "folder-1": {
                "kb_id": "db",
                "filename": "folder",
                "is_folder": True,
                "chunk_count": 99,
                "token_count": 99,
            },
        }
    )
    file_repo = FakeFileRepository(records)
    kb_repo = FakeKnowledgeBaseRepository()

    monkeypatch.setattr(
        "copiaclaw.repositories.knowledge_file_repository.KnowledgeFileRepository",
        lambda: file_repo,
    )
    monkeypatch.setattr(
        "copiaclaw.repositories.knowledge_base_repository.KnowledgeBaseRepository",
        lambda: kb_repo,
    )

    stats = await manager._refresh_database_stats("db")

    assert stats["file_count"] == 1
    assert stats["chunk_count"] == 2
    assert stats["token_count"] == 10
    assert kb_repo.row.additional_params["stats"] == stats
    assert kb_repo.update_calls == [{"stats": stats}]


@pytest.mark.parametrize(
    (
        "file_records",
        "chunk_counts",
        "expected_count_file_ids",
        "token_chunks",
        "expected_token_file_ids",
        "expected_file_stats",
        "expected_stats",
        "expected_counters",
        "expected_updated_files",
    ),
    [
        (
            {
                "file-1": {"kb_id": "db", "filename": "alpha.md", "chunk_count": 0, "token_count": 0},
                "file-2": {"kb_id": "db", "filename": "beta.md", "chunk_count": 1, "token_count": 7},
                "folder-1": {
                    "kb_id": "db",
                    "filename": "folder",
                    "is_folder": True,
                    "chunk_count": 99,
                    "token_count": 99,
                },
            },
            {"file-1": 2, "file-2": 3},
            ["file-1", "file-2"],
            [("file-1", "alpha beta"), ("file-1", "中文")],
            ["file-1"],
            {
                "file-1": (2, count_tokens("alpha beta") + count_tokens("中文")),
                "file-2": (3, 7),
            },
            {
                "file_count": 2,
                "chunk_count": 5,
                "token_count": count_tokens("alpha beta") + count_tokens("中文") + 7,
            },
            {"scanned_token_files": 1, "updated_chunk_files": 2, "updated_token_files": 1},
            {"file-1", "file-2"},
        ),
        (
            {
                "file-indexed": {
                    "kb_id": "db",
                    "filename": "alpha.md",
                    "status": "indexed",
                    "chunk_count": 0,
                    "token_count": 0,
                },
                "file-uploaded": {
                    "kb_id": "db",
                    "filename": "beta.md",
                    "status": "uploaded",
                    "chunk_count": 9,
                    "token_count": 90,
                },
                "file-parsed": {
                    "kb_id": "db",
                    "filename": "gamma.md",
                    "status": "parsed",
                    "chunk_count": 3,
                    "token_count": 30,
                },
            },
            {"file-indexed": 2},
            ["file-indexed"],
            [("file-indexed", "alpha beta")],
            ["file-indexed"],
            {
                "file-indexed": (2, count_tokens("alpha beta")),
                "file-uploaded": (0, 0),
                "file-parsed": (0, 0),
            },
            {"file_count": 3, "chunk_count": 2, "token_count": count_tokens("alpha beta")},
            {
                "scanned_files": 3,
                "scanned_indexed_files": 1,
                "skipped_unindexed_files": 2,
                "updated_files": 3,
            },
            {"file-indexed", "file-uploaded", "file-parsed"},
        ),
    ],
)
async def test_repair_missing_file_stats_updates_indexed_and_skips_unindexed_files(
    tmp_path,
    monkeypatch,
    file_records,
    chunk_counts,
    expected_count_file_ids,
    token_chunks,
    expected_token_file_ids,
    expected_file_stats,
    expected_stats,
    expected_counters,
    expected_updated_files,
):
    """repair_missing_file_stats 按需重算 chunk/token 统计、更新文件记录并写回知识库 stats；覆盖缺失统计与非 indexed 文件跳过场景。"""
    kb = make_kb(tmp_path)
    manager = KnowledgeBaseManager(str(tmp_path))
    records = make_file_records(file_records)
    file_repo = FakeFileRepository(records)
    kb_repo = FakeKnowledgeBaseRepository()

    class FakeChunkRepo:
        """Chunk 仓储桩：校验被查询的文件 ID 并返回预置计数与文本块。"""
        async def count_by_file_ids(self, file_ids):
            """按传入文件 ID 返回预置 chunk 计数并断言查询范围。"""
            assert file_ids == expected_count_file_ids
            return {file_id: chunk_counts[file_id] for file_id in file_ids}

        async def list_by_file_ids(self, file_ids):
            """返回预置文本块用于 token 重算并断言查询范围。"""
            assert file_ids == expected_token_file_ids
            return [types.SimpleNamespace(file_id=file_id, content=content) for file_id, content in token_chunks]

    monkeypatch.setattr("copiaclaw.repositories.knowledge_chunk_repository.KnowledgeChunkRepository", FakeChunkRepo)
    monkeypatch.setattr(
        "copiaclaw.repositories.knowledge_file_repository.KnowledgeFileRepository",
        lambda: file_repo,
    )
    monkeypatch.setattr(
        "copiaclaw.repositories.knowledge_base_repository.KnowledgeBaseRepository",
        lambda: kb_repo,
    )

    async def get_kb_executor(_kb_id: str):
        """返回 FakeKnowledgeBase 作为指定知识库执行器。"""
        return kb

    monkeypatch.setattr(manager, "get_kb_executor", get_kb_executor)

    result = await manager.repair_missing_file_stats("db")

    for file_id, (chunk_count, token_count) in expected_file_stats.items():
        assert records[file_id].chunk_count == chunk_count
        assert records[file_id].token_count == token_count
    for counter, value in expected_counters.items():
        assert result[counter] == value
    for key, value in expected_stats.items():
        assert result["stats"][key] == value
        assert kb_repo.row.additional_params["stats"][key] == value
    assert {file_id for file_id, _, _ in file_repo.update_calls} == expected_updated_files
