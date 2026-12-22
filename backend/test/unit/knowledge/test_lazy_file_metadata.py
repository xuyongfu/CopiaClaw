"""文件元数据懒加载测试：验证 update_file_params 只加载单个文件记录且不触发全量 files_meta 加载。"""
from types import SimpleNamespace

import pytest

from copiaclaw.knowledge.base import KnowledgeBase


class FakeKnowledgeBase(KnowledgeBase):
    """KnowledgeBase 抽象方法的最小桩实现，用于文件参数更新测试。"""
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


def make_file_record(**overrides):
    """根据覆盖字段构造文件记录命名空间对象，含默认 processing_params。"""
    data = {
        "file_id": "file-1",
        "kb_id": "db",
        "parent_id": None,
        "filename": "demo.md",
        "file_type": "md",
        "path": "minio://knowledgebases/db/upload/demo.md",
        "markdown_file": None,
        "status": "uploaded",
        "content_hash": "hash",
        "file_size": 123,
        "chunk_count": 0,
        "token_count": 0,
        "content_type": "file",
        "processing_params": {"ocr_engine": "disable"},
        "is_folder": False,
        "error_message": None,
        "created_by": "user",
        "updated_by": None,
        "created_at": None,
        "updated_at": None,
        "original_filename": None,
        "minio_url": None,
    }
    data.update(overrides)
    return SimpleNamespace(**data)


@pytest.mark.asyncio
async def test_update_file_params_lazy_loads_single_file(monkeypatch, tmp_path):
    """update_file_params 通过文件仓储按 file_id 懒加载并合并 processing_params，不产生全量 files_meta 属性。"""
    kb = FakeKnowledgeBase(str(tmp_path))
    additional_params = {"chunk_preset_id": "general"}

    class FakeFileRepo:
        """记录更新调用并按 file_id 返回桩文件记录的文件仓储桩。"""
        def __init__(self):
            """初始化更新调用记录。"""
            self.updated = []

        async def get_by_file_id(self, file_id: str):
            """断言请求的 file_id 并返回默认文件记录。"""
            assert file_id == "file-1"
            return make_file_record()

        async def update_fields(self, *, file_id: str, kb_id: str | None = None, data: dict):
            """记录更新字段并返回应用了 processing_params 与 updated_by 的记录。"""
            self.updated.append((file_id, kb_id, data))
            return make_file_record(
                processing_params=data["processing_params"],
                updated_by=data.get("updated_by"),
            )

    file_repo = FakeFileRepo()
    monkeypatch.setattr("copiaclaw.repositories.knowledge_file_repository.KnowledgeFileRepository", lambda: file_repo)

    await kb.update_file_params(
        "db",
        "file-1",
        {"chunk_preset_id": "qa"},
        operator_id="user-2",
        additional_params=additional_params,
    )

    assert not hasattr(kb, "files_meta")
    assert len(file_repo.updated) == 1
    file_id, kb_id, update_data = file_repo.updated[0]
    assert file_id == "file-1"
    assert kb_id == "db"
    assert update_data["processing_params"]["chunk_preset_id"] == "qa"
    assert update_data["processing_params"]["ocr_engine"] == "disable"
    assert update_data["updated_by"] == "user-2"
