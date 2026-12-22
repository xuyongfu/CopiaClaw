"""知识库思维导图工具测试：覆盖导图差异计算、按选中文件生成导图、空根节点全量生成及缺失文件拒绝。"""
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from copiaclaw.knowledge.utils import mindmap_utils as mm


def make_kb(**overrides):
    """构造带默认导图与 file_ids 映射的知识库命名空间对象。"""
    data = {
        "kb_id": "kb_1",
        "name": "知识库",
        "mindmap": {"content": "知识库", "children": [{"content": "tracked.pdf", "children": []}]},
        "mindmap_file_ids": {"tracked": "tracked.pdf"},
        "mindmap_metadata": {},
    }
    data.update(overrides)
    return SimpleNamespace(**data)


def make_file(file_id: str, filename: str, *, kb_id: str = "kb_1"):
    """构造默认状态的已索引文件命名空间对象。"""
    return SimpleNamespace(
        file_id=file_id,
        kb_id=kb_id,
        filename=filename,
        file_type="pdf",
        status="indexed",
        is_folder=False,
        created_at=None,
    )


class FakeKnowledgeBaseRepository:
    """记录更新调用的知识库仓储桩，按 kb_id 返回预置知识库。"""
    def __init__(self, kb):
        """保存知识库对象并初始化更新记录。"""
        self.kb = kb
        self.updates = []

    async def get_by_kb_id(self, kb_id):
        """匹配 kb_id 时返回预置知识库，否则返回 None。"""
        return self.kb if kb_id == self.kb.kb_id else None

    async def update(self, kb_id, data):
        """记录知识库更新调用。"""
        self.updates.append((kb_id, data))


@pytest.mark.asyncio
async def test_get_mindmap_diff_keeps_tracked_file_outside_first_page(monkeypatch):
    """导图差异即使文件不在首页分页结果中也保留已跟踪文件，并标记当前文件列表已截断。"""
    kb_repo = FakeKnowledgeBaseRepository(make_kb())

    class FakeFileRepository:
        """模拟首页分页只含新文件、按 ID 查询返回已跟踪文件的文件仓储。"""
        async def search_files(self, **kwargs):
            """断言分页大小并返回首页文件与总数。"""
            assert kwargs["limit"] == mm.MINDMAP_FILE_PAGE_SIZE
            return [make_file("new", "new.pdf")], 100

        async def list_by_file_ids(self, file_ids):
            """断言只查询已跟踪文件 ID 并返回对应记录。"""
            assert file_ids == ["tracked"]
            return [make_file("tracked", "tracked.pdf")]

    monkeypatch.setattr(mm, "KnowledgeBaseRepository", lambda: kb_repo)
    monkeypatch.setattr(
        "copiaclaw.repositories.knowledge_file_repository.KnowledgeFileRepository",
        FakeFileRepository,
    )

    result = await mm.get_mindmap_diff("kb_1")

    assert result["removed_file_ids"] == []
    assert result["unchanged_count"] == 1
    assert result["added_files"] == [{"file_id": "new", "filename": "new.pdf", "type": "pdf"}]
    assert result["current_files_truncated"] is True


@pytest.mark.asyncio
async def test_generate_database_mindmap_loads_selected_file_ids_directly(monkeypatch):
    """指定 file_ids 时直接按 ID 加载文件生成导图，并持久化 file_ids 到文件名映射。"""
    kb_repo = FakeKnowledgeBaseRepository(make_kb(mindmap=None, mindmap_file_ids=None))

    class FakeFileRepository:
        """按 file_ids 加载文件、禁止全量 list_documents 的文件仓储桩。"""
        async def list_documents(self, **kwargs):
            """选中文件生成不应走全量文档查询，调用即断言失败。"""
            raise AssertionError("selected file generation should query by file id")

        async def list_by_file_ids(self, file_ids):
            """断言选中文件 ID 并返回对应文件记录。"""
            assert file_ids == ["outside-page"]
            return [make_file("outside-page", "outside.pdf")]

    class FakeModel:
        """返回固定导图 JSON 的模型桩。"""
        async def call(self, messages, stream):
            """断言消息中携带选中文件名并返回导图 JSON。"""
            assert "outside.pdf" in messages[1]["content"]
            return SimpleNamespace(content='{"content":"知识库","children":[{"content":"outside.pdf","children":[]}]}')

    monkeypatch.setattr(mm, "KnowledgeBaseRepository", lambda: kb_repo)
    monkeypatch.setattr(
        "copiaclaw.repositories.knowledge_file_repository.KnowledgeFileRepository",
        FakeFileRepository,
    )
    monkeypatch.setattr(mm, "select_model", lambda model_spec: FakeModel())

    async def get_system_options(_option, _db=None):
        """返回默认模型配置的系统选项桩。"""
        return {"default_model": "test-provider:test-model"}

    monkeypatch.setattr(type(mm.system_options), "get", get_system_options)

    result = await mm.generate_database_mindmap("kb_1", file_ids=["outside-page"])

    assert result["file_count"] == 1
    assert result["original_file_count"] == 1
    assert kb_repo.updates[0][1]["mindmap_file_ids"] == {"outside-page": "outside.pdf"}


@pytest.mark.asyncio
async def test_generate_database_mindmap_includes_nested_files_when_root_is_empty(monkeypatch):
    """根节点知识库无导图时按分页限制扫描文件并生成导图、保存文件映射。"""
    kb_repo = FakeKnowledgeBaseRepository(make_kb(mindmap=None, mindmap_file_ids=None))

    class FakeFileRepository:
        """返回全量文件列表的文件仓储桩。"""
        async def search_files(self, **kwargs):
            """断言生成文件查询参数并返回文件记录与总数。"""
            assert kwargs == {
                "kb_id": "kb_1",
                "offset": 0,
                "limit": mm.MINDMAP_GENERATION_FILE_LIMIT,
                "files_only": True,
            }
            return [make_file("nested", "nested.pdf")], 1

    class FakeModel:
        """返回固定导图 JSON 的模型桩。"""
        async def call(self, messages, stream):
            """断言消息中携带文件名并返回导图 JSON。"""
            assert "nested.pdf" in messages[1]["content"]
            return SimpleNamespace(content='{"content":"知识库","children":[{"content":"nested.pdf","children":[]}]}')

    monkeypatch.setattr(mm, "KnowledgeBaseRepository", lambda: kb_repo)
    monkeypatch.setattr(
        "copiaclaw.repositories.knowledge_file_repository.KnowledgeFileRepository",
        FakeFileRepository,
    )
    monkeypatch.setattr(mm, "select_model", lambda model_spec: FakeModel())

    async def get_system_options(_option, _db=None):
        """返回默认模型配置的系统选项桩。"""
        return {"default_model": "test-provider:test-model"}

    monkeypatch.setattr(type(mm.system_options), "get", get_system_options)

    result = await mm.generate_database_mindmap("kb_1")

    assert result["file_count"] == 1
    assert result["original_file_count"] == 1
    assert kb_repo.updates[0][1]["mindmap_file_ids"] == {"nested": "nested.pdf"}


@pytest.mark.asyncio
async def test_generate_database_mindmap_rejects_missing_selected_files(monkeypatch):
    """指定文件 ID 全部不存在时抛出 400 HTTPException。"""
    kb_repo = FakeKnowledgeBaseRepository(make_kb(mindmap=None, mindmap_file_ids=None))

    class FakeFileRepository:
        """按文件 ID 查询返回空列表的文件仓储桩。"""
        async def list_by_file_ids(self, file_ids):
            """返回空列表模拟选中文件不存在。"""
            return []

    monkeypatch.setattr(mm, "KnowledgeBaseRepository", lambda: kb_repo)
    monkeypatch.setattr(
        "copiaclaw.repositories.knowledge_file_repository.KnowledgeFileRepository",
        FakeFileRepository,
    )

    with pytest.raises(HTTPException, match="选择的文件不存在"):
        await mm.generate_database_mindmap("kb_1", file_ids=["missing"])
