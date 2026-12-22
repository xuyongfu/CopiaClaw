"""知识库示例问题工具测试：覆盖示例问题 JSON 解析校验、空文件拒绝、生成并持久化流程及无效模型输出映射。"""
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from copiaclaw.knowledge.read_models import KnowledgeBaseDetail
from copiaclaw.knowledge.utils import sample_question_utils as sq


def _database_detail(files: dict | None = None, *, name: str = "测试知识库") -> KnowledgeBaseDetail:
    """构造知识点详情对象，可预置文件映射，默认 share_config 为 v2。"""
    return KnowledgeBaseDetail(
        kb_id="kb_1",
        name=name,
        description=None,
        kb_type="milvus",
        embedding_model_spec=None,
        llm_model_spec=None,
        query_params={},
        additional_params={},
        share_config={"version": 2, "read_scope": None, "manage_scope": None},
        created_by=None,
        created_at=None,
        files=files,
    )


class FakeKnowledgeBase:
    """按预置详情返回数据库信息的知识库桩。"""
    def __init__(self, detail: KnowledgeBaseDetail):
        """保存预置详情。"""
        self.detail = detail

    async def get_database_info(self, kb_id: str, include_files: bool = False) -> KnowledgeBaseDetail:
        """返回预置知识库详情，忽略 include_files。"""
        return self.detail


def test_parse_sample_questions_content_strips_json_fence():
    """解析 Markdown json 代码围栏包裹的问题 JSON 并提取 questions 列表。"""
    questions = sq.parse_sample_questions_content('```json\n{"questions": ["什么是测试？"]}\n```')

    assert questions == ["什么是测试？"]


def test_parse_sample_questions_content_rejects_invalid_payload():
    """缺少 questions 字段的 JSON 载荷被拒绝并抛出格式错误。"""
    with pytest.raises(ValueError, match="问题格式"):
        sq.parse_sample_questions_content('{"items": []}')


@pytest.mark.asyncio
async def test_generate_database_sample_questions_rejects_empty_files(monkeypatch):
    """知识库没有文件时生成示例问题返回 400 并说明没有文件。"""
    monkeypatch.setattr(sq, "knowledge_base", FakeKnowledgeBase(_database_detail({}, name="空知识库")))
    monkeypatch.setattr(
        sq.KnowledgeBaseFactory,
        "get_kb_class",
        lambda _kb_type: SimpleNamespace(supports_documents=True),
    )

    with pytest.raises(HTTPException) as exc_info:
        await sq.generate_database_sample_questions("kb_1")

    assert exc_info.value.status_code == 400
    assert "没有文件" in exc_info.value.detail


@pytest.mark.asyncio
async def test_generate_database_sample_questions_saves_and_returns_questions(monkeypatch):
    """生成示例问题后持久化到知识库，并通过读取接口返回相同问题。"""
    saved: dict = {}

    class FakeModel:
        """校验系统提示与文件上下文并返回问题 JSON 的模型桩。"""
        async def call(self, messages, stream: bool = False):
            """断言系统提示与文件名上下文，返回 questions JSON 内容。"""
            assert messages[0]["role"] == "system"
            assert "demo.md" in messages[1]["content"]
            return SimpleNamespace(content='{"questions": ["如何使用 demo？"]}')

    class FakeRepository:
        """记录示例问题更新并返回已保存问题的仓储桩。"""
        async def update(self, kb_id: str, data: dict) -> None:
            """保存 sample_questions 更新数据。"""
            saved[kb_id] = data["sample_questions"]

        async def get_by_kb_id(self, kb_id: str):
            """返回带已保存示例问题的知识库对象。"""
            return SimpleNamespace(name="测试知识库", sample_questions=saved.get(kb_id))

    monkeypatch.setattr(
        sq,
        "knowledge_base",
        FakeKnowledgeBase(_database_detail({"file_1": {"filename": "demo.md", "file_type": "md"}})),
    )
    monkeypatch.setattr(
        sq.KnowledgeBaseFactory,
        "get_kb_class",
        lambda _kb_type: SimpleNamespace(supports_documents=True),
    )
    monkeypatch.setattr(sq, "select_model", lambda model_spec: FakeModel())
    monkeypatch.setattr(sq, "KnowledgeBaseRepository", lambda: FakeRepository())

    async def get_system_options(_option, _db=None):
        """返回默认模型配置的系统选项桩。"""
        return {"default_model": "test-provider:test-model"}

    monkeypatch.setattr(type(sq.system_options), "get", get_system_options)

    generated = await sq.generate_database_sample_questions("kb_1", count=1)
    stored = await sq.get_database_sample_questions("kb_1")

    assert generated["questions"] == ["如何使用 demo？"]
    assert generated["count"] == 1
    assert stored["questions"] == ["如何使用 demo？"]


@pytest.mark.asyncio
async def test_generate_database_sample_questions_maps_invalid_json(monkeypatch):
    """模型返回非 JSON 内容时转换为 500 及 AI 返回格式错误提示。"""
    class FakeModel:
        """返回固定非 JSON 内容的模型桩。"""
        async def call(self, messages, stream: bool = False):
            """返回不可解析的模型文本。"""
            return SimpleNamespace(content="not json")

    monkeypatch.setattr(
        sq,
        "knowledge_base",
        FakeKnowledgeBase(_database_detail({"file_1": {"filename": "demo.md", "file_type": "md"}})),
    )
    monkeypatch.setattr(
        sq.KnowledgeBaseFactory,
        "get_kb_class",
        lambda _kb_type: SimpleNamespace(supports_documents=True),
    )
    monkeypatch.setattr(sq, "select_model", lambda model_spec: FakeModel())

    async def get_system_options(_option, _db=None):
        """返回默认模型配置的系统选项桩。"""
        return {"default_model": "test-provider:test-model"}

    monkeypatch.setattr(type(sq.system_options), "get", get_system_options)

    with pytest.raises(HTTPException) as exc_info:
        await sq.generate_database_sample_questions("kb_1")

    assert exc_info.value.status_code == 500
    assert "AI返回格式错误" in exc_info.value.detail
