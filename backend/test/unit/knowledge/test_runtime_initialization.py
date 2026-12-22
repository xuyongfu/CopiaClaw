"""知识库运行时初始化测试：验证 initialize 只为实际使用的类型创建执行器、传播后端初始化失败并拒绝不支持的持久化类型。"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from copiaclaw.knowledge.manager import KnowledgeBaseManager

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_initialize_creates_executors_for_types_in_use(monkeypatch, tmp_path):
    """initialize() 只为数据库中实际使用的知识库类型创建执行器。"""
    manager = KnowledgeBaseManager(str(tmp_path))

    async def fake_get_all(_self):
        """返回仅包含 milvus 类型的知识库记录。"""
        return [
            SimpleNamespace(kb_id="kb_1", kb_type="milvus"),
        ]

    fake_instance = SimpleNamespace()

    def fake_create(_kb_type, _work_dir):
        """返回预置执行器实例。"""
        return fake_instance

    monkeypatch.setattr(
        "copiaclaw.repositories.knowledge_base_repository.KnowledgeBaseRepository.get_all",
        fake_get_all,
    )
    monkeypatch.setattr(
        "copiaclaw.knowledge.manager.KnowledgeBaseFactory.is_type_supported",
        classmethod(lambda cls, _kb_type: True),
    )
    monkeypatch.setattr(
        "copiaclaw.knowledge.manager.KnowledgeBaseFactory.create",
        staticmethod(fake_create),
    )

    await manager.initialize()

    assert manager.kb_instances == {"milvus": fake_instance}


@pytest.mark.asyncio
async def test_initialize_propagates_failure_from_backend_already_in_use(monkeypatch, tmp_path):
    """初始化已在使用的后端失败时抛出带 kb_type 与异常类型的 RuntimeError。"""
    manager = KnowledgeBaseManager(str(tmp_path))

    async def fake_get_all(_self):
        """返回仅包含 milvus 类型的知识库记录。"""
        return [SimpleNamespace(kb_id="kb_1", kb_type="milvus")]

    def fail_create(_kb_type, _work_dir):
        """构造执行器时抛出 ConnectionError 模拟后端不可用。"""
        raise ConnectionError("milvus unavailable")

    monkeypatch.setattr(
        "copiaclaw.repositories.knowledge_base_repository.KnowledgeBaseRepository.get_all",
        fake_get_all,
    )
    monkeypatch.setattr(
        "copiaclaw.knowledge.manager.KnowledgeBaseFactory.is_type_supported",
        classmethod(lambda cls, _kb_type: True),
    )
    monkeypatch.setattr(
        "copiaclaw.knowledge.manager.KnowledgeBaseFactory.create",
        staticmethod(fail_create),
    )

    with pytest.raises(RuntimeError, match="milvus:ConnectionError"):
        await manager.initialize()


@pytest.mark.asyncio
async def test_initialize_rejects_persisted_unsupported_backend(monkeypatch, tmp_path):
    """数据库存在不受支持的后端类型时初始化抛出带 unsupported 标记的 RuntimeError。"""
    manager = KnowledgeBaseManager(str(tmp_path))

    async def fake_get_all(_self):
        """返回已移除后端类型的知识库记录。"""
        return [SimpleNamespace(kb_id="kb_legacy", kb_type="removed-backend")]

    monkeypatch.setattr(
        "copiaclaw.repositories.knowledge_base_repository.KnowledgeBaseRepository.get_all",
        fake_get_all,
    )

    with pytest.raises(RuntimeError, match="removed-backend:unsupported"):
        await manager.initialize()
