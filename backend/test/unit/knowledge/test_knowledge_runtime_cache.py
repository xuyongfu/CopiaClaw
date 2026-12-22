"""知识库运行时配置缓存测试：覆盖 Redis 命中绕过 PostgreSQL、miss 回填、锁内二次校验、Redis 故障回源及每次检索刷新运行时配置。"""
from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError
from copiaclaw.knowledge.manager import KnowledgeBaseManager

pytestmark = pytest.mark.unit


class _FakeKnowledgeBase:
    """支持 aquery/build_search_output 的知识库执行器桩，记录检索调用参数与配置快照。"""
    kb_type = "milvus"

    def __init__(self):
        """初始化检索调用记录。"""
        self.queries = []

    async def aquery(self, query: str, kb_id: str, **options):
        """记录 query、kb_id、选项与 config，并返回固定命中结果。"""
        config = options.pop("config")
        self.queries.append((query, kb_id, options, config))
        return [{"content": "matched"}]

    def build_search_output(self, kb_id: str, results: list[dict]) -> dict:
        """将 kb_id 与结果列表包装为搜索输出。"""
        return {"kb_id": kb_id, "results": results}

    @staticmethod
    def normalize_additional_params(params):
        """原样返回 additional_params，None 视为空字典。"""
        return params or {}

    @staticmethod
    def get_default_query_params(_kb_id: str):
        """返回空的默认查询参数结构。"""
        return {"options": {}}


def _patch_supported_type(monkeypatch):
    """让知识库工厂仅认为 milvus 类型受支持。"""
    monkeypatch.setattr(
        "copiaclaw.knowledge.manager.KnowledgeBaseFactory.is_type_supported",
        classmethod(lambda cls, kb_type: kb_type == "milvus"),
    )


def _kb_row(*, name: str = "Knowledge", query_params: dict | None = None):
    """构造知识库配置行快照，默认 query_params 为 top_k=5。"""
    return SimpleNamespace(
        kb_id="kb_1",
        name=name,
        description="Description",
        kb_type="milvus",
        embedding_model_spec="provider:embedding",
        llm_model_spec=None,
        query_params=query_params or {"options": {"top_k": 5}},
        additional_params={"chunking": {"preset_id": "general"}},
        created_at=None,
    )


@pytest.mark.asyncio
async def test_retrieve_uses_cached_config_without_postgres(monkeypatch, tmp_path):
    """缓存命中时直接使用缓存配置执行检索，不访问 PostgreSQL，并将请求参数与缓存查询参数分离传递。"""
    manager = KnowledgeBaseManager(str(tmp_path))
    fake_kb = _FakeKnowledgeBase()
    _patch_supported_type(monkeypatch)
    cached = {
        "kb_id": "kb_1",
        "kb_type": "milvus",
        "embedding_model_spec": "provider:embedding",
        "query_params": {"options": {"top_k": 3}},
        "additional_params": {
            "chunking": {"preset_id": "general"},
            "stats": {"file_count": 10},
        },
    }

    async def fake_get_cached(kb_id: str):
        """返回预置缓存配置并断言 kb_id。"""
        assert kb_id == "kb_1"
        return cached

    async def fail_postgres(_self, _kb_id: str):
        """缓存命中时访问 PostgreSQL 即断言失败。"""
        raise AssertionError("Redis 命中时不应查询 PostgreSQL")

    monkeypatch.setattr("copiaclaw.knowledge.manager.get_cached_kb_config", fake_get_cached)
    monkeypatch.setattr(
        "copiaclaw.repositories.knowledge_base_repository.KnowledgeBaseRepository.get_by_kb_id",
        fail_postgres,
    )
    monkeypatch.setattr(manager, "_get_or_create_kb_instance", AsyncMock(return_value=fake_kb))

    result = await manager.retrieve("kb_1", "hello", top_k=2)

    assert result == {"kb_id": "kb_1", "results": [{"content": "matched"}]}
    assert fake_kb.queries[0][:3] == ("hello", "kb_1", {"agent_call": True, "top_k": 2})
    config = fake_kb.queries[0][3]
    assert config.embedding_model_spec == "provider:embedding"
    assert config.query_options == {"top_k": 3}
    assert "stats" not in config.additional_params
    assert not hasattr(fake_kb, "_runtime_configs")


@pytest.mark.asyncio
async def test_retrieve_falls_back_to_postgres_and_populates_cache(monkeypatch, tmp_path):
    """缓存 miss 时回源 PostgreSQL 并用行数据回填缓存，使用行内 query_params 执行检索。"""
    manager = KnowledgeBaseManager(str(tmp_path))
    fake_kb = _FakeKnowledgeBase()
    _patch_supported_type(monkeypatch)
    row = _kb_row()
    cached_payloads = []

    async def fake_get_cached(_kb_id: str):
        """模拟缓存 miss。"""
        return None

    async def fake_get_by_kb_id(_self, kb_id: str):
        """返回预置知识库配置行。"""
        assert kb_id == "kb_1"
        return row

    async def fake_cache_row(cached_row):
        """记录被回填缓存的配置行。"""
        cached_payloads.append(cached_row)

    @asynccontextmanager
    async def fake_cache_lock(kb_id: str):
        """数据库配置缓存锁的异步上下文管理器桩。"""
        assert kb_id == "kb_1"
        yield

    monkeypatch.setattr("copiaclaw.knowledge.manager.get_cached_kb_config", fake_get_cached)
    monkeypatch.setattr("copiaclaw.knowledge.manager.cache_kb_config", fake_cache_row)
    monkeypatch.setattr("copiaclaw.knowledge.manager.kb_config_cache_lock", fake_cache_lock)
    monkeypatch.setattr(
        "copiaclaw.repositories.knowledge_base_repository.KnowledgeBaseRepository.get_by_kb_id",
        fake_get_by_kb_id,
    )
    monkeypatch.setattr(manager, "_get_or_create_kb_instance", AsyncMock(return_value=fake_kb))

    result = await manager.retrieve("kb_1", "hello")

    assert result["kb_id"] == "kb_1"
    assert cached_payloads == [row]
    assert fake_kb.queries[0][3].query_options == {"top_k": 5}


@pytest.mark.asyncio
async def test_cache_miss_rechecks_snapshot_after_acquiring_lock(monkeypatch, tmp_path):
    """获取缓存锁后再次检查缓存，若已有新值则直接使用而不回源 PostgreSQL。"""
    manager = KnowledgeBaseManager(str(tmp_path))
    fake_kb = _FakeKnowledgeBase()
    _patch_supported_type(monkeypatch)
    snapshots = [
        None,
        {
            "kb_id": "kb_1",
            "kb_type": "milvus",
            "embedding_model_spec": "provider:embedding",
            "query_params": {"options": {"top_k": 8}},
            "additional_params": {},
        },
    ]
    lock_events = []

    async def fake_get_cached(_kb_id: str):
        """依次返回 miss 与锁内读到的缓存快照。"""
        return snapshots.pop(0)

    @asynccontextmanager
    async def fake_cache_lock(kb_id: str):
        """记录锁进入/退出事件。"""
        lock_events.append(("enter", kb_id))
        yield
        lock_events.append(("exit", kb_id))

    async def fail_postgres(_self, _kb_id: str):
        """锁内命中缓存时访问 PostgreSQL 即断言失败。"""
        raise AssertionError("锁内缓存已有新值时不应回源 PostgreSQL")

    monkeypatch.setattr("copiaclaw.knowledge.manager.get_cached_kb_config", fake_get_cached)
    monkeypatch.setattr("copiaclaw.knowledge.manager.kb_config_cache_lock", fake_cache_lock)
    monkeypatch.setattr(
        "copiaclaw.repositories.knowledge_base_repository.KnowledgeBaseRepository.get_by_kb_id",
        fail_postgres,
    )
    monkeypatch.setattr(manager, "_get_or_create_kb_instance", AsyncMock(return_value=fake_kb))

    config = await manager.get_kb_config("kb_1")

    assert config.query_options == {"top_k": 8}
    assert lock_events == [("enter", "kb_1"), ("exit", "kb_1")]


@pytest.mark.asyncio
async def test_cache_lock_connection_failure_reads_postgres_without_refill(monkeypatch, tmp_path):
    """缓存锁连接 Redis 失败时降级读取 PostgreSQL，且不尝试回填缓存。"""
    manager = KnowledgeBaseManager(str(tmp_path))
    fake_kb = _FakeKnowledgeBase()
    _patch_supported_type(monkeypatch)
    row = _kb_row(query_params={"options": {"top_k": 9}})

    async def fake_get_cached(_kb_id: str):
        """模拟缓存 miss。"""
        return None

    @asynccontextmanager
    async def fail_cache_lock(_kb_id: str):
        """模拟获取缓存锁时 Redis 连接失败。"""
        raise RedisConnectionError("redis unavailable")
        yield

    async def fake_get_by_kb_id(_self, _kb_id: str):
        """返回预置知识库配置行。"""
        return row

    async def fail_cache_row(_row):
        """Redis 故障场景下回填缓存即断言失败。"""
        raise AssertionError("Redis 故障回源时不应尝试回填缓存")

    monkeypatch.setattr("copiaclaw.knowledge.manager.get_cached_kb_config", fake_get_cached)
    monkeypatch.setattr("copiaclaw.knowledge.manager.kb_config_cache_lock", fail_cache_lock)
    monkeypatch.setattr("copiaclaw.knowledge.manager.cache_kb_config", fail_cache_row)
    monkeypatch.setattr(
        "copiaclaw.repositories.knowledge_base_repository.KnowledgeBaseRepository.get_by_kb_id",
        fake_get_by_kb_id,
    )
    monkeypatch.setattr(manager, "_get_or_create_kb_instance", AsyncMock(return_value=fake_kb))

    config = await manager.get_kb_config("kb_1")

    assert config.query_options == {"top_k": 9}


@pytest.mark.asyncio
async def test_retrieve_refreshes_runtime_config_on_each_call(monkeypatch, tmp_path):
    """每次 retrieve 都读取最新缓存配置并刷新执行器配置，而不是缓存首次配置。"""
    manager = KnowledgeBaseManager(str(tmp_path))
    fake_kb = _FakeKnowledgeBase()
    _patch_supported_type(monkeypatch)
    snapshots = [
        {
            "kb_id": "kb_1",
            "kb_type": "milvus",
            "embedding_model_spec": "provider:embedding",
            "query_params": {"options": {"top_k": 3}},
            "additional_params": {},
        },
        {
            "kb_id": "kb_1",
            "kb_type": "milvus",
            "embedding_model_spec": "provider:embedding",
            "query_params": {"options": {"top_k": 8}},
            "additional_params": {},
        },
    ]

    async def fake_get_cached(_kb_id: str):
        """依次返回两次不同的缓存快照。"""
        return snapshots.pop(0)

    monkeypatch.setattr("copiaclaw.knowledge.manager.get_cached_kb_config", fake_get_cached)
    monkeypatch.setattr(manager, "_get_or_create_kb_instance", AsyncMock(return_value=fake_kb))

    await manager.retrieve("kb_1", "first")
    await manager.retrieve("kb_1", "second")

    assert fake_kb.queries[0][3].query_options == {"top_k": 3}
    assert fake_kb.queries[1][3].query_options == {"top_k": 8}
