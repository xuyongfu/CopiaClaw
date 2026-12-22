"""KnowledgeBaseRepository 缓存一致性单元测试：覆盖写操作缓存失效顺序、锁保护、失败中止与行锁内并发合并。"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
import copiaclaw.repositories.knowledge_base_repository as repository_module
from copiaclaw.repositories.knowledge_base_repository import KnowledgeBaseRepository

pytestmark = pytest.mark.unit


class _FakeResult:
    """提供 scalar_one_or_none 返回预置行的假查询结果。"""
    def __init__(self, row):
        """保存待返回行。"""
        self.row = row

    def scalar_one_or_none(self):
        """返回预置行供仓储查询断言使用。"""
        return self.row


class _FakeSession:
    """内存假会话，记录添加/删除/语句及共享事件序列，并返回预置行。"""
    def __init__(self, row=None, events=None):
        """初始化行、写操作记录与事件列表。"""
        self.row = row
        self.added = []
        self.deleted = []
        self.events = events if events is not None else []
        self.statements = []

    def add(self, row):
        """记录被添加的行。"""
        self.added.append(row)

    async def execute(self, statement):
        """记录执行的语句并返回 _FakeResult。"""
        self.statements.append(statement)
        return _FakeResult(self.row)

    async def delete(self, row):
        """记录被删除的行。"""
        self.deleted.append(row)


def _patch_session(monkeypatch, session: _FakeSession):
    """将 pg_manager 会话上下文替换为围绕假会话记录事务开始/提交事件的替身。"""
    @asynccontextmanager
    async def fake_session_context():
        """记录 transaction_open、交出会话并在退出时记录 transaction_commit。"""
        session.events.append("transaction_open")
        yield session
        session.events.append("transaction_commit")

    monkeypatch.setattr(repository_module.pg_manager, "get_async_session_context", fake_session_context)


def _patch_cache_lock(monkeypatch, events: list[str]):
    """将 KB 配置缓存锁替换为记录 lock_acquired/lock_released 事件的替身。"""
    @asynccontextmanager
    async def fake_cache_lock(_kb_id: str):
        """记录获取与释放缓存锁事件并让出临界区。"""
        events.append("lock_acquired")
        yield
        events.append("lock_released")

    monkeypatch.setattr(repository_module, "kb_config_cache_lock", fake_cache_lock)


@pytest.mark.asyncio
async def test_update_invalidates_cache_before_database_commit(monkeypatch):
    """验证 update 在缓存锁内先失效缓存再提交数据库修改，并返回更新后的同一行对象。"""
    events = []
    row = SimpleNamespace(kb_id="kb_1", name="Old")
    session = _FakeSession(row, events)
    _patch_session(monkeypatch, session)
    _patch_cache_lock(monkeypatch, events)

    async def fake_delete_cached(_kb_id: str):
        """记录缓存失效事件。"""
        events.append("cache_invalidated")

    monkeypatch.setattr(repository_module, "delete_cached_kb_config", fake_delete_cached)

    result = await KnowledgeBaseRepository().update("kb_1", {"name": "New"})

    assert result is row
    assert row.name == "New"
    assert events == [
        "lock_acquired",
        "cache_invalidated",
        "transaction_open",
        "transaction_commit",
        "lock_released",
    ]


@pytest.mark.asyncio
async def test_cache_invalidation_failure_aborts_before_database_update(monkeypatch):
    """验证缓存失效失败时在开启数据库事务前中止并保留原记录。"""
    events = []
    row = SimpleNamespace(kb_id="kb_1", name="Old")
    session = _FakeSession(row, events)
    _patch_session(monkeypatch, session)
    _patch_cache_lock(monkeypatch, events)

    async def fail_delete_cached(_kb_id: str):
        """抛出 ConnectionError 模拟缓存不可用。"""
        raise ConnectionError("redis unavailable")

    monkeypatch.setattr(repository_module, "delete_cached_kb_config", fail_delete_cached)

    with pytest.raises(ConnectionError, match="redis unavailable"):
        await KnowledgeBaseRepository().update("kb_1", {"name": "New"})

    assert row.name == "Old"
    assert events == ["lock_acquired"]


@pytest.mark.asyncio
async def test_delete_holds_cache_lock_through_database_commit(monkeypatch):
    """验证 delete 在缓存锁内先失效缓存再删除记录，锁持续覆盖数据库提交。"""
    events = []
    row = SimpleNamespace(kb_id="kb_1")
    session = _FakeSession(row, events)
    _patch_session(monkeypatch, session)
    _patch_cache_lock(monkeypatch, events)

    async def fake_delete_cached(_kb_id: str):
        """记录缓存失效事件。"""
        events.append("cache_invalidated")

    monkeypatch.setattr(repository_module, "delete_cached_kb_config", fake_delete_cached)

    await KnowledgeBaseRepository().delete("kb_1")

    assert session.deleted == [row]
    assert events == [
        "lock_acquired",
        "cache_invalidated",
        "transaction_open",
        "transaction_commit",
        "lock_released",
    ]


@pytest.mark.asyncio
async def test_merge_query_params_options_preserves_concurrent_partial_updates(monkeypatch):
    """验证并发合并 query_params.options 时持有行锁与缓存锁，两次部分更新均被保留。"""
    row = SimpleNamespace(kb_id="kb_1", query_params={"options": {}})
    sessions = []

    @asynccontextmanager
    async def fake_session_context():
        """为每次调用创建并记录独立假会话。"""
        session = _FakeSession(row)
        sessions.append(session)
        yield session

    lock = asyncio.Lock()

    @asynccontextmanager
    async def fake_cache_lock(_kb_id: str):
        """使用共享异步锁串行化并发调用。"""
        async with lock:
            yield

    async def fake_delete_cached(_kb_id: str):
        """无操作缓存失效替身。"""
        return None

    monkeypatch.setattr(repository_module.pg_manager, "get_async_session_context", fake_session_context)
    monkeypatch.setattr(repository_module, "kb_config_cache_lock", fake_cache_lock)
    monkeypatch.setattr(repository_module, "delete_cached_kb_config", fake_delete_cached)

    await asyncio.gather(
        KnowledgeBaseRepository().merge_query_params_options("kb_1", {"top_k": 5}),
        KnowledgeBaseRepository().merge_query_params_options("kb_1", {"use_reranker": True}),
    )

    assert row.query_params == {"options": {"top_k": 5, "use_reranker": True}}
    assert all("FOR UPDATE" in str(session.statements[0]) for session in sessions)


@pytest.mark.asyncio
async def test_refresh_stats_preserves_concurrent_additional_params(monkeypatch):
    """验证 refresh_stats 在行锁内刷新 stats 时保留 additional_params 中的其他字段。"""
    row = SimpleNamespace(kb_id="kb_1", additional_params={"graph_build_config": {"locked": True}})
    session = _FakeSession(row)
    _patch_session(monkeypatch, session)
    _patch_cache_lock(monkeypatch, [])

    from unittest.mock import AsyncMock

    monkeypatch.setattr(
        "copiaclaw.repositories.knowledge_file_repository.KnowledgeFileRepository.query_kb_file_stats",
        AsyncMock(return_value={"file_count": 3}),
    )
    result = await KnowledgeBaseRepository().refresh_stats("kb_1")

    assert result is row
    assert row.additional_params == {
        "graph_build_config": {"locked": True},
        "stats": {"file_count": 3},
    }
    assert "FOR UPDATE" in str(session.statements[0])
