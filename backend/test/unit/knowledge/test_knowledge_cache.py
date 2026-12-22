"""知识库配置缓存测试：覆盖 Redis 读写往返、失败返回 miss、按 kb 加锁及删除失败可见性。"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import copiaclaw.knowledge.cache as cache_module

pytestmark = pytest.mark.unit


class _FakeRedis:
    """内存版异步 Redis 桩，记录写入数据、过期设置与 lock 调用。"""
    def __init__(self):
        """初始化数据字典、锁调用记录与过期信息。"""
        self.data = {}
        self.locks = []

    async def get(self, key: str):
        """返回已写入的字符串值。"""
        return self.data.get(key)

    async def set(self, key: str, value: str, *, ex: int):
        """写入键值并记录过期时间参数。"""
        self.data[key] = value
        self.expires = (key, ex)

    async def delete(self, key: str):
        """删除指定键。"""
        self.data.pop(key, None)

    def lock(self, key: str, *, timeout: int, blocking_timeout: int):
        """记录锁参数并返回异步上下文管理器桩。"""
        self.locks.append((key, timeout, blocking_timeout))
        return _FakeLock()


class _FakeLock:
    """无阻塞的异步锁上下文管理器桩。"""
    async def __aenter__(self):
        """进入上下文并返回自身。"""
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        """退出上下文且不吞异常。"""
        return False


def _row():
    """构造知识库配置行快照，含 query_params 与 additional_params。"""
    return SimpleNamespace(
        kb_id="kb_1",
        name="Knowledge",
        description="Description",
        kb_type="milvus",
        embedding_model_spec="provider:embedding",
        llm_model_spec=None,
        query_params={"options": {"top_k": 5}},
        additional_params={
            "chunking": {"preset_id": "general"},
            "stats": {"file_count": 3},
        },
        created_at=None,
    )


@pytest.mark.asyncio
async def test_cache_round_trip(monkeypatch):
    """cache_kb_config 写入精简快照（去除 stats）并设置 TTL，get_cached_kb_config 能读回一致配置。"""
    redis = _FakeRedis()
    monkeypatch.setattr(cache_module, "get_async_redis_client", lambda: _async_value(redis))

    await cache_module.cache_kb_config(_row())
    snapshot = await cache_module.get_cached_kb_config("kb_1")

    assert set(snapshot) == {
        "kb_id",
        "kb_type",
        "embedding_model_spec",
        "query_params",
        "additional_params",
    }
    assert snapshot["query_params"] == {"options": {"top_k": 5}}
    assert "stats" not in snapshot["additional_params"]
    key = f"{cache_module.KNOWLEDGE_BASE_CACHE_KEY_PREFIX}kb_1"
    assert json.loads(redis.data[key])["kb_type"] == "milvus"
    assert redis.expires == (key, cache_module.KNOWLEDGE_BASE_CACHE_TTL_SECONDS)


@pytest.mark.asyncio
async def test_cache_read_failure_returns_miss(monkeypatch):
    """Redis 客户端获取失败时缓存读取按 miss 处理并返回 None。"""
    async def fail_client():
        """模拟获取 Redis 客户端时连接失败。"""
        raise ConnectionError("redis unavailable")

    monkeypatch.setattr(cache_module, "get_async_redis_client", fail_client)

    assert await cache_module.get_cached_kb_config("kb_1") is None


@pytest.mark.asyncio
async def test_cache_lock_uses_kb_scoped_key(monkeypatch):
    """kb_config_cache_lock 使用按 kb 隔离的锁键及配置的超时与等待参数。"""
    redis = _FakeRedis()
    monkeypatch.setattr(cache_module, "get_async_redis_client", lambda: _async_value(redis))

    async with cache_module.kb_config_cache_lock("kb_1"):
        pass

    assert redis.locks == [
        (
            f"{cache_module.KNOWLEDGE_BASE_CACHE_KEY_PREFIX}kb_1:lock",
            cache_module.KNOWLEDGE_BASE_CACHE_LOCK_TIMEOUT_SECONDS,
            cache_module.KNOWLEDGE_BASE_CACHE_LOCK_WAIT_SECONDS,
        )
    ]


@pytest.mark.asyncio
async def test_cache_delete_failure_is_visible(monkeypatch):
    """缓存删除遇到 Redis 连接错误时异常向上抛出，不静默吞掉。"""
    async def fail_client():
        """模拟获取 Redis 客户端时连接失败。"""
        raise ConnectionError("redis unavailable")

    monkeypatch.setattr(cache_module, "get_async_redis_client", fail_client)

    with pytest.raises(ConnectionError, match="redis unavailable"):
        await cache_module.delete_cached_kb_config("kb_1")


async def _async_value(value):
    """返回已完成的 awaitable 值，用于同步桩构造异步客户端。"""
    return value
