"""覆盖 Redis 连接管理契约：容量配置校验、客户端创建与 ping 失败关闭、共享异步客户端缓存，以及 ARQ 连接池容量传递。"""
from __future__ import annotations

import pytest
import copiaclaw.storage.redis.manager as redis_manager
from copiaclaw.storage.redis import RedisConfig

pytestmark = pytest.mark.unit


class _FakeSyncRedis:
    """同步 Redis 客户端桩，记录 ping 次数、可选 ping 异常与关闭状态。"""
    def __init__(self, *, ping_error: Exception | None = None):
        """初始化 ping 计数、错误注入与关闭标记。"""
        self.ping_error = ping_error
        self.ping_calls = 0
        self.closed = False

    def ping(self):
        """计数并按配置抛错。"""
        self.ping_calls += 1
        if self.ping_error is not None:
            raise self.ping_error

    def close(self):
        """标记客户端已关闭。"""
        self.closed = True


class _FakeAsyncRedis:
    """异步 Redis 客户端桩，记录 ping 次数、可选异常与 aclose 状态。"""
    def __init__(self, *, ping_error: Exception | None = None):
        """初始化 ping 计数、错误注入与关闭标记。"""
        self.ping_error = ping_error
        self.ping_calls = 0
        self.closed = False

    async def ping(self):
        """异步计数并按配置抛错。"""
        self.ping_calls += 1
        if self.ping_error is not None:
            raise self.ping_error

    async def aclose(self):
        """标记异步客户端已关闭。"""
        self.closed = True


def test_redis_config_reads_connection_capacity(monkeypatch: pytest.MonkeyPatch):
    """验证 RedisConfig.from_env 读取连接池容量。"""
    monkeypatch.setenv("REDIS_MAX_CONNECTIONS", "128")

    assert RedisConfig.from_env().max_connections == 128


@pytest.mark.parametrize("value", ["", "invalid", "0", "-1"])
def test_redis_config_rejects_invalid_connection_capacity(
    monkeypatch: pytest.MonkeyPatch,
    value: str,
):
    """验证空值、非法、0 与负数容量被拒绝并指明环境变量。"""
    monkeypatch.setenv("REDIS_MAX_CONNECTIONS", value)

    with pytest.raises(RuntimeError, match="REDIS_MAX_CONNECTIONS"):
        RedisConfig.from_env()


def test_create_sync_redis_client_uses_config_and_pings(monkeypatch: pytest.MonkeyPatch):
    """验证同步客户端按配置 URL 与解码选项创建并执行一次 ping。"""
    redis = pytest.importorskip("redis")
    fake_client = _FakeSyncRedis()
    captured: dict = {}

    def fake_from_url(url: str, **kwargs):
        """记录创建参数并返回同步客户端桩。"""
        captured["url"] = url
        captured["kwargs"] = kwargs
        return fake_client

    monkeypatch.setattr(redis, "from_url", fake_from_url)

    client = redis_manager.create_sync_redis_client(
        RedisConfig(
            url="redis://redis:6379/1",
            max_connections=7,
            decode_responses=True,
            socket_timeout=0.2,
            socket_connect_timeout=0.3,
        )
    )

    assert client is fake_client
    assert fake_client.ping_calls == 1
    assert captured["url"] == "redis://redis:6379/1"
    assert captured["kwargs"]["decode_responses"] is True


def test_create_sync_redis_client_closes_on_ping_failure(monkeypatch: pytest.MonkeyPatch):
    """验证 ping 失败时抛出脱敏连接错误并关闭客户端。"""
    redis = pytest.importorskip("redis")
    fake_client = _FakeSyncRedis(ping_error=RuntimeError("redis unavailable"))
    monkeypatch.setattr(redis, "from_url", lambda *args, **kwargs: fake_client)

    with pytest.raises(RuntimeError) as exc_info:
        redis_manager.create_sync_redis_client(RedisConfig(url="redis://:secret@redis:6379/0"))

    assert "secret" not in str(exc_info.value)
    assert "Redis connection failed" in str(exc_info.value)
    assert fake_client.closed is True


def test_sync_redis_client_closes_after_context(monkeypatch: pytest.MonkeyPatch):
    """验证同步客户端上下文退出后关闭连接。"""
    fake_client = _FakeSyncRedis()
    monkeypatch.setattr(redis_manager, "create_sync_redis_client", lambda *args, **kwargs: fake_client)

    with redis_manager.sync_redis_client(RedisConfig(url="redis://redis:6379/1")) as client:
        assert client is fake_client

    assert fake_client.closed is True


@pytest.mark.asyncio
async def test_create_async_redis_client_closes_on_ping_failure(monkeypatch: pytest.MonkeyPatch):
    """验证异步客户端 ping 失败时抛出脱敏错误并 aclose。"""
    redis_asyncio = pytest.importorskip("redis.asyncio")
    fake_client = _FakeAsyncRedis(ping_error=RuntimeError("redis unavailable"))
    monkeypatch.setattr(redis_asyncio.Redis, "from_url", staticmethod(lambda *args, **kwargs: fake_client))

    with pytest.raises(RuntimeError) as exc_info:
        await redis_manager.create_async_redis_client(RedisConfig(url="redis://:secret@redis:6379/0"))

    assert "secret" not in str(exc_info.value)
    assert "Redis connection failed" in str(exc_info.value)
    assert fake_client.closed is True


@pytest.mark.asyncio
async def test_get_async_redis_client_caches_and_closes_client(monkeypatch: pytest.MonkeyPatch):
    """验证共享异步客户端只创建一次，关闭后清理。"""
    fake_client = _FakeAsyncRedis()
    create_calls = 0

    async def fake_create_async_client(config: RedisConfig | None = None):
        """断言请求配置并计数，返回共享客户端桩。"""
        nonlocal create_calls
        assert config and config.url == "redis://redis:6379/2"
        create_calls += 1
        return fake_client

    monkeypatch.setattr(redis_manager, "_async_redis_client", None)
    monkeypatch.setattr(redis_manager, "_async_redis_lock", None)
    monkeypatch.setattr(redis_manager, "create_async_redis_client", fake_create_async_client)

    client_1 = await redis_manager.get_async_redis_client(RedisConfig(url="redis://redis:6379/2"))
    client_2 = await redis_manager.get_async_redis_client(RedisConfig(url="redis://redis:6379/2"))
    await redis_manager.close_async_redis_client()

    assert client_1 is fake_client
    assert client_2 is fake_client
    assert create_calls == 1
    assert fake_client.closed is True


def test_get_arq_redis_settings_preserves_connection_capacity():
    """验证 ARQ RedisSettings 保留数据库索引与最大连接数。"""
    settings = redis_manager.get_arq_redis_settings(RedisConfig(url="redis://redis:6379/2", max_connections=7))

    assert settings.database == 2
    assert settings.max_connections == 7


@pytest.mark.asyncio
async def test_create_arq_redis_pool_uses_configured_connection_capacity(monkeypatch: pytest.MonkeyPatch):
    """验证 ARQ 连接池使用配置的数据库与连接容量。"""
    arq_connections = pytest.importorskip("arq.connections")
    captured = {}

    async def fake_create_pool(settings):
        """捕获 ARQ 设置并返回占位池。"""
        captured["settings"] = settings
        return "pool"

    monkeypatch.setattr(arq_connections, "create_pool", fake_create_pool)

    pool = await redis_manager.create_arq_redis_pool(RedisConfig(url="redis://redis:6379/3", max_connections=11))

    assert pool == "pool"
    assert captured["settings"].database == 3
    assert captured["settings"].max_connections == 11
