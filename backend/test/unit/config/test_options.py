"""覆盖系统选项的模型默认值、数据库/Redis 缓存读取语义与缓存失效版本契约。"""
from __future__ import annotations

import json

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from copiaclaw.config import options
from copiaclaw.storage.postgres.models_business import Base


@pytest.mark.parametrize("key", ["default_model", "fast_model"])
def test_system_chat_model_defaults_to_deepseek_flash(key):
    """未配置的对话与快速模型使用硅基流动 DeepSeek Flash。"""
    assert options.system_options.resolve({})[key] == "siliconflow-cn:deepseek-ai/DeepSeek-V4-Flash"


@pytest.mark.parametrize("key", ["default_model", "fast_model"])
def test_system_chat_model_preserves_saved_selection(key):
    """默认值更新不覆盖管理员已保存的模型选择。"""
    saved_model = "siliconflow-cn:Pro/MiniMaxAI/MiniMax-M2.5"
    assert options.system_options.resolve({key: saved_model})[key] == saved_model


class FakeRedis:
    """内存版 Redis，模拟选项缓存所需的 get/set/delete/incr 与两段 Lua 脚本语义。"""
    def __init__(self):
        """初始化空的内存键值存储。"""
        self.values: dict[str, str] = {}

    async def get(self, key: str):
        """按 key 读取缓存值，不存在时返回 None。"""
        return self.values.get(key)

    async def set(self, key: str, value: str, nx: bool = False, **_kwargs):
        """写入缓存值；nx 为真且 key 已存在时保持原值。"""
        if not nx or key not in self.values:
            self.values[key] = value

    async def delete(self, key: str):
        """删除指定缓存 key。"""
        self.values.pop(key, None)

    async def incr(self, key: str):
        """把字符串计数自增 1，缺失时从 0 开始。"""
        value = int(self.values.get(key, "0")) + 1
        self.values[key] = str(value)
        return value

    async def eval(self, script: str, _numkeys: int, *args):
        """按脚本内容区分失效脚本与版本校验写入脚本，保持与生产 Lua 相同的行为。"""
        if "INCR" in script:
            version_key, cache_key = args
            await self.incr(version_key)
            await self.delete(cache_key)
            return 1
        version_key, cache_key, version, value, _ttl = args
        if self.values.get(version_key, "0") == str(version):
            self.values[cache_key] = value
            return "OK"
        return None


@pytest_asyncio.fixture
async def db_session():
    """提供创建了业务表结构的独立内存 SQLite 会话，并在测试结束后释放引擎。"""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    async with async_sessionmaker(engine, expire_on_commit=False)() as session:
        yield session
    await engine.dispose()


@pytest.mark.asyncio
async def test_explicit_session_reads_database_instead_of_shared_cache(db_session, monkeypatch):
    """传入 session 的读取绕过共享缓存，返回数据库中最新写入的选项值。"""
    fake_redis = FakeRedis()
    cache_key = f"{options.OPTION_CACHE_PREFIX}{options.system_options.key}"
    fake_redis.values[cache_key] = json.dumps({"default_model": "cached:model"})
    monkeypatch.setattr(options, "get_async_redis_client", lambda: _async_value(fake_redis))
    await options.ensure_options_in_db(db_session)
    await options.update_option_value(
        db_session,
        options.system_options.key,
        {"default_model": "database:model"},
        "tester",
    )

    values = await options.system_options.get(db_session)

    assert values["default_model"] == "database:model"


@pytest.mark.asyncio
async def test_implicit_option_read_uses_shared_cache(monkeypatch):
    """不传 session 的读取命中 Redis 共享缓存，不访问数据库。"""
    fake_redis = FakeRedis()
    cache_key = f"{options.OPTION_CACHE_PREFIX}{options.system_options.key}"
    fake_redis.values[cache_key] = json.dumps({"default_model": "cached:model"})
    monkeypatch.setattr(options, "get_async_redis_client", lambda: _async_value(fake_redis))

    values = await options.system_options.get()

    assert values["default_model"] == "cached:model"


@pytest.mark.asyncio
async def test_sensitive_option_does_not_use_redis(db_session, monkeypatch):
    """敏感选项（含 API key）读取数据库且不向 Redis 写入任何缓存。"""
    fake_redis = FakeRedis()
    monkeypatch.setattr(options, "get_async_redis_client", lambda: _async_value(fake_redis))
    await options.ensure_options_in_db(db_session)
    await options.update_option_value(
        db_session,
        options.mineru_official_api_opts.key,
        {"api_key": "database-secret"},
        "tester",
    )

    values = await options.mineru_official_api_opts.get(db_session)

    assert values["api_key"] == "database-secret"
    assert fake_redis.values == {}


@pytest.mark.asyncio
async def test_invalidate_option_cache_removes_cached_value(monkeypatch):
    """失效操作会删除对应选项的共享缓存键。"""
    fake_redis = FakeRedis()
    key = f"{options.OPTION_CACHE_PREFIX}{options.system_options.key}"
    fake_redis.values[key] = "{}"
    monkeypatch.setattr(options, "get_async_redis_client", lambda: _async_value(fake_redis))

    await options.invalidate_option_cache(options.system_options.key)

    assert key not in fake_redis.values


@pytest.mark.asyncio
async def test_stale_database_read_does_not_refill_invalidated_cache(monkeypatch):
    """持有旧缓存版本的读取在失效后不能回填缓存，避免复活陈旧值。"""
    fake_redis = FakeRedis()
    monkeypatch.setattr(options, "get_async_redis_client", lambda: _async_value(fake_redis))
    version = await options._load_cache_version(options.system_options.key)

    await options.invalidate_option_cache(options.system_options.key)
    await options._save_cached_value(options.system_options.key, {"default_model": "stale:model"}, version)

    cache_key = f"{options.OPTION_CACHE_PREFIX}{options.system_options.key}"
    assert cache_key not in fake_redis.values


@pytest.mark.asyncio
async def test_first_implicit_option_read_initializes_cache_version(monkeypatch):
    """首次隐式读取从版本 0 开始，并能成功写入缓存值。"""
    fake_redis = FakeRedis()
    monkeypatch.setattr(options, "get_async_redis_client", lambda: _async_value(fake_redis))

    version = await options._load_cache_version(options.system_options.key)
    await options._save_cached_value(options.system_options.key, {"default_model": "first:model"}, version)

    cache_key = f"{options.OPTION_CACHE_PREFIX}{options.system_options.key}"
    assert version == "0"
    assert json.loads(fake_redis.values[cache_key]) == {"default_model": "first:model"}


async def _async_value(value):
    """把同步获取的假客户端包装成可 await 的结果，供 monkeypatch 替换依赖。"""
    return value
