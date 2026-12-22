"""覆盖 PostgresManager 的 LangGraph checkpoint 初始化契约：连接池坏连接检测、容量环境变量、advisory lock 串行与解锁失败时丢弃连接。"""
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from copiaclaw.storage.postgres import manager as manager_module
from copiaclaw.storage.postgres.manager import PostgresManager


def test_langgraph_pool_checks_connections_before_checkout(monkeypatch):
    """Checkpoint 连接池必须淘汰 PostgreSQL 重启后留下的坏连接。"""
    captured = {}

    class Pool:
        """捕获构造参数并模拟带 check_connection 的异步连接池。"""
        @staticmethod
        async def check_connection(_connection):
            """作为 pool check 回调占位，供断言身份传递。"""
            return None

        def __init__(self, **kwargs):
            """记录连接池构造关键字参数。"""
            captured.update(kwargs)

    monkeypatch.setenv("POSTGRES_URL", "postgresql+asyncpg://user:pass@postgres/copiaclaw")
    monkeypatch.setattr(manager_module, "AsyncConnectionPool", Pool)
    monkeypatch.setattr(manager_module, "create_async_engine", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(manager_module, "async_sessionmaker", lambda **_kwargs: object())

    manager = object.__new__(PostgresManager)
    manager.__init__()

    manager.initialize()

    assert captured["check"] is Pool.check_connection


def test_postgres_pool_capacity_uses_environment(monkeypatch):
    """SQLAlchemy 与 LangGraph 连接池容量必须由部署配置拥有。"""
    engine_options = {}
    pool_options = {}

    class Pool:
        """记录连接池构造参数并模拟 check 回调。"""
        @staticmethod
        async def check_connection(_connection):
            """作为 check 回调占位。"""
            return None

        def __init__(self, **kwargs):
            """记录连接池容量与超时参数。"""
            pool_options.update(kwargs)

    monkeypatch.setenv("POSTGRES_URL", "postgresql+asyncpg://user:pass@postgres/copiaclaw")
    monkeypatch.setenv("POSTGRES_POOL_SIZE", "120")
    monkeypatch.setenv("POSTGRES_MAX_OVERFLOW", "30")
    monkeypatch.setenv("POSTGRES_POOL_TIMEOUT_SECONDS", "60")
    monkeypatch.setenv("LANGGRAPH_POSTGRES_POOL_SIZE", "60")
    monkeypatch.setenv("LANGGRAPH_POSTGRES_POOL_TIMEOUT_SECONDS", "60")
    monkeypatch.setattr(
        manager_module,
        "create_async_engine",
        lambda *_args, **kwargs: engine_options.update(kwargs) or object(),
    )
    monkeypatch.setattr(manager_module, "AsyncConnectionPool", Pool)
    monkeypatch.setattr(manager_module, "async_sessionmaker", lambda **_kwargs: object())

    manager = object.__new__(PostgresManager)
    manager.__init__()
    manager.initialize()

    assert engine_options["pool_size"] == 120
    assert engine_options["max_overflow"] == 30
    assert engine_options["pool_timeout"] == 60
    assert pool_options["max_size"] == 60
    assert pool_options["timeout"] == 60


@pytest.mark.asyncio
async def test_langgraph_setup_uses_cross_process_advisory_lock():
    """官方 checkpoint migration 必须被 PostgreSQL advisory lock 包围。"""
    manager = object.__new__(PostgresManager)
    manager._initialized = True
    manager._langgraph_checkpointer_setup = False
    statements = []

    class Connection:
        """记录执行的 SQL 并返回单行结果的假连接。"""
        async def execute(self, statement):
            """记录语句并返回 fetchone 可用的真值行。"""
            statements.append(statement)
            return SimpleNamespace(fetchone=_true_row)

    @asynccontextmanager
    async def connection():
        """提供返回单个记录连接的异步上下文管理器。"""
        yield Connection()

    async def setup():
        """标记 checkpoint 表初始化在 advisory lock 内执行。"""
        statements.append("setup")

    saver = SimpleNamespace(setup=setup)
    manager.langgraph_pool = SimpleNamespace(connection=connection)
    manager.langgraph_checkpointer = saver

    assert await manager.setup_langgraph_checkpointer() is saver
    assert statements == [
        "SELECT pg_advisory_lock(94721802)",
        "setup",
        "SELECT pg_advisory_unlock(94721802)",
    ]


@pytest.mark.asyncio
async def test_langgraph_setup_discards_connection_when_unlock_fails():
    """无法确认 advisory lock 已释放时不能把持锁 session 放回池中。"""
    manager = object.__new__(PostgresManager)
    manager._initialized = True
    manager._langgraph_checkpointer_setup = False
    connection_closed = False

    class Connection:
        """让 unlock 语句失败并在关闭时记录状态的假连接。"""
        async def execute(self, statement):
            """对 unlock 语句抛错，其余语句返回真值行。"""
            if "unlock" in statement:
                raise RuntimeError("unlock failed")
            return SimpleNamespace(fetchone=_true_row)

        async def close(self):
            """标记连接已关闭，用于验证不在持锁状态回池。"""
            nonlocal connection_closed
            connection_closed = True

    @asynccontextmanager
    async def connection():
        """提供可触发 unlock 失败的连接上下文。"""
        yield Connection()

    manager.langgraph_pool = SimpleNamespace(connection=connection)
    manager.langgraph_checkpointer = SimpleNamespace(setup=_noop)

    with pytest.raises(RuntimeError, match="unlock failed"):
        await manager.setup_langgraph_checkpointer()

    assert connection_closed is True
    assert manager._langgraph_checkpointer_setup is False


async def _true_row():
    """返回 advisory lock 查询期望的真值行。"""
    return (True,)


async def _noop():
    """checkpoint setup 空实现桩。"""
    return None
