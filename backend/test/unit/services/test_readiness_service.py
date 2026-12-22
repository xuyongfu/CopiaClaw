"""覆盖 readiness_service 启动与依赖探针、worker 健康租约及 single-flight 缓存的单元测试。"""
from __future__ import annotations

import asyncio

import pytest

from copiaclaw.services import readiness_service, task_queue_service


pytestmark = [pytest.mark.asyncio, pytest.mark.unit]


@pytest.fixture(autouse=True)
def reset_readiness_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """隔离各测试的进程内 readiness cache。"""

    monkeypatch.setattr(readiness_service, "_readiness_cache", None)
    readiness_service._readiness_inflight.clear()

    class HealthyWorkerRedis:
        """模拟同时持有健康与两类 reconciliation 短期租约的 Redis 客户端。"""
        async def get(self, key: str) -> str:
            """返回带前缀的健康值，模拟有效租约内容。"""
            return f"healthy:{key}"

        async def pttl(self, key: str) -> int:
            """按租约 key 返回对应上限内的剩余 TTL。"""
            if key == readiness_service.WORKER_HEALTH_KEY:
                return readiness_service.WORKER_HEALTH_MAX_TTL_MS
            if key == readiness_service.WORKER_RECONCILIATION_HEALTH_KEY:
                return readiness_service.WORKER_RECONCILIATION_HEALTH_TTL_SECONDS * 1000
            return readiness_service.TASK_RECONCILIATION_HEALTH_TTL_SECONDS * 1000

    async def healthy_redis() -> HealthyWorkerRedis:
        """提供 HealthyWorkerRedis 的异步客户端工厂。"""
        return HealthyWorkerRedis()

    monkeypatch.setattr(readiness_service, "get_redis_client", healthy_redis)


async def test_readiness_requires_startup_postgres_and_redis(monkeypatch: pytest.MonkeyPatch) -> None:
    """启动完成且 PostgreSQL、Redis、worker 探针均通过时返回 ready 结构化事实。"""
    async def ok() -> None:
        """模拟探针成功返回。"""
        return None

    monkeypatch.setattr(readiness_service, "_probe_postgres", ok)
    monkeypatch.setattr(readiness_service, "_probe_redis", ok)

    result = await readiness_service.get_readiness(startup_complete=True)

    assert result == {
        "status": "ready",
        "degraded": False,
        "checks": {
            "startup": {"status": "ok"},
            "postgres": {"status": "ok"},
            "redis": {"status": "ok"},
            "worker": {"status": "ok"},
        },
        "components": {},
    }


async def test_readiness_preserves_each_failed_fact(monkeypatch: pytest.MonkeyPatch) -> None:
    """各失败探针保留独立 error code，启动未完成记 not_complete，且异常消息不泄漏到结果。"""
    async def postgres_failed() -> None:
        """模拟 PostgreSQL 探针抛出带敏感信息的连接异常。"""
        raise ConnectionError("database secret must not be returned")

    async def redis_ok() -> None:
        """模拟 Redis 探针成功。"""
        return None

    monkeypatch.setattr(readiness_service, "_probe_postgres", postgres_failed)
    monkeypatch.setattr(readiness_service, "_probe_redis", redis_ok)

    result = await readiness_service.get_readiness(startup_complete=False)

    assert result["status"] == "not_ready"
    assert result["checks"] == {
        "startup": {"status": "error", "code": "not_complete"},
        "postgres": {"status": "error", "code": "ConnectionError"},
        "redis": {"status": "ok"},
        "worker": {"status": "ok"},
    }
    assert result["degraded"] is False
    assert "secret" not in str(result)


async def test_readiness_probe_timeout_is_structured(monkeypatch: pytest.MonkeyPatch) -> None:
    """探针超时转换为结构化 timeout code 并令整体 not_ready。"""
    async def slow() -> None:
        """超过探针超时预算的慢探针。"""
        await asyncio.sleep(0.02)

    async def ok() -> None:
        """模拟 Redis 探针成功。"""
        return None

    monkeypatch.setattr(readiness_service, "READINESS_PROBE_TIMEOUT_SECONDS", 0.001)
    monkeypatch.setattr(readiness_service, "_probe_postgres", slow)
    monkeypatch.setattr(readiness_service, "_probe_redis", ok)

    result = await readiness_service.get_readiness(startup_complete=True)

    assert result["status"] == "not_ready"
    assert result["checks"]["postgres"] == {"status": "error", "code": "timeout"}


async def test_missing_worker_health_lease_blocks_readiness(monkeypatch: pytest.MonkeyPatch) -> None:
    """worker 探针失败时整体 not_ready，返回异常类型 code 且不泄漏消息。"""
    async def ok() -> None:
        """模拟 PostgreSQL 探针成功。"""
        return None

    async def missing_worker() -> None:
        """模拟 worker 健康租约缺失。"""
        raise readiness_service.WorkerUnavailableError("must not leak")

    monkeypatch.setattr(readiness_service, "_probe_postgres", ok)
    monkeypatch.setattr(readiness_service, "_probe_redis", ok)
    monkeypatch.setattr(readiness_service, "_probe_worker", missing_worker)

    result = await readiness_service.get_readiness(startup_complete=True)

    assert result["status"] == "not_ready"
    assert result["checks"]["worker"] == {"status": "error", "code": "WorkerUnavailableError"}
    assert "must not leak" not in str(result)


@pytest.mark.parametrize("lease_value,ttl_ms", [(None, -2), ("stale", -1), ("expired", 0)])
async def test_worker_probe_rejects_missing_or_non_expiring_health_lease(
    monkeypatch: pytest.MonkeyPatch,
    lease_value: str | None,
    ttl_ms: int,
) -> None:
    """worker 探针对缺失或 pttl<=0 的健康租约 fail-closed 抛 WorkerUnavailableError。"""
    class InvalidWorkerRedis:
        """返回参数化租约值与 TTL 的 Redis 替身。"""
        async def get(self, _key: str) -> str | None:
            """返回参数化租约值。"""
            return lease_value

        async def pttl(self, _key: str) -> int:
            """返回参数化 TTL（缺失、无过期或已过期）。"""
            return ttl_ms

    async def invalid_redis() -> InvalidWorkerRedis:
        """提供 InvalidWorkerRedis 的异步客户端工厂。"""
        return InvalidWorkerRedis()

    monkeypatch.setattr(readiness_service, "get_redis_client", invalid_redis)

    with pytest.raises(readiness_service.WorkerUnavailableError):
        await readiness_service._probe_worker()


async def test_worker_probe_requires_arq_and_reconciliation_leases_with_bounded_ttl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """worker 探针依次校验 ARQ、lease reconciliation 与 task reconciliation 三个租约及其 TTL 上限。"""
    requested: list[tuple[str, str]] = []

    class WorkerRedis:
        """记录 get/pttl 调用顺序并返回合法租约 TTL 的 Redis 替身。"""
        async def get(self, key: str) -> str:
            """记录 get 调用并返回健康值。"""
            requested.append(("get", key))
            return "healthy"

        async def pttl(self, key: str) -> int:
            """记录 pttl 调用并返回对应租约上限内的 TTL。"""
            requested.append(("pttl", key))
            if key == readiness_service.WORKER_HEALTH_KEY:
                return readiness_service.WORKER_HEALTH_MAX_TTL_MS
            if key == readiness_service.WORKER_RECONCILIATION_HEALTH_KEY:
                return readiness_service.WORKER_RECONCILIATION_HEALTH_TTL_SECONDS * 1000
            return readiness_service.TASK_RECONCILIATION_HEALTH_TTL_SECONDS * 1000

    async def worker_redis() -> WorkerRedis:
        """提供 WorkerRedis 的异步客户端工厂。"""
        return WorkerRedis()

    monkeypatch.setattr(readiness_service, "get_redis_client", worker_redis)

    await readiness_service._probe_worker()

    assert requested == [
        ("get", readiness_service.WORKER_HEALTH_KEY),
        ("pttl", readiness_service.WORKER_HEALTH_KEY),
        ("get", readiness_service.WORKER_RECONCILIATION_HEALTH_KEY),
        ("pttl", readiness_service.WORKER_RECONCILIATION_HEALTH_KEY),
        ("get", task_queue_service.TASK_RECONCILIATION_HEALTH_KEY),
        ("pttl", task_queue_service.TASK_RECONCILIATION_HEALTH_KEY),
    ]


async def test_required_component_blocks_readiness_while_optional_failure_is_degraded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """必需启动组件失败令 not_ready，可选组件失败仅标记 degraded。"""
    async def ok() -> None:
        """模拟 postgres 与 redis 探针成功。"""
        return None

    monkeypatch.setattr(readiness_service, "_probe_postgres", ok)
    monkeypatch.setattr(readiness_service, "_probe_redis", ok)

    required_failure = await readiness_service.get_readiness(
        startup_complete=True,
        startup_components={
            "default_agents": {"status": "error", "required": True, "code": "RuntimeError"},
            "builtin_mcp_servers": {"status": "error", "required": False, "code": "ConnectionError"},
        },
    )
    optional_failure = await readiness_service.get_readiness(
        startup_complete=True,
        startup_components={
            "default_agents": {"status": "ok", "required": True},
            "builtin_mcp_servers": {"status": "error", "required": False, "code": "ConnectionError"},
        },
    )

    assert required_failure["status"] == "not_ready"
    assert required_failure["degraded"] is True
    assert optional_failure["status"] == "ready"
    assert optional_failure["degraded"] is True
    assert "ConnectionError" in str(optional_failure["components"])


async def test_readiness_cache_is_single_flight_and_returns_independent_payloads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """并发 readiness 请求共享 single-flight 计算与缓存，且返回副本以隔离调用方修改。"""
    calls = {"postgres": 0, "redis": 0}

    async def postgres() -> None:
        """计数并让出事件循环的 PostgreSQL 探针。"""
        calls["postgres"] += 1
        await asyncio.sleep(0)

    async def redis() -> None:
        """计数并让出事件循环的 Redis 探针。"""
        calls["redis"] += 1
        await asyncio.sleep(0)

    monkeypatch.setattr(readiness_service, "_probe_postgres", postgres)
    monkeypatch.setattr(readiness_service, "_probe_redis", redis)
    monkeypatch.setattr(readiness_service, "READINESS_CACHE_TTL_SECONDS", 10)
    components = {"single_flight": {"status": "ok", "required": True}}

    results = await asyncio.gather(
        *(readiness_service.get_readiness(startup_complete=True, startup_components=components) for _ in range(5))
    )
    results[0]["checks"]["postgres"]["status"] = "mutated"
    cached = await readiness_service.get_readiness(startup_complete=True, startup_components=components)

    assert calls == {"postgres": 1, "redis": 1}
    assert cached["checks"]["postgres"]["status"] == "ok"
