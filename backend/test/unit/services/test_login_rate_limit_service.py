"""登录 IP 级限速服务的单元测试。"""

from __future__ import annotations

import pytest

import copiaclaw.services.login_rate_limit_service as limiter

WINDOW = limiter.LOGIN_FAILURE_WINDOW_SECONDS


class FakeZSetRedis:
    """覆盖限速服务用到的 ZSET 与删除命令的最小 Redis 仿造。"""

    def __init__(self):
        """初始化内存 ZSET 数据与过期时间表。"""
        self.data: dict[str, dict[str, float]] = {}
        self.expires: dict[str, int] = {}

    async def zremrangebyscore(self, key: str, min_score: float, max_score: float) -> int:
        """删除分数区间内成员，模拟 ZREMRANGEBYSCORE。"""
        entries = self.data.get(key, {})
        removed = [member for member, score in entries.items() if min_score <= score <= max_score]
        for member in removed:
            entries.pop(member, None)
        return len(removed)

    async def zadd(self, key: str, mapping: dict[str, float]) -> int:
        """写入成员分数映射，模拟 ZADD。"""
        entries = self.data.setdefault(key, {})
        entries.update(mapping)
        return len(mapping)

    async def zcard(self, key: str) -> int:
        """返回指定 key 的成员数量。"""
        return len(self.data.get(key, {}))

    async def zrange(self, key: str, start: int, end: int, withscores: bool = False):
        """按分数排序返回指定区间成员，可选带分数。"""
        entries = sorted(self.data.get(key, {}).items(), key=lambda item: item[1])
        if end == -1:
            selected = entries[start:]
        else:
            selected = entries[start : end + 1]
        if withscores:
            return [(member, score) for member, score in selected]
        return [member for member, _ in selected]

    async def expire(self, key: str, ttl: int) -> bool:
        """记录 key 的过期秒数。"""
        self.expires[key] = ttl
        return True

    async def delete(self, key: str) -> int:
        """删除 key 并返回其是否曾存在。"""
        existed = key in self.data
        self.data.pop(key, None)
        return int(existed)


@pytest.fixture
def fake_redis(monkeypatch: pytest.MonkeyPatch):
    """用内存 FakeZSetRedis 替换服务获取 Redis 客户端的函数。"""
    fake = FakeZSetRedis()

    async def fake_get_async_redis_client():
        """返回预置内存 Redis 替身。"""
        return fake

    monkeypatch.setattr(limiter, "get_async_redis_client", fake_get_async_redis_client)
    return fake


@pytest.fixture
def fixed_time(monkeypatch: pytest.MonkeyPatch):
    """冻结限速服务 time.time 并提供手动推进秒数的函数。"""
    current = 1_800_000_000.0

    def fake_time():
        """返回当前受控时间戳。"""
        return current

    def advance(seconds: float):
        """将受控时间向前推进指定秒数。"""
        nonlocal current
        current += seconds

    monkeypatch.setattr(limiter.time, "time", fake_time)
    return advance


async def test_below_threshold_is_allowed(fake_redis, fixed_time):
    """验证失败次数低于阈值时允许登录且 retry_after 为 0。"""
    for _ in range(limiter.LOGIN_FAILURE_IP_ACCOUNT_MAX - 1):
        await limiter.record_login_failure("1.2.3.4", "alice")

    allowed, retry_after = await limiter.check_login_rate_limit("1.2.3.4", "alice")
    assert allowed is True
    assert retry_after == 0


async def test_ip_account_failures_block_only_that_combination(fake_redis, fixed_time):
    """验证同一 IP+账号达到阈值后仅拦截该组合，同 IP 其他账号仍可尝试。"""
    for _ in range(limiter.LOGIN_FAILURE_IP_ACCOUNT_MAX):
        await limiter.record_login_failure("1.2.3.4", "alice")

    allowed, retry_after = await limiter.check_login_rate_limit("1.2.3.4", "alice")
    assert allowed is False
    assert 1 <= retry_after <= WINDOW

    # 同 IP 的其他账号未达阈值，仍可尝试
    other_allowed, _ = await limiter.check_login_rate_limit("1.2.3.4", "bob")
    assert other_allowed is True


async def test_ip_global_failures_block_all_identifiers(fake_redis, fixed_time):
    # 用多个不同账号分散失败，单独组合不触发阈值，但 IP 全局达到阈值
    """验证单 IP 全局失败达到阈值后拦截该 IP 的所有账号，其他 IP 不受影响。"""
    for index in range(limiter.LOGIN_FAILURE_IP_MAX):
        await limiter.record_login_failure("1.2.3.4", f"user-{index}")

    allowed, retry_after = await limiter.check_login_rate_limit("1.2.3.4", "anyone")
    assert allowed is False
    assert 1 <= retry_after <= WINDOW

    # 其他 IP 不受影响
    other_ip_allowed, _ = await limiter.check_login_rate_limit("5.6.7.8", "anyone")
    assert other_ip_allowed is True


async def test_sliding_window_expires_old_failures(fake_redis, fixed_time):
    """验证滑过时间窗口后旧失败记录过期，限速自动解除。"""
    for _ in range(limiter.LOGIN_FAILURE_IP_ACCOUNT_MAX):
        await limiter.record_login_failure("1.2.3.4", "alice")

    # 窗口滑过后最早一批失败过期，限速解除
    fixed_time(WINDOW + 1)
    allowed, _ = await limiter.check_login_rate_limit("1.2.3.4", "alice")
    assert allowed is True


async def test_clear_login_failures_resets_combination_only(fake_redis, fixed_time):
    """验证登录成功清理仅删除 IP+账号维度计数，保留 IP 全局计数。"""
    for _ in range(limiter.LOGIN_FAILURE_IP_ACCOUNT_MAX):
        await limiter.record_login_failure("1.2.3.4", "alice")

    await limiter.clear_login_failures("1.2.3.4", "alice")

    allowed, _ = await limiter.check_login_rate_limit("1.2.3.4", "alice")
    assert allowed is True
    # IP 维度计数保留
    assert await fake_redis.zcard(limiter._ip_key("1.2.3.4")) == limiter.LOGIN_FAILURE_IP_ACCOUNT_MAX


async def test_record_sets_window_expire(fake_redis, fixed_time):
    """验证记录失败时为 IP 与 IP+账号两个 Redis key 设置窗口过期时间。"""
    await limiter.record_login_failure("1.2.3.4", "alice")

    assert fake_redis.expires.get(limiter._ip_key("1.2.3.4")) == WINDOW
    assert fake_redis.expires.get(limiter._ip_account_key("1.2.3.4", "alice")) == WINDOW


def test_extract_client_ip_trusts_forwarded_for_only_from_configured_proxy(monkeypatch):
    """验证仅受信代理的 X-Forwarded-For 链会被解析并从右向左取首个非受信地址。"""
    class FakeRequest:
        """携带代理转发头与 client.host 的请求替身。"""
        headers = {"x-forwarded-for": "9.9.9.9, 10.0.0.1"}
        client = type("Client", (), {"host": "172.17.0.1"})

    monkeypatch.setenv("COPIACLAW_TRUSTED_PROXIES", "172.17.0.1/32,10.0.0.1/32")
    assert limiter.extract_client_ip(FakeRequest()) == "9.9.9.9"

    monkeypatch.delenv("COPIACLAW_TRUSTED_PROXIES", raising=False)
    assert limiter.extract_client_ip(FakeRequest()) == "172.17.0.1"

    class DirectRequest:
        """无转发头、仅含 client.host 的直连请求替身。"""
        headers = {}
        client = type("Client", (), {"host": "192.168.1.5"})

    assert limiter.extract_client_ip(DirectRequest()) == "192.168.1.5"

    class NoClientRequest:
        """无转发头且无 client 信息的请求替身。"""
        headers = {}
        client = None

    assert limiter.extract_client_ip(NoClientRequest()) == "unknown"
