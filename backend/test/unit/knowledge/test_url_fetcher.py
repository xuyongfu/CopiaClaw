"""URL 抓取 SSRF 防护的 fail-closed 单元测试。"""

import pytest

from copiaclaw.knowledge.utils import url_fetcher


@pytest.mark.asyncio
async def test_is_private_ip_fails_closed_when_dns_resolution_fails(monkeypatch: pytest.MonkeyPatch):
    """DNS 解析异常必须按私有/不安全地址处理，不能放行外部抓取。"""

    def fail_resolve(*_args, **_kwargs):
        """模拟 DNS 解析失败。"""
        raise OSError("dns unavailable")

    monkeypatch.setattr(url_fetcher.socket, "getaddrinfo", fail_resolve)

    assert await url_fetcher.is_private_ip("internal.example") is True


@pytest.mark.asyncio
async def test_fetch_url_content_rejects_url_when_dns_resolution_fails(monkeypatch: pytest.MonkeyPatch):
    """白名单域名解析失败时 fetch_url_content 在发起请求前拒绝。"""
    monkeypatch.setenv("COPIACLAW_URL_WHITELIST", "example.com")

    def fail_resolve(*_args, **_kwargs):
        """模拟 DNS 解析失败。"""
        raise OSError("dns unavailable")

    monkeypatch.setattr(url_fetcher.socket, "getaddrinfo", fail_resolve)

    with pytest.raises(ValueError, match="private IP"):
        await url_fetcher.fetch_url_content("https://example.com/page")
