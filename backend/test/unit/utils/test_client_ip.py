"""受信代理客户端 IP 提取契约测试。"""

from types import SimpleNamespace

import pytest

from copiaclaw.utils.client_ip import extract_client_ip
from server.utils.access_log_middleware import _extract_client_ip


def test_untrusted_peer_cannot_spoof_forwarded_for(monkeypatch: pytest.MonkeyPatch):
    """未配置受信代理时忽略 X-Forwarded-For，访问日志与限速使用直连地址。"""
    monkeypatch.delenv("COPIACLAW_TRUSTED_PROXIES", raising=False)
    request = SimpleNamespace(
        headers={"x-forwarded-for": "203.0.113.10"},
        client=SimpleNamespace(host="198.51.100.20"),
    )

    assert extract_client_ip(request) == "198.51.100.20"
    assert _extract_client_ip(request) == "198.51.100.20"


def test_trusted_proxy_uses_rightmost_untrusted_hop(monkeypatch: pytest.MonkeyPatch):
    """受信代理链从右向左跳过受信节点，返回第一个非受信地址。"""
    monkeypatch.setenv("COPIACLAW_TRUSTED_PROXIES", "172.17.0.1/32,10.0.0.0/8")
    request = SimpleNamespace(
        headers={"x-forwarded-for": "203.0.113.9, 198.51.100.7, 10.0.0.2"},
        client=SimpleNamespace(host="172.17.0.1"),
    )

    assert extract_client_ip(request) == "198.51.100.7"
    assert _extract_client_ip(request) == "198.51.100.7"
