"""受信代理场景下的客户端 IP 提取工具。"""

from __future__ import annotations

import ipaddress
import os

TRUSTED_PROXIES_ENV = "COPIACLAW_TRUSTED_PROXIES"


def _trusted_proxy_networks() -> list[ipaddress.IPv4Network | ipaddress.IPv6Network]:
    """解析 COPIACLAW_TRUSTED_PROXIES 中的逗号分隔 IP/CIDR；非法项忽略。"""
    raw = os.getenv(TRUSTED_PROXIES_ENV) or ""
    networks: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
    for entry in raw.split(","):
        value = entry.strip()
        if not value:
            continue
        try:
            networks.append(ipaddress.ip_network(value, strict=False))
        except ValueError:
            continue
    return networks


def _parse_ip(address: str | None) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """解析 IP 文本并去除 IPv4-mapped IPv6 前缀；非法或空值返回 None。"""
    if not address:
        return None
    try:
        parsed = ipaddress.ip_address(address.strip())
    except ValueError:
        return None
    if isinstance(parsed, ipaddress.IPv6Address) and parsed.ipv4_mapped is not None:
        return parsed.ipv4_mapped
    return parsed


def _is_trusted_proxy(address: str | None, networks: list) -> bool:
    """判断地址是否属于已配置的受信代理网段。"""
    parsed = _parse_ip(address)
    if parsed is None:
        return False
    return any(parsed.version == network.version and parsed in network for network in networks)


def extract_client_ip(request) -> str:
    """仅当直连对端是受信代理时解析 X-Forwarded-For，否则返回直连地址。

    代理链从右向左跳过受信代理，返回第一个非受信地址，避免客户端伪造首段绕过限速或污染日志。
    """
    peer = request.client.host if getattr(request, "client", None) else None
    networks = _trusted_proxy_networks()
    if peer and _is_trusted_proxy(peer, networks):
        forwarded_for = request.headers.get("x-forwarded-for")
        if forwarded_for:
            hops = [hop.strip() for hop in forwarded_for.split(",") if hop.strip()]
            for hop in reversed(hops):
                if not _is_trusted_proxy(hop, networks):
                    return hop
            if hops:
                return hops[0]
    if peer:
        return peer
    return "unknown"
