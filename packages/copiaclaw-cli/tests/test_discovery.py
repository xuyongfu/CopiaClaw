"""CLI 服务端版本与能力兼容检查的单元测试。

覆盖开发版本解析边界与缺失必需能力时的拒绝行为。"""
from __future__ import annotations

import pytest

from copiaclaw_cli.discovery import ServerCompatibilityError, ensure_server_compatible, is_server_version_supported


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ("1.0.0", True),
        ("1.0.0", True),
        ("1.0.0.post1", True),
        ("1.0.0.dev0", True),
        ("1.0.0.dev0", True),
        ("0.7.0", False),
        ("0.7.0.dev99", False),
        ("1.0.0rc1", False),
        ("unknown", False),
    ],
)
def test_is_server_version_supported_handles_dev_releases(version, expected):
    """验证受支持的服务端版本（含 post/dev）通过，rc 与未知版本被拒绝。"""
    assert is_server_version_supported(version) is expected


def test_ensure_server_compatible_requires_capability():
    """验证 discovery 缺少指定 CLI 能力时抛出 ServerCompatibilityError。"""
    discovery = {
        "version": "1.0.0",
        "capabilities": {
            "cli": {
                "browser_login": False,
                "api_key_auth": True,
            }
        },
    }

    with pytest.raises(ServerCompatibilityError, match="cli.browser_login"):
        ensure_server_compatible(discovery, "cli.browser_login")
