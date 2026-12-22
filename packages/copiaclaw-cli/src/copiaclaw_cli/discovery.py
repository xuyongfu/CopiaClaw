"""CLI 与服务端 discovery 的版本下限及能力开关协商。"""
from __future__ import annotations

from packaging.version import InvalidVersion, Version

MIN_SERVER_VERSION = "1.0.0"


class ServerCompatibilityError(Exception):
    """服务端版本低于 CLI 要求或未声明所需能力。"""
    pass


def is_server_version_supported(version: str, minimum: str = MIN_SERVER_VERSION) -> bool:
    """判断服务端版本是否满足最低版本要求；dev 版本仅按 release 段比较，无法解析的版本返回 False。"""
    try:
        parsed = Version(version)
        required = Version(minimum)
    except InvalidVersion:
        return False

    if parsed >= required:
        return True

    if parsed.is_devrelease:
        return parsed.release >= required.release

    return False


def ensure_server_compatible(discovery: dict, required_capability: str) -> None:
    """校验服务端版本和点分能力开关，不满足时抛出 ServerCompatibilityError。"""
    version = str(discovery.get("version") or "")
    if not is_server_version_supported(version):
        raise ServerCompatibilityError(f"当前 CopiaClaw 服务版本 {version or 'unknown'} 低于 CLI 要求 {MIN_SERVER_VERSION}")

    if not _capability_enabled(discovery, required_capability):
        raise ServerCompatibilityError(f"当前 CopiaClaw 服务未声明支持 {required_capability}")


def _capability_enabled(discovery: dict, capability: str) -> bool:
    """沿点分路径检查 discovery 的 capabilities 中对应开关是否为布尔 True。"""
    current = discovery.get("capabilities")
    for part in capability.split("."):
        if not isinstance(current, dict):
            return False
        current = current.get(part)
    return current is True
