"""基于白名单的 URL 解析校验工具。"""

import os
from urllib.parse import urlparse

# URL 白名单环境变量名
COPIACLAW_URL_WHITELIST_ENV = "COPIACLAW_URL_WHITELIST"


def _get_whitelist() -> list[str]:
    """从环境变量读取 URL 白名单。"""
    whitelist_str = os.environ.get(COPIACLAW_URL_WHITELIST_ENV, "")
    if not whitelist_str:
        return []
    # 按逗号拆分并清理空白
    return [item.strip() for item in whitelist_str.split(",") if item.strip()]


def validate_url(url: str) -> tuple[bool, str]:
    """
    校验 URL 是否在白名单中。

    参数说明：
        url: 要校验的 URL。

    返回值：
        (is_valid, error_message) 元组。
        若 is_valid 为 True，则 error_message 为空字符串。
    """
    if not url:
        return False, "URL cannot be empty"

    # 解析 URL
    try:
        parsed = urlparse(url)
    except Exception as e:
        return False, f"Invalid URL format: {e}"

    # 检查 URL 是否具有有效的 scheme
    if not parsed.scheme:
        return False, "URL must start with http:// or https://"

    if parsed.scheme not in ("http", "https"):
        return False, "URL must use HTTP or HTTPS protocol"

    # 获取主机名
    hostname = parsed.hostname
    if not hostname:
        return False, "Invalid URL: no hostname found"

    # 获取白名单
    whitelist = _get_whitelist()

    # 白名单为空时禁用 URL 解析
    if not whitelist:
        return False, "URL parsing feature is disabled"

    # 检查主机名是否在白名单中
    for allowed in whitelist:
        # 处理 *.example.com 这类通配符模式
        if allowed.startswith("*."):
            domain = allowed[2:]
            # 检查主机名是否以该域名结尾（或完全匹配）
            if hostname == domain or hostname.endswith(f".{domain}"):
                return True, ""
        else:
            # 精确匹配或子域名匹配
            if hostname == allowed or hostname.endswith(f".{allowed}"):
                return True, ""

    return False, f"Domain '{hostname}' is not in the whitelist"


def is_url_parsing_enabled() -> bool:
    """检查 URL 解析功能是否已启用（即已配置白名单）。"""
    whitelist = _get_whitelist()
    return len(whitelist) > 0


def get_whitelist_info() -> dict:
    """获取当前白名单配置信息。"""
    whitelist = _get_whitelist()
    return {
        "enabled": len(whitelist) > 0,
        "domains": whitelist,
        "count": len(whitelist),
    }
