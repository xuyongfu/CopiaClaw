"""安全 URL 抓取工具，提供 SSRF 防护、大小限制及仅允许 HTML 的校验。"""

import ipaddress
import socket
from urllib.parse import urljoin, urlparse

import httpx

from copiaclaw.knowledge.utils.url_validator import is_url_parsing_enabled, validate_url
from copiaclaw.utils import logger

# 最大允许下载大小 (例如 10MB)
MAX_DOWNLOAD_SIZE = 10 * 1024 * 1024
# 允许的 Content-Type
ALLOWED_CONTENT_TYPES = ["text/html", "application/xhtml+xml"]


async def is_private_ip(hostname: str) -> bool:
    """检查主机名是否解析到私有/回环/链路本地 IP；解析失败时按私有地址处理并返回 True。"""
    import asyncio

    try:
        # 在独立线程中将主机名解析为 IP，避免阻塞事件循环
        ip_list = await asyncio.to_thread(socket.getaddrinfo, hostname, None)
        for item in ip_list:
            ip_addr = item[4][0]
            ip_obj = ipaddress.ip_address(ip_addr)
            if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local:
                return True
        return False
    except Exception as e:
        logger.warning(f"Failed to resolve hostname {hostname}, blocking access: {e}")
        # DNS 解析失败时按不安全处理（fail-closed），避免绕过 SSRF 防护。
        return True


async def fetch_url_content(url: str, max_size: int = MAX_DOWNLOAD_SIZE) -> tuple[bytes, str]:
    """
    在安全检查（大小限制、内容类型、私有 IP 拦截）下抓取 URL 内容。

    参数说明：
        url: 要抓取的 URL。
        max_size: 允许的最大字节数。

    返回值：
        tuple: (content_bytes, final_url)

    异常：
        ValueError: 校验失败或下载出错时抛出。
    """
    if not is_url_parsing_enabled():
        raise ValueError("URL parsing feature is disabled")

    # 初始校验
    is_valid, error_msg = validate_url(url)
    if not is_valid:
        raise ValueError(f"Invalid URL: {error_msg}")

    # 解析 URL 以检查 IP
    parsed_url = urlparse(url)
    if await is_private_ip(parsed_url.hostname):
        raise ValueError("Access to private IP addresses is forbidden")

    current_url = url
    redirect_count = 0
    max_redirects = 5

    # 手动处理重定向，以便针对白名单/私有 IP 校验每个目标 URL
    try:
        async with httpx.AsyncClient(timeout=30.0, follow_redirects=False) as client:
            while True:
                logger.info(f"Fetching URL: {current_url}")

                # 请求头
                headers = {
                    "User-Agent": (
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) "
                        "Chrome/91.0.4472.124 "
                        "Safari/537.36"
                    )
                }

                # 流式读取响应，在下载响应体前检查响应头
                async with client.stream("GET", current_url, headers=headers) as response:
                    # 处理重定向
                    if response.status_code in (301, 302, 303, 307, 308):
                        if redirect_count >= max_redirects:
                            raise ValueError("Too many redirects")

                        redirect_count += 1
                        location = response.headers.get("Location")
                        if not location:
                            raise ValueError("Redirect response missing Location header")

                        current_url = urljoin(current_url, location)

                        # 校验新 URL
                        is_valid, error_msg = validate_url(current_url)
                        if not is_valid:
                            raise ValueError(f"Redirected to invalid URL: {error_msg}")

                        parsed_new = urlparse(current_url)
                        if await is_private_ip(parsed_new.hostname):
                            raise ValueError("Redirected to private IP address")

                        continue  # 发起新请求

                    response.raise_for_status()

                    # 检查 Content-Type
                    content_type = response.headers.get("Content-Type", "").lower()
                    if not any(allowed in content_type for allowed in ALLOWED_CONTENT_TYPES):
                        raise ValueError(f"Unsupported Content-Type: {content_type}. Only HTML is supported.")

                    # 按大小限制下载内容
                    content = bytearray()
                    async for chunk in response.aiter_bytes():
                        content.extend(chunk)
                        if len(content) > max_size:
                            raise ValueError(f"Content size exceeds limit of {max_size} bytes")

                    return bytes(content), current_url

    except httpx.HTTPError as e:
        logger.error(f"HTTP error fetching {url}: {e}")
        raise ValueError(f"Failed to fetch URL: {e}")
    except Exception as e:
        logger.error(f"Error fetching {url}: {e}")
        raise ValueError(f"Error fetching URL: {str(e)}")
