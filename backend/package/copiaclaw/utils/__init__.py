"""通用工具包导出与 Docker 环境 URL 适配。"""

import os

from copiaclaw.utils.hash_utils import hashstr as hashstr
from copiaclaw.utils.logging_config import logger


def get_docker_safe_url(base_url):
    """在 RUNNING_IN_DOCKER=true 时把 localhost/127.0.0.1 改写为 host.docker.internal；空值原样返回。"""
    if not base_url:
        return base_url

    if os.getenv("RUNNING_IN_DOCKER") == "true":
        # 替换所有可能的本地地址形式
        base_url = base_url.replace("http://localhost", "http://host.docker.internal")
        base_url = base_url.replace("http://127.0.0.1", "http://host.docker.internal")
        logger.info(f"Running in docker, using {base_url} as base url")
    return base_url
