"""CopiaClaw 包入口。

导入时加载 `.env` 并启用覆盖，暴露已安装包的版本号（不可用时回退为
``"unknown"``）以及共享的默认 ``ThreadPoolExecutor``。
"""

from dotenv import load_dotenv

load_dotenv(".env", override=True)

from concurrent.futures import ThreadPoolExecutor  # noqa: E402

try:
    from importlib.metadata import version

    __version__ = version("copiaclaw")
except Exception:
    __version__ = "unknown"

executor = ThreadPoolExecutor()  # noqa: E402


def get_version():
    """返回 CopiaClaw 版本号。"""
    return __version__
