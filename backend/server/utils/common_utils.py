"""服务端通用日志初始化工具。"""
import logging


def setup_logging() -> None:
    """配置应用与 uvicorn 的日志格式。

    使用 ``force=True`` 强制覆盖已有根日志配置，清空 uvicorn 访问日志处理器，
    并统一同步 uvicorn 已有处理器的日志格式。
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )

    uvicorn_logger = logging.getLogger("uvicorn")
    logging.getLogger("uvicorn.access").handlers.clear()

    formatter = logging.Formatter(fmt="%(asctime)s %(levelname)s: %(message)s", datefmt="%m-%d %H:%M:%S")
    for handler in uvicorn_logger.handlers:
        handler.setFormatter(formatter)
