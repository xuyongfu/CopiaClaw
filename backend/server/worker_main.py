"""ARQ worker 入口点。"""

import asyncio
import logging.config
import os
import sys

# 必须放在最顶层！
if sys.platform == "win32":
    # 把当前文件 (main.py) 的上一级的上一级 (即根目录 CopiaClaw) 加入到 sys.path
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from copiaclaw.services.run_worker import WorkerSettings

__all__ = ["WorkerSettings"]


def main() -> None:
    """沿用 ARQ 默认日志与运行生命周期，装配 CopiaClaw 的领取适配。"""
    from arq.logs import default_log_config
    from copiaclaw.services.arq_worker import run_worker
    from copiaclaw.utils.logging_config import configure_logging

    logging.config.dictConfig(default_log_config(False))
    configure_logging()
    run_worker(WorkerSettings)


if __name__ == "__main__":
    main()
