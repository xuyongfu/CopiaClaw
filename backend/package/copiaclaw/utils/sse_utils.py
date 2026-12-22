"""服务端发送事件流的共享辅助函数与时间设置。"""

from __future__ import annotations

import json
import os

SSE_HEARTBEAT_SECONDS = int(os.getenv("RUN_SSE_HEARTBEAT_SECONDS", "15"))
# Compose 会单独限制开发服务器的优雅关闭时间，因此活跃
# SSE 流不会在整个连接生命周期内阻塞热重载。
SSE_MAX_CONNECTION_MINUTES = int(os.getenv("RUN_SSE_MAX_CONNECTION_MINUTES", "30"))
SSE_POLL_INTERVAL_SECONDS = float(os.getenv("RUN_SSE_POLL_INTERVAL_SECONDS", "1.0"))


def format_sse(data: dict, event: str, event_id: str | None = None) -> str:
    """格式化一帧 SSE，包含事件名、JSON 数据以及可选的 id 行。"""
    lines = [f"event: {event}", f"data: {json.dumps(data, ensure_ascii=False)}"]
    if event_id:
        lines.append(f"id: {event_id}")
    lines.append("")
    return "\n".join(lines) + "\n"


def format_heartbeat() -> str:
    """返回仅包含注释的 SSE 心跳帧。"""
    return ": heartbeat\n\n"
