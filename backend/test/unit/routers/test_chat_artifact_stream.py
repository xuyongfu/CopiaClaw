"""覆盖聊天线程 artifact 路由将请求参数透传给实时 workdir 解析器的行为。"""
from types import SimpleNamespace

import pytest

from server.routers import chat_router


@pytest.mark.asyncio
async def test_artifact_route_returns_realtime_workdir_response(monkeypatch):
    """验证 artifact 路由直接返回 resolve_thread_artifact_view 的结果，并完整透传 thread_id、当前用户、数据库、路径及下载与预览标志。"""
    sentinel = object()
    captured = {}

    async def fake_resolve(**kwargs):
        """记录解析调用参数并返回哨兵对象的测试桩，用于断言路由层透传。"""
        captured.update(kwargs)
        return sentinel

    monkeypatch.setattr(chat_router, "resolve_thread_artifact_view", fake_resolve)
    user = SimpleNamespace(uid="user-1")
    db = object()
    result = await chat_router.get_thread_artifact(
        thread_id="thread-1",
        path="home/gem/projects/project-workdir-1/report.txt",
        download=False,
        preview=True,
        db=db,
        current_user=user,
    )

    assert result is sentinel
    assert captured == {
        "thread_id": "thread-1",
        "current_uid": "user-1",
        "db": db,
        "path": "home/gem/projects/project-workdir-1/report.txt",
        "download": False,
        "preview": True,
    }
