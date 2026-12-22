"""覆盖 @ 提及搜索路由：线程内提及查询使用实时项目视图，仅工作区查询不触碰项目视图。"""
from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest

router = importlib.import_module("server.routers.mention_router")


@pytest.mark.asyncio
async def test_thread_mentions_use_live_project_viewer(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证带 thread_id 的提及搜索把线程、查询词、来源、当前用户与数据库传给 search_mentions，并返回实时项目视图结果。"""
    async def fake_search(**kwargs):
        """测试桩：断言搜索参数并返回项目输出目录中的文件项。"""
        assert kwargs == {
            "thread_id": "thread-1",
            "query": "report",
            "sources": None,
            "current_user": user,
            "db": "db",
        }
        return [
            {
                "name": "report.md",
                "path": "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/outputs/report.md",
                "is_dir": False,
                "source": "thread",
            }
        ]

    user = SimpleNamespace(uid="user-1")
    monkeypatch.setattr(router, "search_mentions", fake_search)

    results = await router.search_mention_files(
        thread_id="thread-1",
        query="report",
        sources=None,
        current_user=user,
        db="db",
    )

    assert [item["path"] for item in results] == [
        "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/outputs/report.md",
    ]


@pytest.mark.asyncio
async def test_workspace_only_mentions_do_not_touch_project_viewer(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证无 thread_id 的提及搜索以 thread_id=None 调用搜索并返回空结果。"""
    async def fake_search(**kwargs):
        """测试桩：断言 thread_id 为空且查询词正确，返回空列表。"""
        assert kwargs["thread_id"] is None
        assert kwargs["query"] == "note"
        return []

    monkeypatch.setattr(router, "search_mentions", fake_search)

    assert (
        await router.search_mention_files(
            thread_id=None,
            query="note",
            sources=None,
            current_user=SimpleNamespace(uid="user-1"),
            db="db",
        )
        == []
    )
