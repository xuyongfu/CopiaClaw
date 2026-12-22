"""覆盖 mention 搜索的 Workspace 实时扫描、排序与路径映射、空查询短路以及线程 Workdir 授权解析的单元测试。"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import copiaclaw.services.mention_search_service as mention_service


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """配置临时用户数据目录并创建当前用户 Workspace 根目录，返回该路径。"""
    monkeypatch.setenv("COPIACLAW_USER_DATA_DIR", str(tmp_path))
    root = tmp_path / "shared" / "user-1" / "workspace"
    root.mkdir(parents=True)
    return root


@pytest.mark.asyncio
async def test_workspace_mention_search_reads_current_files_without_cache(workspace: Path) -> None:
    """验证 Workspace mention 搜索每次实时反映文件增删，不复用陈旧缓存。"""
    first = workspace / "main.py"
    first.write_text("main", encoding="utf-8")

    initial = await mention_service._search_workspace("user-1", "main")
    assert [item["name"] for item in initial] == ["main.py"]

    first.unlink()
    second = workspace / "main-v2.py"
    second.write_text("main", encoding="utf-8")
    refreshed = await mention_service._search_workspace("user-1", "main")

    assert [item["name"] for item in refreshed] == ["main-v2.py"]


@pytest.mark.asyncio
async def test_workspace_mention_search_ranks_directories_and_ignores_hidden_trees(workspace: Path) -> None:
    """验证搜索结果将目录匹配排在文件前、名称匹配排序合理、忽略隐藏目录并输出 runtime 路径。"""
    test_dir = workspace / "test"
    test_dir.mkdir()
    (test_dir / "test_auth.py").write_text("auth", encoding="utf-8")
    (test_dir / "conftest.py").write_text("conf", encoding="utf-8")
    hidden = workspace / ".git"
    hidden.mkdir()
    (hidden / "test-secret").write_text("secret", encoding="utf-8")

    results = await mention_service._search_workspace("user-1", "test")

    assert [item["name"] for item in results] == ["test", "test_auth.py", "conftest.py"]
    assert results[0] == {
        "name": "test",
        "path": "/home/gem/user-data/test/",
        "is_dir": True,
        "source": "workspace",
    }


@pytest.mark.asyncio
async def test_empty_query_does_not_create_filesystem(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证空查询直接返回空列表，不实例化 Workspace 也不访问文件系统。"""
    monkeypatch.setattr(
        mention_service,
        "Workspace",
        lambda _uid: pytest.fail("空查询不得扫描 Workspace"),
    )

    assert (
        await mention_service.search_mentions(
            thread_id=None,
            query="",
            sources=None,
            current_user=SimpleNamespace(uid="user-1"),
            db=object(),
        )
        == []
    )


@pytest.mark.asyncio
async def test_search_mentions_uses_workdir_access_and_workspace_scan(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证线程 mention 搜索通过授权 Workdir 解析查询线程目录并映射为 runtime 路径，同时扫描用户 Workspace。"""
    class Repository:
        """断言线程查询参数并返回会话的仓储替身。"""
        def __init__(self, db):
            """断言传入数据库会话为预期值。"""
            assert db == "db"

        async def get_conversation_by_thread_id(self, thread_id):
            """断言线程 ID 并返回归属 user-1 的活跃会话。"""
            assert thread_id == "thread-1"
            return SimpleNamespace(uid="user-1", status="active")

    class Workdir:
        """提供固定相对路径与按查询返回目录结果的 Workdir 替身。"""
        relative_path = "projects/11111111-1111-4111-8111-111111111111"

        def search(self, query, **_kwargs):
            """断言查询词并返回 outputs 目录条目。"""
            assert query == "out"
            return [
                {
                    "name": "outputs",
                    "path": "/outputs",
                    "is_dir": True,
                    "size": 0,
                    "modified_at": 1,
                }
            ]

    async def resolve(**kwargs):
        """断言授权参数并返回带 Workdir 替身的解析结果。"""
        assert kwargs == {"thread_id": "thread-1", "uid": "user-1", "db": "db"}
        return SimpleNamespace(workdir=Workdir())

    async def workspace_search(uid, query):
        """断言用户与查询词并返回空 Workspace 结果。"""
        assert (uid, query) == ("user-1", "out")
        return []

    monkeypatch.setattr(mention_service, "ConversationRepository", Repository)
    monkeypatch.setattr(mention_service, "resolve_authorized_workdir", resolve)
    monkeypatch.setattr(mention_service, "_search_workspace", workspace_search)

    result = await mention_service.search_mentions(
        thread_id="thread-1",
        query="out",
        sources=None,
        current_user=SimpleNamespace(uid="user-1"),
        db="db",
    )

    assert result == [
        {
            "name": "outputs",
            "path": (
                "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/outputs/"
            ),
            "is_dir": True,
            "source": "thread",
        }
    ]
