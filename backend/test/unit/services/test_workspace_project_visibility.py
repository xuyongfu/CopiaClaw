"""覆盖 Workspace 目录树对 Project 可见性的投影过滤：隐藏未归属目录、保留祖先与选中 Project 子树，以及选目录绕过投影但仍复用文件边界。"""
from types import SimpleNamespace

import pytest

from copiaclaw.services import workspace_service as svc

pytestmark = [pytest.mark.asyncio, pytest.mark.unit]


class _ProjectRepository:
    """ProjectRepository 桩：断言查询用户后返回可选择的 Workdir 路径集合。"""
    def __init__(self, _db):
        """忽略数据库会话参数。"""
        pass

    async def list_selectable_workdir_paths_for_user(self, uid: str) -> list[str]:
        """断言仅查询指定用户并返回混合可选择与越界路径。"""
        assert uid == "user-1"
        return ["projects/client", "projects/group/nested", "outside"]


async def test_project_tree_hides_anonymous_directories_and_keeps_selected_ancestors(monkeypatch):
    """验证过滤保留选中 Project 及其祖先与文件，隐藏匿名目录和孤立文件，并保留非 projects 子树。"""
    monkeypatch.setattr(svc, "ProjectRepository", _ProjectRepository)
    entries = [
        {"path": "/projects/", "is_dir": True},
        {"path": "/projects/anonymous/", "is_dir": True},
        {"path": "/projects/client/", "is_dir": True},
        {"path": "/projects/client/report.txt", "is_dir": False},
        {"path": "/projects/group/", "is_dir": True},
        {"path": "/projects/group/nested/", "is_dir": True},
        {"path": "/projects/orphan.txt", "is_dir": False},
        {"path": "/notes/", "is_dir": True},
    ]

    filtered = await svc._filter_project_tree_entries(
        entries,
        uid="user-1",
        db=SimpleNamespace(),
    )

    assert [entry["path"] for entry in filtered] == [
        "/projects/",
        "/projects/client/",
        "/projects/client/report.txt",
        "/projects/group/",
        "/projects/group/nested/",
        "/notes/",
    ]


async def test_selected_projects_root_exposes_its_complete_subtree(monkeypatch):
    """验证选中整个 projects 根目录时其下所有子树条目均原样暴露。"""
    class _RootProjectRepository:
        """桩：返回可由用户选择的 projects 根路径。"""
        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def list_selectable_workdir_paths_for_user(self, _uid: str) -> list[str]:
            """返回 projects 根路径使整个子树可选中。"""
            return ["projects"]

    monkeypatch.setattr(svc, "ProjectRepository", _RootProjectRepository)
    entries = [
        {"path": "/projects/anonymous/", "is_dir": True},
        {"path": "/projects/anonymous/report.txt", "is_dir": False},
    ]

    assert await svc._filter_project_tree_entries(
        entries,
        uid="user-1",
        db=SimpleNamespace(),
    ) == entries


async def test_tree_without_projects_descendants_does_not_query_projects(monkeypatch):
    """验证目录树不含 projects 子项时不构造 ProjectRepository，避免无关查询。"""
    class _UnexpectedRepository:
        """若被实例化即失败的 Repository 桩。"""
        def __init__(self, _db):
            """实例化时抛出断言错误，验证不应查询 Project。"""
            raise AssertionError("普通 Workspace 目录不应读取 Project")

    monkeypatch.setattr(svc, "ProjectRepository", _UnexpectedRepository)
    entries = [{"path": "/notes/readme.md", "is_dir": False}]

    assert await svc._filter_project_tree_entries(
        entries,
        uid="user-1",
        db=SimpleNamespace(),
    ) == entries


async def test_project_picker_tree_keeps_unbound_project_directories(monkeypatch):
    """Project 选目录用途绕过展示投影，但仍复用 Workspace 文件边界。"""

    entries = [{"path": "/projects/unbound/", "name": "unbound", "is_dir": True}]
    monkeypatch.setattr(svc, "_workspace_backend", lambda _user: SimpleNamespace())
    monkeypatch.setattr(svc, "_list_workspace_directory", lambda *_args, **_kwargs: entries)

    result = await svc.list_workspace_tree(
        path="/projects",
        include_unbound_project_dirs=True,
        current_user=SimpleNamespace(uid="user-1"),
        db=SimpleNamespace(),
    )

    assert result == {"entries": entries}
