"""覆盖 Project 创建、目录校验、重命名、删除与历史目录候选的 project_service 视图用例。"""
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import pytest
from fastapi import HTTPException

from copiaclaw.services import project_service as svc
from copiaclaw.workspace.paths import ensure_user_workspace, user_workspace_dir

pytestmark = [pytest.mark.asyncio, pytest.mark.unit]


class _Db:
    """记录 add 对象与 commit 次数的伪异步数据库会话，满足写路径最小接口。"""
    def __init__(self):
        """初始化内存对象列表与 commit 计数。"""
        self.items = []
        self.commits = 0

    def add(self, item):
        """追加待持久化对象到内存列表。"""
        self.items.append(item)

    async def flush(self):
        """无副作用地满足异步 flush 调用。"""
        return None

    async def commit(self):
        """记录一次 commit 调用。"""
        self.commits += 1

    async def refresh(self, _item):
        """无副作用地满足异步 refresh 调用。"""
        return None

    async def execute(self, _statement, _params=None):
        """忽略 SQL 执行，使 advisory lock 语句通过。"""
        return None

    async def scalar(self, _statement):
        """始终返回 None，模拟无匹配查询。"""
        return None


async def test_linked_project_accepts_existing_nested_directory(monkeypatch, tmp_path: Path):
    """linked 项目可绑定用户工作区内已存在的嵌套目录，保留原内容并按一次事务提交。"""
    monkeypatch.setattr("copiaclaw.workspace.paths.get_user_data_dir", lambda: tmp_path)
    ensure_user_workspace("user-1")
    target = user_workspace_dir("user-1") / "client" / "demo"
    target.mkdir(parents=True)
    marker = target / "keep.txt"
    marker.write_text("keep", encoding="utf-8")
    db = _Db()

    result = await svc.create_project_view(
        uid="user-1",
        request_id="request-linked",
        name="Demo",
        directory_mode="linked",
        workdir_path="client/demo",
        db=db,
    )

    assert result["workdir_path"] == "client/demo"
    assert result["directory_mode"] == "linked"
    assert marker.read_text(encoding="utf-8") == "keep"
    assert db.commits == 1


async def test_linked_project_accepts_directory_below_projects(monkeypatch, tmp_path: Path):
    """linked 项目允许绑定 projects 下的既有手工子目录。"""
    monkeypatch.setattr("copiaclaw.workspace.paths.get_user_data_dir", lambda: tmp_path)
    ensure_user_workspace("user-1")
    (user_workspace_dir("user-1") / "projects" / "manual").mkdir(parents=True)

    result = await svc.create_project_view(
        uid="user-1",
        request_id="request-projects-manual",
        name="Manual",
        directory_mode="linked",
        workdir_path="projects/manual",
        db=_Db(),
    )

    assert result["workdir_path"] == "projects/manual"
    assert result["directory_mode"] == "linked"


@pytest.mark.parametrize("path", ["agents", "agents/skills", "projects"])
async def test_linked_project_accepts_any_existing_non_root_directory(monkeypatch, tmp_path: Path, path: str):
    """linked 项目接受工作区内任意非根既有目录，并记录原路径。"""
    monkeypatch.setattr("copiaclaw.workspace.paths.get_user_data_dir", lambda: tmp_path)
    ensure_user_workspace("user-1")
    (user_workspace_dir("user-1") / path).mkdir(parents=True, exist_ok=True)

    result = await svc.create_project_view(
        uid="user-1",
        request_id=f"request-{path}",
        name="Any directory",
        directory_mode="linked",
        workdir_path=path,
        db=_Db(),
    )

    assert result["workdir_path"] == path


async def test_multiple_projects_can_share_one_existing_directory(monkeypatch, tmp_path: Path):
    """多个 linked 项目可指向同一既有目录，各自获得独立 Project 身份。"""
    monkeypatch.setattr("copiaclaw.workspace.paths.get_user_data_dir", lambda: tmp_path)
    ensure_user_workspace("user-1")
    target = user_workspace_dir("user-1") / "shared"
    target.mkdir()
    db = _Db()

    first = await svc.create_project_view(
        uid="user-1",
        request_id="request-shared-1",
        name="Shared one",
        directory_mode="linked",
        workdir_path="shared",
        db=db,
    )
    second = await svc.create_project_view(
        uid="user-1",
        request_id="request-shared-2",
        name="Shared two",
        directory_mode="linked",
        workdir_path="shared",
        db=db,
    )

    assert first["id"] != second["id"]
    assert first["workdir_path"] == second["workdir_path"] == "shared"


async def test_implicit_project_uses_timestamped_managed_workdir(monkeypatch, tmp_path: Path):
    """隐式项目按上海时间与 uuid 前缀生成 managed 路径，创建时不立即物化目录。"""
    monkeypatch.setattr("copiaclaw.workspace.paths.get_user_data_dir", lambda: tmp_path)
    monkeypatch.setattr(
        "copiaclaw.workspace.paths.shanghai_now",
        lambda: datetime.fromisoformat("2026-09-02T14:35:08+08:00"),
    )
    monkeypatch.setattr(svc.uuid, "uuid4", lambda: UUID("a1b2c3d4-e5f6-4789-8123-456789abcdef"))

    project = await svc.create_implicit_project(uid="user-1", db=_Db())

    assert project.id == "a1b2c3d4-e5f6-4789-8123-456789abcdef"
    assert project.workdir_path == "projects/2026-09-02_14-35-08_a1b2c3d4"
    assert not (user_workspace_dir("user-1") / project.workdir_path).exists()


@pytest.mark.parametrize(
    ("directory_mode", "workdir_path"),
    [("managed", None), ("managed", "clients/acme"), ("linked", None), ("linked", "")],
)
async def test_manual_project_requires_selected_directory(directory_mode: str, workdir_path: str | None):
    """手动创建项目缺少有效 linked 目录选择时返回 422 固定提示。"""
    with pytest.raises(HTTPException) as exc:
        await svc.create_project_view(
            uid="user-1",
            request_id="request-manual-without-directory",
            name="Invalid",
            directory_mode=directory_mode,
            workdir_path=workdir_path,
            db=_Db(),
        )

    assert exc.value.status_code == 422
    assert exc.value.detail == "手动创建项目必须选择目录"


@pytest.mark.parametrize("path", ["/", "../outside", "/tmp/host"])
async def test_linked_project_rejects_root_or_outside_paths(monkeypatch, tmp_path: Path, path: str):
    """linked 项目拒绝根目录、越界路径或宿主绝对路径并返回 400。"""
    monkeypatch.setattr("copiaclaw.workspace.paths.get_user_data_dir", lambda: tmp_path)
    ensure_user_workspace("user-1")

    with pytest.raises(HTTPException) as exc:
        await svc.create_project_view(
            uid="user-1",
            request_id=f"request-{path}",
            name="Invalid",
            directory_mode="linked",
            workdir_path=path,
            db=_Db(),
        )

    assert exc.value.status_code == 400


async def test_linked_project_rejects_file_and_symlink(monkeypatch, tmp_path: Path):
    """linked 项目拒绝普通文件与指向工作区外的符号链接目录。"""
    monkeypatch.setattr("copiaclaw.workspace.paths.get_user_data_dir", lambda: tmp_path)
    ensure_user_workspace("user-1")
    workspace = user_workspace_dir("user-1")
    (workspace / "file.txt").write_text("x", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (workspace / "link").symlink_to(outside, target_is_directory=True)

    for path in ("file.txt", "link"):
        with pytest.raises(HTTPException) as exc:
            await svc.create_project_view(
                uid="user-1",
                request_id=f"request-{path}",
                name="Invalid",
                directory_mode="linked",
                workdir_path=path,
                db=_Db(),
            )
        assert exc.value.status_code == 400


async def test_history_candidates_only_expose_resolved_directory_shortcuts(monkeypatch):
    """历史目录候选按已解析 workdir_path 去重，仅输出首个对话的快捷入口。"""
    updated_at = datetime(2026, 8, 22, 12, 0, 0)
    first = SimpleNamespace(
        thread_id="thread-1",
        title="奇怪标题",
        agent_id="agent-1",
        updated_at=updated_at,
    )
    same_directory = SimpleNamespace(
        thread_id="thread-2",
        title="同目录旧对话",
        agent_id="agent-1",
        updated_at=updated_at,
    )
    linked = SimpleNamespace(
        thread_id="thread-3",
        title="客户资料",
        agent_id="agent-2",
        updated_at=updated_at,
    )

    class _ProjectRepository:
        """返回预置历史候选的 ProjectRepository 替身。"""
        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def list_history_candidates(self, uid):
            """断言按 uid 查询并返回含重复目录的历史候选。"""
            assert uid == "user-1"
            return [
                (first, "projects/shared"),
                (same_directory, "projects/shared"),
                (linked, "clients/acme"),
            ]

    monkeypatch.setattr(svc, "ProjectRepository", _ProjectRepository)
    result = await svc.list_history_candidates_view(
        uid="user-1",
        db=_Db(),
    )

    assert result == {
        "items": [
            {
                "thread_id": "thread-1",
                "title": "奇怪标题",
                "agent_id": "agent-1",
                "workdir_path": "projects/shared",
                "updated_at": "2026-08-22T12:00:00",
            },
            {
                "thread_id": "thread-3",
                "title": "客户资料",
                "agent_id": "agent-2",
                "workdir_path": "clients/acme",
                "updated_at": "2026-08-22T12:00:00",
            },
        ],
        "has_more": False,
    }


async def test_rename_project_updates_only_active_selectable_project(monkeypatch):
    """重命名仅经 lock_active_selectable_for_user 锁定活动可选择项目，裁剪名称并提交一次。"""
    project = SimpleNamespace(
        name="Old",
        updated_at=None,
        to_dict=lambda: {"id": "project-1", "name": project.name},
    )

    class _ProjectRepository:
        """锁定并返回预置 Project 的仓储替身。"""
        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def lock_active_selectable_for_user(self, project_id, uid):
            """断言查询参数并返回待重命名 Project。"""
            assert (project_id, uid) == ("project-1", "user-1")
            return project

    monkeypatch.setattr(svc, "ProjectRepository", _ProjectRepository)
    db = _Db()

    result = await svc.rename_project_view(
        uid="user-1",
        project_id="project-1",
        name="  New name  ",
        db=db,
    )

    assert result == {"id": "project-1", "name": "New name"}
    assert db.commits == 1


async def test_rename_project_rejects_missing_or_deleted_project(monkeypatch):
    """项目不存在或已删除时重命名返回 404。"""
    class _ProjectRepository:
        """始终查不到活动 Project 的仓储替身。"""
        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def lock_active_selectable_for_user(self, *_args, **_kwargs):
            """模拟活动可选择项目不存在。"""
            return None

    monkeypatch.setattr(svc, "ProjectRepository", _ProjectRepository)

    with pytest.raises(HTTPException) as exc:
        await svc.rename_project_view(uid="user-1", project_id="missing", name="New", db=_Db())

    assert exc.value.status_code == 404


async def test_rename_project_rejects_blank_name_before_write():
    """空白名称在访问仓储前即以 422 拒绝。"""
    with pytest.raises(HTTPException) as exc:
        await svc.rename_project_view(uid="user-1", project_id="project-1", name="   ", db=_Db())

    assert exc.value.status_code == 422


async def test_delete_project_soft_deletes_all_conversations_in_one_commit(monkeypatch):
    """删除项目同时软删除其全部对话并只提交一次事务，返回删除对话数。"""
    project = SimpleNamespace(id="project-1")
    calls = []

    class _ProjectRepository:
        """记录软删除调用并返回固定删除数量的仓储替身。"""
        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def lock_active_selectable_for_user(self, project_id, uid):
            """断言锁定参数并返回目标 Project。"""
            assert (project_id, uid) == ("project-1", "user-1")
            return project

        async def soft_delete_with_conversations(self, actual_project, *, deleted_at):
            """记录传入 Project 与删除时间并返回软删除对话数。"""
            calls.append((actual_project, deleted_at))
            return 3

    monkeypatch.setattr(svc, "ProjectRepository", _ProjectRepository)
    db = _Db()

    result = await svc.delete_project_view(uid="user-1", project_id="project-1", db=db)

    assert result == {"message": "删除成功", "deleted_conversations": 3}
    assert calls[0][0] is project
    assert db.commits == 1
