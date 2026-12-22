"""覆盖 Conversation 授权 Workdir 解析与访问边界：scope 相对路径解析、Project Workdir 绑定、跨用户拒绝，以及 linked Workdir 不触发 managed 物化。"""
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from copiaclaw.services import workdir_service as svc
from copiaclaw.workspace.workdir import Workdir


def test_workdir_access_resolves_only_scope_relative_paths():
    """验证 AuthorizedWorkdir 以 Workdir scope 解析根路径、子路径与回写路径，并拒绝相对路径、父级逃逸和反斜杠路径。"""
    workspace = object()
    workdir = Workdir("projects/11111111-1111-4111-8111-111111111111", workspace)
    access = svc.AuthorizedWorkdir(
        conversation_id=1,
        thread_id="thread-1",
        uid="user-1",
        workdir=workdir,
        project_id="project-1",
        directory_mode="managed",
    )

    assert access.workdir.workspace is workspace
    assert access.workdir.resolve_path("/") == "/projects/11111111-1111-4111-8111-111111111111"
    assert (
        access.workdir.resolve_path("/outputs/report.md")
        == "/projects/11111111-1111-4111-8111-111111111111/outputs/report.md"
    )
    assert (
        access.workdir.scope_path("/projects/11111111-1111-4111-8111-111111111111/outputs/report.md")
        == "/outputs/report.md"
    )
    for invalid in ("relative.txt", "/../escape", "\\escape"):
        with pytest.raises(ValueError):
            access.workdir.resolve_path(invalid)


@pytest.mark.asyncio
async def test_binding_uses_project_workdir(monkeypatch: pytest.MonkeyPatch):
    """验证 resolve_authorized_workdir 按会话关联 Project 打开持久 Workdir，并返回绑定快照与用户归属。"""
    conversation = SimpleNamespace(
        id=1,
        thread_id="thread-1",
        uid="user-1",
        status="active",
        project_id="project-1",
    )

    class _ConversationRepository:
        """ConversationRepository 桩：固定按 thread_id 返回预置测试会话。"""
        def __init__(self, _db):
            """忽略数据库会话参数；桩无需持久化状态。"""
            pass

        async def get_conversation_by_thread_id(self, _thread_id):
            """按 thread_id 返回预置 Conversation 快照。"""
            return conversation

    opened = {}

    class _Workdir:
        """Workdir 桩：记录 open_existing 参数并暴露相对路径、根路径与 workspace。"""
        relative_path = "projects/11111111-1111-4111-8111-111111111111"
        root_path = f"/{relative_path}"
        workspace = SimpleNamespace(uid="user-1")

        @classmethod
        def open_existing(cls, uid, workdir_path):
            """记录打开参数并返回固定相对路径的 Workdir 实例。"""
            opened.update(uid=uid, workdir_path=workdir_path)
            return cls()

    class _ProjectRepository:
        """ProjectRepository 桩：断言按用户查询 Project 并返回 managed Workdir 配置。"""
        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def get_for_user(self, project_id, uid):
            """断言 project_id 与 uid 归属后返回 Project 快照。"""
            assert (project_id, uid) == ("project-1", "user-1")
            return SimpleNamespace(
                id="project-1",
                uid="user-1",
                workdir_path="projects/11111111-1111-4111-8111-111111111111",
                directory_mode="managed",
            )

    monkeypatch.setattr(svc, "ConversationRepository", _ConversationRepository)
    monkeypatch.setattr(svc, "ProjectRepository", _ProjectRepository)
    monkeypatch.setattr(svc, "Workdir", _Workdir)

    binding = await svc.resolve_authorized_workdir(thread_id="thread-1", uid="user-1", db=object())

    assert binding.workdir_path == "projects/11111111-1111-4111-8111-111111111111"
    assert binding.workdir.root_path == "/projects/11111111-1111-4111-8111-111111111111"
    assert binding.workdir.workspace.uid == "user-1"
    assert opened == {"uid": "user-1", "workdir_path": "projects/11111111-1111-4111-8111-111111111111"}


@pytest.mark.asyncio
async def test_binding_rejects_cross_user_conversation(monkeypatch: pytest.MonkeyPatch):
    """验证会话 UID 与请求用户不一致时返回 404，不泄露跨用户 Workdir。"""
    conversation = SimpleNamespace(
        id=1,
        thread_id="thread-1",
        uid="other-user",
        status="active",
        project_id="project-1",
    )

    class _ConversationRepository:
        """ConversationRepository 桩：返回归属其他用户的会话。"""
        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def get_conversation_by_thread_id(self, _thread_id):
            """返回跨用户预置 Conversation 快照。"""
            return conversation

    monkeypatch.setattr(svc, "ConversationRepository", _ConversationRepository)

    with pytest.raises(HTTPException) as exc:
        await svc.resolve_authorized_workdir(thread_id="thread-1", uid="user-1", db=object())

    assert exc.value.status_code == 404


@pytest.mark.asyncio
async def test_binding_resolves_project_workdir_without_conversation_path(monkeypatch: pytest.MonkeyPatch):
    """验证 linked Project 的 Workdir 仅从 Project 记录解析，不依赖 Conversation 路径并保留 directory_mode。"""
    conversation = SimpleNamespace(
        id=1,
        thread_id="thread-1",
        uid="user-1",
        status="active",
        project_id="project-1",
    )

    class _ConversationRepository:
        """ConversationRepository 桩：返回当前用户测试会话。"""
        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def get_conversation_by_thread_id(self, _thread_id):
            """按 thread_id 返回当前用户 Conversation 快照。"""
            return conversation

    class _ProjectRepository:
        """ProjectRepository 桩：返回 linked 目录模式的 Project。"""
        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def get_for_user(self, project_id, uid):
            """断言归属查询并返回 linked Project 快照。"""
            assert (project_id, uid) == ("project-1", "user-1")
            return SimpleNamespace(
                id="project-1",
                uid="user-1",
                workdir_path="client/demo",
                directory_mode="linked",
            )

    class _Workdir:
        """Workdir 桩：暴露 linked 相对路径并校验 open_existing 参数。"""
        relative_path = "client/demo"

        @classmethod
        def open_existing(cls, uid, workdir_path):
            """断言以用户与 Project Workdir 路径打开已有目录。"""
            assert (uid, workdir_path) == ("user-1", "client/demo")
            return cls()

    monkeypatch.setattr(svc, "ConversationRepository", _ConversationRepository)
    monkeypatch.setattr(svc, "ProjectRepository", _ProjectRepository)
    monkeypatch.setattr(svc, "Workdir", _Workdir)

    binding = await svc.resolve_authorized_workdir(thread_id="thread-1", uid="user-1", db=object())

    assert binding.project_id == "project-1"
    assert binding.directory_mode == "linked"
    assert binding.workdir_path == "client/demo"


@pytest.mark.asyncio
async def test_ensure_linked_workdir_opens_existing_without_materializing(monkeypatch: pytest.MonkeyPatch):
    """验证 linked Conversation 只打开既有 Workdir，不调用 managed 物化逻辑。"""
    conversation = SimpleNamespace(id=1, thread_id="thread-1", project_id="project-1", uid="user-1")

    async def resolve_binding(**_kwargs):
        """返回 linked Workdir 绑定快照供被测函数使用。"""
        return svc.WorkdirBinding(
            conversation_id=1,
            thread_id="thread-1",
            uid="user-1",
            project_id="project-1",
            workdir_path="client/demo",
            directory_mode="linked",
        )

    opened = []

    class _Workdir:
        """只记录 open_existing 调用的 Workdir 桩。"""
        @classmethod
        def open_existing(cls, uid, workdir_path):
            """记录打开请求的 (uid, workdir_path)。"""
            opened.append((uid, workdir_path))

    monkeypatch.setattr(svc, "resolve_conversation_workdir_binding", resolve_binding)
    monkeypatch.setattr(svc, "Workdir", _Workdir)
    monkeypatch.setattr(
        svc,
        "ensure_bound_user_workdir",
        lambda *_args: pytest.fail("linked Workdir 不能走 managed 物化"),
    )

    result = await svc.ensure_conversation_workdir_available(
        conversation=conversation,
        uid="user-1",
        db=object(),
    )

    assert result == "client/demo"
    assert opened == [("user-1", "client/demo")]
