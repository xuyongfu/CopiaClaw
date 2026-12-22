"""覆盖 run_submission_service 统一提交入口参数校验、会话/项目绑定与 intake/finalize 编排的单元测试。"""
from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from copiaclaw.services import run_submission_service as svc
from copiaclaw.services.agent_request_queue_service import IntakeResult
from copiaclaw.services.input_message_service import build_chat_input_message
from copiaclaw.services.workdir_service import WorkdirBinding


class _EmptyRequestRepo:
    """始终查不到 Request 的 AgentRunRequestRepository 替身。"""
    def __init__(self, db):
        """忽略数据库会话参数。"""
        del db

    async def get_by_request_id(self, request_id):
        """忽略 request_id 并返回 None。"""
        del request_id
        return None


class _EmptyRunRepo:
    """始终查不到 Run 的 AgentRunRepository 替身。"""
    def __init__(self, db):
        """忽略数据库会话参数。"""
        del db

    async def get_run_by_request_id(self, request_id):
        """忽略 request_id 并返回 None。"""
        del request_id
        return None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "channel", "detail"),
    [
        ("x" * 33, "web", "Run origin source 不能超过 32 个字符"),
        ("chat", "x" * 33, "Run origin channel 不能超过 32 个字符"),
    ],
)
async def test_submit_run_command_rejects_overlong_origin_before_repository_access(source, channel, detail):
    """source 或 channel 超过 32 字符时在访问仓储前以 422 拒绝并给出字段提示。"""
    command = svc.RunSubmissionCommand(
        agent_slug="translator",
        thread_id="thread-1",
        request_id="req-1",
        input_message=build_chat_input_message("hello"),
        origin=svc.RunOrigin(source=source, channel=channel),
    )

    with pytest.raises(HTTPException) as exc_info:
        await svc.submit_run_command(
            command=command,
            current_user=SimpleNamespace(uid="user-1"),
            db=object(),
        )

    assert exc_info.value.status_code == 422
    assert exc_info.value.detail == detail


@pytest.mark.asyncio
async def test_submit_run_command_shares_conversation_intake_and_finalize(monkeypatch: pytest.MonkeyPatch):
    """支持 create_conversation 的提交路径完成会话创建、origin 元数据归并、workdir 绑定、intake 与 finalize，并返回规范响应。"""
    calls: dict[str, object] = {}
    current_user = SimpleNamespace(uid="user-1", role="user")

    class Db:
        """提供空 begin_nested 异步上下文的会话替身。"""
        @asynccontextmanager
        async def begin_nested(self):
            """直接 yield，模拟嵌套事务成功。"""
            yield

    class AgentRepo:
        """按 slug 返回可见主智能体的仓储替身。"""
        def __init__(self, db):
            """忽略数据库会话参数。"""
            del db

        async def get_visible_by_slug(self, *, slug: str, user, kind="main"):
            """断言当前用户和 kind=main，返回 ChatbotAgent 描述。"""
            assert user is current_user
            assert kind == "main"
            return SimpleNamespace(slug=slug, backend_id="ChatbotAgent")

    class ProjectRepo:
        """记录项目锁定查询并返回目标 managed Project 的仓储替身。"""
        def __init__(self, db):
            """忽略数据库会话参数。"""
            del db

        async def lock_active_for_user(self, project_id, uid):
            """记录 (project_id, uid) 并返回预置 Project。"""
            calls["project_lookup"] = (project_id, uid)
            return SimpleNamespace(
                id=project_id,
                uid="user-1",
                workdir_path=f"projects/{project_id}",
                directory_mode="managed",
            )

    class ConvRepo:
        """断言线程缺失并记录新建对话参数的仓储替身。"""
        def __init__(self, db):
            """忽略数据库会话参数。"""
            del db

        async def get_conversation_by_thread_id(self, thread_id: str):
            """记录 thread_id 并模拟对话不存在。"""
            calls["thread_id"] = thread_id
            return None

        async def add_conversation(self, **kwargs):
            """记录对话参数并返回带 id、thread_id、project_id 的对象。"""
            calls["conversation"] = kwargs
            return SimpleNamespace(
                id=1,
                thread_id=kwargs["thread_id"],
                project_id=kwargs["project_id"],
            )

    async def fake_intake_request(**kwargs):
        """记录 intake 参数并返回已派发 IntakeResult，复用传入 workdir 绑定。"""
        calls["intake"] = kwargs
        return IntakeResult(
            request_id="req-1",
            status="dispatched",
            queue_policy="enqueue",
            queue_position=None,
            message_id=10,
            run_id="run-1",
            thread_id="thread-1",
            workdir_binding=kwargs["workdir_binding"],
        )

    async def fake_finalize_intake(**kwargs):
        """记录 finalize 参数而不执行后续动作。"""
        calls["finalize"] = kwargs

    monkeypatch.setattr(svc, "AgentRepository", AgentRepo)
    monkeypatch.setattr(svc, "AgentRunRequestRepository", _EmptyRequestRepo)
    monkeypatch.setattr(svc, "AgentRunRepository", _EmptyRunRepo)
    monkeypatch.setattr(svc, "ConversationRepository", ConvRepo)
    monkeypatch.setattr(svc, "ProjectRepository", ProjectRepo)

    async def fake_create_implicit_project(**kwargs):
        """记录隐式项目创建参数并返回固定 managed Project。"""
        calls["project"] = kwargs
        return SimpleNamespace(
            id="11111111-1111-4111-8111-111111111111",
            uid="user-1",
            workdir_path="projects/11111111-1111-4111-8111-111111111111",
            directory_mode="managed",
        )

    async def fake_resolve_binding(**kwargs):
        """记录项目参数并为新对话返回 managed WorkdirBinding。"""
        conversation = kwargs["conversation"]
        calls["binding_project"] = kwargs.get("project")
        return WorkdirBinding(
            conversation_id=conversation.id,
            thread_id=conversation.thread_id,
            uid="user-1",
            project_id=conversation.project_id,
            workdir_path="projects/11111111-1111-4111-8111-111111111111",
            directory_mode="managed",
        )

    monkeypatch.setattr(svc, "create_implicit_project", fake_create_implicit_project)
    monkeypatch.setattr(svc, "resolve_conversation_workdir_binding", fake_resolve_binding)
    monkeypatch.setattr(svc.agent_manager, "get_agent", lambda backend_id: object())
    monkeypatch.setattr(svc, "intake_request", fake_intake_request)
    monkeypatch.setattr(svc, "finalize_intake", fake_finalize_intake)

    command = svc.RunSubmissionCommand(
        agent_slug="translator",
        thread_id="thread-1",
        request_id="req-1",
        input_message=build_chat_input_message("hello"),
        origin=svc.RunOrigin(
            source="agent_call",
            channel="api",
            external_id="external-1",
            metadata={
                "source": "spoofed",
                "channel": "spoofed",
                "agent_invocation_meta": {"trace_id": "trace-1"},
            },
        ),
        request_metadata={"request_id": "req-1", "channel": "spoofed"},
        model_spec="provider:model",
        create_conversation=True,
        conversation_title="Agent Call Run",
        conversation_project_id="11111111-1111-4111-8111-111111111111",
    )

    result = await svc.submit_run_command(command=command, current_user=current_user, db=Db())

    assert calls["conversation"]["metadata"] == {
        "source": "agent_call",
        "channel": "api",
        "agent_invocation_meta": {"trace_id": "trace-1"},
    }
    assert calls["project_lookup"] == ("11111111-1111-4111-8111-111111111111", "user-1")
    assert calls["binding_project"].id == "11111111-1111-4111-8111-111111111111"
    assert calls["conversation"]["project_id"] == "11111111-1111-4111-8111-111111111111"
    assert calls["intake"]["source"] == "agent_call"
    assert calls["intake"]["channel"] == "api"
    assert calls["intake"]["external_id"] == "external-1"
    assert calls["intake"]["origin_metadata"] == {"agent_invocation_meta": {"trace_id": "trace-1"}}
    assert calls["intake"]["meta"] == {
        "request_id": "req-1",
        "channel": "api",
        "agent_invocation_meta": {"trace_id": "trace-1"},
    }
    assert calls["intake"]["workdir_binding"].workdir_path == (
        "projects/11111111-1111-4111-8111-111111111111"
    )
    assert result == {
        "request_id": "req-1",
        "status": "dispatched",
        "queue_policy": "enqueue",
        "queue_position": None,
        "message_id": 10,
        "run_id": "run-1",
        "stream_url": "/api/agent/runs/run-1/events",
        "request_events_url": None,
        "thread_id": "thread-1",
    }
    assert calls["finalize"]["intake"].run_id == "run-1"
    assert calls["finalize"]["intake"].workdir_binding.uid == "user-1"
    assert calls["finalize"]["intake"].workdir_binding.materialize_managed is True


@pytest.mark.asyncio
async def test_submit_run_command_requires_existing_conversation_for_web_chat(
    monkeypatch: pytest.MonkeyPatch,
):
    """非 create_conversation 的 Web Chat 在对话线程不存在时返回 404 且不创建对话。"""
    current_user = SimpleNamespace(uid="user-1", role="user")

    class AgentRepo:
        """按 slug 返回可见主智能体的仓储替身。"""
        def __init__(self, db):
            """忽略数据库会话参数。"""
            del db

        async def get_visible_by_slug(self, *, slug: str, user, kind="main"):
            """忽略用户与 kind，返回 ChatbotAgent 描述。"""
            del user, kind
            return SimpleNamespace(slug=slug, backend_id="ChatbotAgent")

    class ConvRepo:
        """模拟对话线程不存在的仓储替身。"""
        def __init__(self, db):
            """忽略数据库会话参数。"""
            del db

        async def get_conversation_by_thread_id(self, thread_id: str):
            """忽略线程并返回 None。"""
            del thread_id
            return None

        async def add_conversation(self, **kwargs):
            """断言 Web Chat 不得创建对话。"""
            raise AssertionError(f"web chat must not create a conversation: {kwargs}")

    monkeypatch.setattr(svc, "AgentRepository", AgentRepo)
    monkeypatch.setattr(svc, "AgentRunRequestRepository", _EmptyRequestRepo)
    monkeypatch.setattr(svc, "AgentRunRepository", _EmptyRunRepo)
    monkeypatch.setattr(svc, "ConversationRepository", ConvRepo)
    monkeypatch.setattr(svc.agent_manager, "get_agent", lambda backend_id: object())

    command = svc.RunSubmissionCommand(
        agent_slug="translator",
        thread_id="missing-thread",
        request_id="req-1",
        input_message=build_chat_input_message("hello"),
        origin=svc.RunOrigin(source="chat", channel="web"),
    )

    with pytest.raises(HTTPException) as exc_info:
        await svc.submit_run_command(command=command, current_user=current_user, db=object())

    assert exc_info.value.status_code == 404
