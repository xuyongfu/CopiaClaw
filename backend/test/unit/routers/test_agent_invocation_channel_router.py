"""Channel 消息入口单元测试：覆盖请求 schema 边界、普通消息转统一提交、slash command 处理及中断/审批冲突语义。"""
from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

router = importlib.import_module("server.routers.agent_invocation_channel_router")


def _payload(text: str, **kwargs):
    """构造默认指向 default-chatbot/thread-1 的 ChannelMessageRequest，并允许覆盖字段。"""
    values = {
        "agent_slug": "default-chatbot",
        "thread_id": "thread-1",
        "message": {"type": "text", "text": text},
        "message_id": "message-1",
    }
    values.update(kwargs)
    return router.ChannelMessageRequest(
        **values,
    )


def test_channel_rejects_overlong_message_id_at_schema_boundary():
    """验证 message_id 超过 128 字符在 Pydantic schema 边界被拒绝。"""
    with pytest.raises(ValidationError):
        _payload("你好", message_id="x" * 129)


def test_channel_rejects_overlong_channel_at_schema_boundary():
    """验证 channel 超过 32 字符在 Pydantic schema 边界被拒绝。"""
    with pytest.raises(ValidationError):
        _payload("你好", channel="x" * 33)


@pytest.mark.asyncio
async def test_plain_channel_text_uses_shared_submission(monkeypatch: pytest.MonkeyPatch):
    """验证普通文本经共享提交服务创建 Run，并携带 channel 来源、外部 ID 与 steer 队列策略。"""
    calls: dict[str, object] = {}

    async def fake_submit_run_command(*, command, **_kwargs):
        """记录提交命令并返回最小 dispatched 结果。"""
        calls["command"] = command
        return {"run_id": "run-1", "thread_id": command.thread_id, "status": "dispatched"}

    class EmptyRunRepo:
        """返回无历史 Run 的 AgentRunRepository 替身。"""
        def __init__(self, db):
            """忽略传入数据库会话。"""
            del db

        async def get_run_by_request_id(self, request_id: str):
            """始终返回 None，表示无已存在请求。"""
            del request_id
            return None

        async def get_latest_chat_or_resume_run(self, **_kwargs):
            """始终返回 None，表示无线程历史 Run。"""
            return None

    monkeypatch.setattr(router, "submit_run_command", fake_submit_run_command)
    monkeypatch.setattr(router, "AgentRunRepository", EmptyRunRepo)
    result = await router.receive_channel_message(
        _payload("你好", channel="cli", account_id="local", chat_id="chat-1"),
        current_user=SimpleNamespace(uid="user-1"),
        db=object(),
    )

    assert result["kind"] == "run"
    assert calls["command"].origin.source == "channel"
    assert calls["command"].origin.channel == "cli"
    assert calls["command"].origin.external_id == "message-1"
    assert calls["command"].queue_policy == "steer"


@pytest.mark.asyncio
async def test_channel_rejects_whitespace_text_before_submission(monkeypatch: pytest.MonkeyPatch):
    """验证空白文本在进入提交服务前返回 422 及明确错误信息。"""
    async def fail_submit(**_kwargs):
        """若被调用则断言失败，确保空白消息不创建提交。"""
        raise AssertionError("空白消息不应进入提交服务")

    monkeypatch.setattr(router, "submit_run_command", fail_submit)

    with pytest.raises(HTTPException) as exc:
        await router.receive_channel_message(
            _payload("   "),
            current_user=SimpleNamespace(uid="user-1"),
            db=object(),
        )

    assert exc.value.status_code == 422
    assert exc.value.detail == "text 不能为空"


@pytest.mark.asyncio
async def test_channel_uses_request_id_as_external_id_when_message_id_missing(monkeypatch: pytest.MonkeyPatch):
    """验证缺少 message_id 时以 request_id 作为 external_id 并使用请求 ID 提交。"""
    calls: dict[str, object] = {}

    async def fake_submit_run_command(*, command, **_kwargs):
        """记录提交命令并返回最小 dispatched 结果。"""
        calls["command"] = command
        return {"run_id": "run-1", "thread_id": command.thread_id, "status": "dispatched"}

    class EmptyRunRepo:
        """返回无历史 Run 的 AgentRunRepository 替身。"""
        def __init__(self, db):
            """忽略传入数据库会话。"""
            del db

        async def get_run_by_request_id(self, request_id: str):
            """始终返回 None，表示无已存在请求。"""
            del request_id
            return None

        async def get_latest_chat_or_resume_run(self, **_kwargs):
            """始终返回 None，表示无线程历史 Run。"""
            return None

    monkeypatch.setattr(router, "submit_run_command", fake_submit_run_command)
    monkeypatch.setattr(router, "AgentRunRepository", EmptyRunRepo)
    await router.receive_channel_message(
        router.ChannelMessageRequest(
            agent_slug="default-chatbot",
            thread_id="thread-1",
            request_id="request-1",
            message={"type": "text", "text": "你好"},
        ),
        current_user=SimpleNamespace(uid="user-1"),
        db=object(),
    )

    assert calls["command"].request_id == "request-1"
    assert calls["command"].origin.external_id == "request-1"


@pytest.mark.asyncio
async def test_state_command_does_not_submit(monkeypatch: pytest.MonkeyPatch):
    """验证 /state 仅查询 Agent 状态并返回 command 响应，不创建 Request。"""
    async def fail_submit(**_kwargs):
        """若被调用则断言失败，确保 /state 不提交运行。"""
        raise AssertionError("/state must not create a Request")

    async def fake_state(**_kwargs):
        """返回固定 Agent 状态视图。"""
        return {"agent_state": {"todos": []}}

    monkeypatch.setattr(router, "submit_run_command", fail_submit)
    monkeypatch.setattr(router, "get_agent_state_view", fake_state)
    result = await router.receive_channel_message(
        _payload("/state"),
        current_user=SimpleNamespace(uid="user-1"),
        db=object(),
    )
    assert result == {
        "kind": "command",
        "command": "state",
        "thread_id": "thread-1",
        "state": {"agent_state": {"todos": []}},
    }


@pytest.mark.asyncio
async def test_approve_command_creates_resume_without_submit(monkeypatch: pytest.MonkeyPatch):
    """验证 /approve 针对 human_approval_required 的最新中断 Run 创建 resume，不经过普通提交队列。"""
    class RunRepo:
        """模拟最新 Run 为等待工具审批中断的 AgentRunRepository。"""
        def __init__(self, db):
            """忽略传入数据库会话。"""
            del db

        async def get_run_by_request_id(self, request_id: str):
            """返回 None，表示请求 ID 尚未对应 Run。"""
            del request_id
            return None

        async def get_latest_chat_or_resume_run(self, **_kwargs):
            """返回等待人工审批中断的父 Run。"""
            return SimpleNamespace(id="run-parent", status="interrupted", error_type="human_approval_required")

    calls: dict[str, object] = {}

    async def fake_create_agent_run_view(**kwargs):
        """记录创建 resume 的参数并返回最小 Run 视图。"""
        calls["kwargs"] = kwargs
        return {"run_id": "run-resume", "status": "pending", "thread_id": kwargs["thread_id"]}

    async def fail_submit(**_kwargs):
        """若被调用则断言失败，确保 /approve 不走普通提交。"""
        raise AssertionError("/approve must not create a Request")

    monkeypatch.setattr(router, "AgentRunRepository", RunRepo)
    monkeypatch.setattr(router, "create_agent_run_view", fake_create_agent_run_view)
    monkeypatch.setattr(router, "submit_run_command", fail_submit)
    result = await router.receive_channel_message(
        _payload("/approve"),
        current_user=SimpleNamespace(uid="user-1"),
        db=object(),
    )

    assert result["command"] == "approve"
    assert result["run"]["run_id"] == "run-resume"
    assert calls["kwargs"]["created_by_run_id"] == "run-parent"
    assert calls["kwargs"]["resume"] == {"decisions": [{"type": "approve"}]}


@pytest.mark.asyncio
async def test_approve_command_reuses_existing_resume_when_it_is_latest(monkeypatch: pytest.MonkeyPatch):
    """验证 /approve 复用同 request_id 且已是线程最新 Run 的既有 resume，并沿用其父 Run 关系。"""
    existing_run = SimpleNamespace(
        id="resume-run",
        uid="user-1",
        agent_slug="default-chatbot",
        conversation_thread_id="thread-1",
        run_type="resume",
        status="pending",
        request_id="request-1",
        created_by_run_id="parent-run",
    )

    class RunRepo:
        """同时按 request_id 与线程最新查询返回同一条 resume Run 的仓储替身。"""
        def __init__(self, db):
            """忽略传入数据库会话。"""
            del db

        async def get_run_by_request_id(self, request_id: str):
            """断言 request_id 匹配并返回既有 resume。"""
            assert request_id == "request-1"
            return existing_run

        async def get_latest_chat_or_resume_run(self, **_kwargs):
            """返回作为线程最新 Run 的既有 resume。"""
            return existing_run

    async def fake_create_agent_run_view(**kwargs):
        """断言沿用既有 resume 的父 Run 并返回对应视图。"""
        assert kwargs["created_by_run_id"] == "parent-run"
        return {
            "run_id": existing_run.id,
            "thread_id": existing_run.conversation_thread_id,
            "status": existing_run.status,
            "request_id": existing_run.request_id,
            "stream_url": f"/api/agent/runs/{existing_run.id}/events",
        }

    monkeypatch.setattr(router, "AgentRunRepository", RunRepo)
    monkeypatch.setattr(router, "create_agent_run_view", fake_create_agent_run_view)

    result = await router.receive_channel_message(
        _payload("/approve", request_id="request-1"),
        current_user=SimpleNamespace(uid="user-1"),
        db=object(),
    )

    assert result["command"] == "approve"
    assert result["run"]["run_id"] == "resume-run"


@pytest.mark.asyncio
async def test_approve_command_rejects_request_id_from_older_resume(monkeypatch: pytest.MonkeyPatch):
    """验证 request_id 已绑定到非最新历史的旧 resume 时返回 409 冲突。"""
    existing_run = SimpleNamespace(
        id="old-resume",
        uid="user-1",
        agent_slug="default-chatbot",
        conversation_thread_id="thread-1",
        run_type="resume",
        status="completed",
        request_id="request-1",
        created_by_run_id="old-parent",
    )
    latest_run = SimpleNamespace(
        id="new-parent",
        status="interrupted",
        error_type="human_approval_required",
    )

    class RunRepo:
        """request_id 返回旧 resume，而最新 Run 为另一等待审批的父 Run。"""
        def __init__(self, db):
            """忽略传入数据库会话。"""
            del db

        async def get_run_by_request_id(self, request_id: str):
            """断言 request_id 并返回旧 resume。"""
            assert request_id == "request-1"
            return existing_run

        async def get_latest_chat_or_resume_run(self, **_kwargs):
            """返回当前最新等待审批的父 Run。"""
            return latest_run

    monkeypatch.setattr(router, "AgentRunRepository", RunRepo)

    with pytest.raises(HTTPException) as exc:
        await router.receive_channel_message(
            _payload("/approve", request_id="request-1"),
            current_user=SimpleNamespace(uid="user-1"),
            db=object(),
        )

    assert exc.value.status_code == 409
    assert exc.value.detail == "request_id 冲突"


@pytest.mark.asyncio
async def test_channel_does_not_treat_question_interrupt_as_approval(monkeypatch: pytest.MonkeyPatch):
    """验证线程停在 ask_user_question 中断时普通消息返回 409 且明确不支持该中断类型。"""
    class RunRepo:
        """返回处于提问中断状态的最新 Run 的仓储替身。"""
        def __init__(self, db):
            """忽略传入数据库会话。"""
            del db

        async def get_run_by_request_id(self, request_id: str):
            """返回 None，表示无已存在请求。"""
            del request_id
            return None

        async def get_latest_chat_or_resume_run(self, **_kwargs):
            """返回 ask_user_question_required 中断 Run。"""
            return SimpleNamespace(id="run-parent", status="interrupted", error_type="ask_user_question_required")

    monkeypatch.setattr(router, "AgentRunRepository", RunRepo)
    with pytest.raises(HTTPException) as exc:
        await router.receive_channel_message(
            _payload("继续"),
            current_user=SimpleNamespace(uid="user-1"),
            db=object(),
        )
    assert exc.value.status_code == 409
    assert exc.value.detail["code"] == "ask_user_question_unsupported"
