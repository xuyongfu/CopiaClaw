"""Agent 请求队列服务单元测试。"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import pytest_asyncio
from sqlalchemy import func as sa_func
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from copiaclaw.services.agent_request_queue_service import (
    DispatchResult,
    IntakeResult,
    NOT_IMPLEMENTED_QUEUE_POLICIES,
    cancel_queued_request,
    finalize_dispatch,
    finalize_intake,
    intake_request,
    steer_queued_request,
    validate_queue_policy,
)
from copiaclaw.services.workdir_service import WorkdirBinding
from copiaclaw.storage.postgres.models_business import AgentRunRequest, Base, Message
from copiaclaw.utils.datetime_utils import utc_now_naive

pytestmark = [pytest.mark.unit]


# ── finalize 顺序 ──


@pytest.mark.asyncio
async def test_finalize_dispatch_materializes_workdir_after_commit_before_enqueue(
    monkeypatch: pytest.MonkeyPatch,
):
    """验证派发收尾先提交事务，再按绑定物化工作目录，最后才投递 Run 入队。"""
    events: list[str] = []

    class Db:
        """记录 commit 顺序的数据库替身。"""
        async def commit(self):
            """记录提交事件供顺序断言。"""
            events.append("commit")

    def ensure_workdir(uid: str, workdir_path: str):
        """断言 uid 与工作目录路径并记录物化步骤。"""
        assert uid == "user-1"
        assert workdir_path == "projects/11111111-1111-4111-8111-111111111111"
        events.append("materialize")

    async def enqueue(run_id: str):
        """断言 Run ID 并记录入队步骤。"""
        assert run_id == "run-1"
        events.append("enqueue")

    from copiaclaw.services import agent_request_queue_service as service

    monkeypatch.setattr(service, "ensure_bound_user_workdir", ensure_workdir)
    monkeypatch.setattr(service, "enqueue_agent_run", enqueue)

    await finalize_dispatch(
        db=Db(),
        dispatch=DispatchResult(
            request_id="request-1",
            run_id="run-1",
            workdir_binding=WorkdirBinding(
                conversation_id=1,
                thread_id="thread-1",
                uid="user-1",
                project_id="project-1",
                workdir_path="projects/11111111-1111-4111-8111-111111111111",
                directory_mode="managed",
            ),
        ),
    )

    assert events == ["commit", "materialize", "enqueue"]


@pytest.mark.asyncio
async def test_finalize_dispatch_does_not_materialize_when_commit_fails(monkeypatch: pytest.MonkeyPatch):
    """Owner 事务失败时不得留下无归属的 managed 目录。"""

    class Db:
        """提交时抛出异常的数据库替身。"""
        async def commit(self):
            """抛出 RuntimeError 模拟提交失败。"""
            raise RuntimeError("commit failed")

    from copiaclaw.services import agent_request_queue_service as service

    monkeypatch.setattr(
        service,
        "ensure_bound_user_workdir",
        lambda *_args: pytest.fail("commit 失败后不应物化目录"),
    )
    monkeypatch.setattr(
        service,
        "enqueue_agent_run",
        lambda *_args: pytest.fail("commit 失败后不应投递 Run"),
    )

    with pytest.raises(RuntimeError, match="commit failed"):
        await finalize_dispatch(
            db=Db(),
            dispatch=DispatchResult(
                request_id="request-1",
                run_id="run-1",
                workdir_binding=WorkdirBinding(
                    conversation_id=1,
                    thread_id="thread-1",
                    uid="user-1",
                    project_id="project-1",
                    workdir_path="projects/project-1",
                    directory_mode="managed",
                ),
            ),
        )


@pytest.mark.asyncio
async def test_finalize_queued_intake_recovers_missing_managed_workdir(monkeypatch: pytest.MonkeyPatch):
    """排队请求提交后仍需幂等恢复 managed Project 目录。"""

    events: list[str] = []

    class Db:
        """记录提交顺序的数据库替身。"""
        async def commit(self):
            """记录提交事件。"""
            events.append("commit")

    def ensure_workdir(uid: str, workdir_path: str):
        """断言绑定参数并记录物化步骤。"""
        assert (uid, workdir_path) == ("user-1", "projects/project-1")
        events.append("materialize")

    from copiaclaw.services import agent_request_queue_service as service

    monkeypatch.setattr(service, "ensure_bound_user_workdir", ensure_workdir)

    await finalize_intake(
        db=Db(),
        intake=IntakeResult(
            request_id="request-1",
            status="queued",
            queue_policy="enqueue",
            message_id=1,
            thread_id="thread-1",
            queue_position=1,
            workdir_binding=WorkdirBinding(
                conversation_id=1,
                thread_id="thread-1",
                uid="user-1",
                project_id="project-1",
                workdir_path="projects/project-1",
                directory_mode="managed",
            ),
        ),
    )

    assert events == ["commit", "materialize"]


@pytest.mark.asyncio
async def test_finalize_rejected_intake_uses_its_workdir_binding(monkeypatch: pytest.MonkeyPatch):
    """拒绝请求也沿用 intake 快照完成提交后的目录收敛。"""

    events: list[str] = []

    class Db:
        """记录提交顺序的数据库替身。"""
        async def commit(self):
            """记录提交事件。"""
            events.append("commit")

    monkeypatch.setattr(
        "copiaclaw.services.agent_request_queue_service.ensure_bound_user_workdir",
        lambda uid, path: events.append(f"materialize:{uid}:{path}"),
    )

    await finalize_intake(
        db=Db(),
        intake=IntakeResult(
            request_id="request-1",
            status="rejected",
            queue_policy="reject",
            message_id=1,
            thread_id="thread-1",
            workdir_binding=WorkdirBinding(
                conversation_id=1,
                thread_id="thread-1",
                uid="user-1",
                project_id="project-1",
                workdir_path="projects/project-1",
                directory_mode="managed",
            ),
        ),
    )

    assert events == ["commit", "materialize:user-1:projects/project-1"]


@pytest.mark.asyncio
async def test_recover_pending_dispatches_isolates_failed_scope(monkeypatch: pytest.MonkeyPatch):
    """一个损坏 scope 不得阻断其他 pending Run 的恢复。"""

    class Result:
        """测试用查询结果包装，保存预置行数据。"""
        def __init__(self, rows):
            """保存预置行数据。"""
            self.rows = rows

        def all(self):
            """返回全部预置行数据。"""
            return self.rows

    class Db:
        """首次查询返回待恢复 scope 列表、后续返回空结果的数据库替身。"""
        calls = 0

        async def execute(self, _statement):
            """按调用次数返回 scope 列表或空列表。"""
            self.calls += 1
            return Result(
                [("user-1", "main", "bad-thread"), ("user-1", "main", "good-thread")] if self.calls == 1 else []
            )

    @asynccontextmanager
    async def session_context():
        """提供伪造数据库会话的异步上下文。"""
        yield Db()

    recovered: list[str] = []

    async def dispatch_next_request(**kwargs):
        """对 bad-thread 抛错、对 good-thread 记录成功的调度替身。"""
        if kwargs["thread_id"] == "bad-thread":
            raise RuntimeError("broken scope")
        recovered.append(kwargs["thread_id"])
        return "run-good"

    from copiaclaw.services import agent_request_queue_service as service

    monkeypatch.setattr(service.pg_manager, "get_async_session_context", session_context)
    monkeypatch.setattr(service, "dispatch_next_request", dispatch_next_request)

    await service.recover_pending_dispatches()

    assert recovered == ["good-thread"]


@pytest.mark.asyncio
async def test_pending_linked_run_is_enqueued_without_opening_missing_directory(monkeypatch: pytest.MonkeyPatch):
    """linked 目录失效由 worker 记为终态，不能卡在 pending 且未投递。"""

    events: list[str] = []
    conversation = SimpleNamespace(
        id=1,
        uid="user-1",
        agent_id="main",
        status="active",
        thread_id="thread-1",
        project_id="project-1",
    )

    @asynccontextmanager
    async def session_context():
        """在退出上下文时记录提交事件的伪造会话上下文。"""
        yield object()
        events.append("commit")

    class ConversationRepo:
        """返回固定活跃会话并支持按线程锁定的仓储替身。"""
        def __init__(self, _db):
            """忽略数据库参数。"""
            pass

        async def lock_conversation_by_thread_id(self, _thread_id):
            """返回固定活跃会话。"""
            return conversation

    class RunRepo:
        """返回固定 pending 活跃 Run 的仓储替身。"""
        def __init__(self, _db):
            """忽略数据库参数。"""
            pass

        async def get_active_run_by_thread_for_user(self, **_kwargs):
            """返回固定 pending Run。"""
            return SimpleNamespace(id="run-linked", status="pending")

    async def resolve_binding(**_kwargs):
        """返回 linked 模式缺失目录绑定的解析替身。"""
        return WorkdirBinding(
            conversation_id=1,
            thread_id="thread-1",
            uid="user-1",
            project_id="project-1",
            workdir_path="clients/missing",
            directory_mode="linked",
        )

    async def enqueue(run_id):
        """记录 Run 入队 ID。"""
        events.append(f"enqueue:{run_id}")

    from copiaclaw.services import agent_request_queue_service as service

    monkeypatch.setattr(service.pg_manager, "get_async_session_context", session_context)
    monkeypatch.setattr(service, "ConversationRepository", ConversationRepo)
    monkeypatch.setattr(service, "AgentRunRepository", RunRepo)
    monkeypatch.setattr(service, "resolve_conversation_workdir_binding", resolve_binding)
    monkeypatch.setattr(service, "enqueue_agent_run", enqueue)

    result = await service.dispatch_next_request(uid="user-1", agent_slug="main", thread_id="thread-1")

    assert result == "run-linked"
    assert events == ["commit", "enqueue:run-linked"]


# ── validate_queue_policy ──


@pytest.mark.parametrize("policy", ["enqueue", "reject", "steer"])
def test_validate_queue_policy_accepts_policy(policy):
    """验证已实现的队列策略原样通过校验。"""
    assert validate_queue_policy(policy) == policy


@pytest.mark.parametrize("policy", list(NOT_IMPLEMENTED_QUEUE_POLICIES))
def test_validate_queue_policy_rejects_unimplemented(policy):
    """验证尚未实现的队列策略返回 422。"""
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc_info:
        validate_queue_policy(policy)
    assert exc_info.value.status_code == 422


def test_validate_queue_policy_rejects_unknown():
    """验证未知队列策略返回 422。"""
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc_info:
        validate_queue_policy("unknown")
    assert exc_info.value.status_code == 422


@pytest.mark.asyncio
async def test_intake_rejects_steer_for_unsupported_source(session):
    """验证 agent_call 来源使用 steer 策略时被拒绝并返回 422。"""
    from fastapi import HTTPException
    from copiaclaw.services.input_message_service import build_chat_input_message

    with pytest.raises(HTTPException) as exc_info:
        await intake_request(
            db=session,
            request_id="request-agent-call-steer",
            uid="user-1",
            agent_slug="main",
            thread_id="t1",
            source="agent_call",
            queue_policy="steer",
            input_message=build_chat_input_message("steer"),
            agent_item=MagicMock(),
            agent_backend=MagicMock(),
        )

    assert exc_info.value.status_code == 422


@pytest.mark.asyncio
@pytest.mark.parametrize("active_source", ["chat", "channel"])
async def test_channel_steer_is_accepted_for_active_message_run(
    session, monkeypatch: pytest.MonkeyPatch, active_source: str
):
    """验证 chat/channel 活跃消息 Run 可接受 channel 来源的 steer 请求并保持 queued 状态。"""
    from copiaclaw.services import agent_request_queue_service
    from copiaclaw.services.input_message_service import build_chat_input_message

    async def resolve_config(*_args):
        """返回固定模型与默认工具审批模式。"""
        return "model", "default"

    monkeypatch.setattr(agent_request_queue_service, "resolve_agent_run_config", resolve_config)
    await _seed_thread(session)
    await _seed_active_run(session, source=active_source)

    result = await intake_request(
        db=session,
        request_id="request-channel-steer",
        uid="user-1",
        agent_slug="main",
        thread_id="t1",
        source="channel",
        channel="cli",
        queue_policy="steer",
        input_message=build_chat_input_message("steer"),
        agent_item=MagicMock(),
        agent_backend=MagicMock(),
    )

    assert result.status == "queued"
    assert result.queue_policy == "steer"


@pytest.mark.asyncio
async def test_intake_request_binds_resolved_model_to_conversation(session, monkeypatch: pytest.MonkeyPatch):
    """验证首个请求解析的模型绑定到会话，后续请求沿用会话模型，被 reject 的请求不覆盖已有模型。"""
    from copiaclaw.services import agent_request_queue_service
    from copiaclaw.services.input_message_service import build_chat_input_message
    from copiaclaw.storage.postgres.models_business import Conversation

    resolved_requests = []

    async def resolve_config(model_spec, *_args):
        """记录传入模型规格并返回解析后的配置。"""
        resolved_requests.append(model_spec)
        return model_spec or "provider:agent-default", "default"

    monkeypatch.setattr(agent_request_queue_service, "resolve_agent_run_config", resolve_config)
    await _seed_thread(session)

    first = await intake_request(
        db=session,
        request_id="request-model-a",
        uid="user-1",
        agent_slug="main",
        thread_id="t1",
        input_message=build_chat_input_message("first"),
        agent_item=MagicMock(),
        agent_backend=MagicMock(),
        model_spec="provider:conversation-model",
    )

    conversation = await session.get(Conversation, 10)
    await session.refresh(conversation)
    assert first.status == "dispatched"
    assert conversation.extra_metadata["model_spec"] == "provider:conversation-model"

    second = await intake_request(
        db=session,
        request_id="request-model-b",
        uid="user-1",
        agent_slug="main",
        thread_id="t1",
        input_message=build_chat_input_message("second"),
        agent_item=MagicMock(),
        agent_backend=MagicMock(),
    )
    assert second.status == "queued"
    assert resolved_requests == ["provider:conversation-model", "provider:conversation-model"]

    rejected = await intake_request(
        db=session,
        request_id="request-model-rejected",
        uid="user-1",
        agent_slug="main",
        thread_id="t1",
        queue_policy="reject",
        input_message=build_chat_input_message("rejected"),
        agent_item=MagicMock(),
        agent_backend=MagicMock(),
        model_spec="provider:rejected-model",
    )

    await session.refresh(conversation)
    assert rejected.status == "rejected"
    assert conversation.extra_metadata["model_spec"] == "provider:conversation-model"


@pytest.mark.asyncio
async def test_reject_dispatch_conflict_does_not_change_conversation_model(session, monkeypatch: pytest.MonkeyPatch):
    """验证 reject 请求在立即派发竞争失败时被拒绝且不修改会话已保存模型。"""
    from copiaclaw.services import agent_request_queue_service
    from copiaclaw.services.input_message_service import build_chat_input_message
    from copiaclaw.storage.postgres.models_business import Conversation

    async def resolve_config(model_spec, *_args):
        """透传模型规格并返回默认审批模式。"""
        return model_spec, "default"

    async def lose_dispatch_race(**_kwargs):
        """模拟派发竞争失败并返回 None。"""
        return None

    monkeypatch.setattr(agent_request_queue_service, "resolve_agent_run_config", resolve_config)
    monkeypatch.setattr(agent_request_queue_service, "_dispatch_ready_head", lose_dispatch_race)
    await _seed_thread(session)
    conversation = await session.get(Conversation, 10)
    conversation.extra_metadata = {"model_spec": "provider:existing-model"}
    await session.commit()

    result = await intake_request(
        db=session,
        request_id="request-reject-race",
        uid="user-1",
        agent_slug="main",
        thread_id="t1",
        queue_policy="reject",
        input_message=build_chat_input_message("reject race"),
        agent_item=MagicMock(),
        agent_backend=MagicMock(),
        model_spec="provider:rejected-model",
    )

    await session.refresh(conversation)
    assert result.status == "rejected"
    assert conversation.extra_metadata["model_spec"] == "provider:existing-model"


@pytest.mark.asyncio
async def test_intake_request_binds_attachments_in_request_transaction(session, monkeypatch: pytest.MonkeyPatch):
    """验证请求事务内将附件绑定到会话元数据并记录 request_id。"""
    from copiaclaw.services import agent_request_queue_service
    from copiaclaw.services.input_message_service import build_chat_input_message
    from copiaclaw.storage.postgres.models_business import Conversation

    async def resolve_config(*_args):
        """返回固定模型与默认审批模式。"""
        return "model", "default"

    monkeypatch.setattr(agent_request_queue_service, "resolve_agent_run_config", resolve_config)
    await _seed_thread(session)
    conversation = await session.get(Conversation, 10)
    conversation.extra_metadata = {"attachments": [{"file_id": "file-1", "file_name": "notes.txt"}]}
    await session.commit()

    result = await intake_request(
        db=session,
        request_id="request-with-attachment",
        uid="user-1",
        agent_slug="main",
        thread_id="t1",
        input_message=build_chat_input_message("read it"),
        agent_item=MagicMock(),
        agent_backend=MagicMock(),
        meta={"attachment_file_ids": ["file-1"]},
    )

    await session.refresh(conversation)
    assert result.status == "dispatched"
    assert conversation.extra_metadata["attachments"][0]["request_id"] == "request-with-attachment"


@pytest.mark.asyncio
async def test_intake_request_rejects_missing_attachment_without_creating_request(
    session,
    monkeypatch: pytest.MonkeyPatch,
):
    """验证引用不存在附件时返回 422 且不创建 AgentRunRequest。"""
    from fastapi import HTTPException
    from copiaclaw.services import agent_request_queue_service
    from copiaclaw.services.input_message_service import build_chat_input_message

    async def resolve_config(*_args):
        """返回固定模型与默认审批模式。"""
        return "model", "default"

    monkeypatch.setattr(agent_request_queue_service, "resolve_agent_run_config", resolve_config)
    await _seed_thread(session)

    with pytest.raises(HTTPException) as exc:
        await intake_request(
            db=session,
            request_id="request-missing-attachment",
            uid="user-1",
            agent_slug="main",
            thread_id="t1",
            input_message=build_chat_input_message("read it"),
            agent_item=MagicMock(),
            agent_backend=MagicMock(),
            meta={"attachment_file_ids": ["missing"]},
        )

    assert exc.value.status_code == 422
    assert (
        await session.scalar(
            select(sa_func.count())
            .select_from(AgentRunRequest)
            .where(AgentRunRequest.request_id == "request-missing-attachment")
        )
        == 0
    )


# ── AgentRunCreate 请求模型 ──


# ── 测试夹具 ──


@pytest_asyncio.fixture()
async def session():
    """创建内存 SQLite 数据库并建表，提供隔离的异步会话夹具。"""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as db:
        yield db
    await engine.dispose()


async def _seed_thread(session, *, uid="user-1", msg_id=100, conv_id=10):
    """创建项目、会话与用户消息种子数据供队列测试使用。"""
    from copiaclaw.storage.postgres.models_business import Conversation, Message, Project

    project_id = f"project-{uid}-t1"
    session.add(
        Project(
            id=project_id,
            uid=uid,
            selection_status="implicit",
            workdir_path=f"projects/workdir-{uid}-t1",
            directory_mode="managed",
        )
    )
    session.add(
        Conversation(
            id=conv_id,
            thread_id="t1",
            project_id=project_id,
            uid=uid,
            agent_id="main",
            status="active",
        )
    )
    session.add(Message(id=msg_id, conversation_id=conv_id, role="user", content="hi"))
    await session.commit()


async def _seed_active_run(session, *, source="chat", status="running", run_type="chat"):
    """在线程内创建可供 Steer 门禁识别的活跃 Run。"""
    from copiaclaw.repositories.agent_run_request_repository import AgentRunRequestRepository
    from copiaclaw.storage.postgres.models_business import AgentRun

    session.add(Message(id=101, conversation_id=10, role="user", content="active"))
    await AgentRunRequestRepository(session).create(
        request_id="active-request",
        uid="user-1",
        agent_slug="main",
        conversation_thread_id="t1",
        source=source,
        input_message_id=101,
        status="dispatched",
    )
    session.add(
        AgentRun(
            id="active-run",
            conversation_thread_id="t1",
            runtime_scope_id="t1",
            agent_slug="main",
            uid="user-1",
            status=status,
            request_id="active-request",
            conversation_id=10,
            run_type=run_type,
            created_by_run_id="interrupted-run" if run_type == "resume" else None,
            input_payload={},
        )
    )
    await session.commit()


async def _create_request(session, *, request_id, uid="user-1", msg_id=100, queue_policy="enqueue"):
    """写入一条指定策略的排队请求并提交，返回请求仓储。"""
    from copiaclaw.repositories.agent_run_request_repository import AgentRunRequestRepository

    repo = AgentRunRequestRepository(session)
    await repo.create(
        request_id=request_id,
        uid=uid,
        agent_slug="main",
        conversation_thread_id="t1",
        input_message_id=msg_id,
        queue_policy=queue_policy,
    )
    await session.commit()
    return repo


# ── steer 复用排队请求模型 ──


@pytest.mark.asyncio
async def test_steer_request_is_prioritized_without_new_status(session):
    """验证 steer 请求在排队列表中优先于普通请求，但状态仍保持 queued。"""
    from copiaclaw.repositories.agent_run_request_repository import AgentRunRequestRepository

    await _seed_thread(session)
    session.add(Message(id=101, conversation_id=10, role="user", content="steer"))
    await session.commit()
    await _create_request(session, request_id="request-enqueue")
    await _create_request(session, request_id="request-steer", msg_id=101, queue_policy="steer")

    repo = AgentRunRequestRepository(session)
    queued = await repo.list_queued(uid="user-1", agent_slug="main", conversation_thread_id="t1")

    assert [request.request_id for request in queued] == ["request-steer", "request-enqueue"]
    assert queued[0].status == "queued"
    assert await repo.get_queue_position("request-steer") == 1
    assert await repo.get_queue_position("request-enqueue") == 2


@pytest.mark.asyncio
async def test_queued_request_can_be_upgraded_to_steer(session):
    """验证已有排队请求在活跃 Run 存在时可升级为 steer 并排到队首。"""
    await _seed_thread(session)
    await _seed_active_run(session)
    await _create_request(session, request_id="request-upgrade")

    result = await steer_queued_request(request_id="request-upgrade", current_uid="user-1", db=session)

    request = await session.scalar(select(AgentRunRequest).where(AgentRunRequest.request_id == "request-upgrade"))
    assert result.status == "queued"
    assert result.queue_policy == "steer"
    assert result.queue_position == 1
    assert request.queue_policy == "steer"


@pytest.mark.asyncio
async def test_queued_request_upgrade_requires_running_main_chat(session):
    """验证无运行中的主聊天 Run 时升级为 steer 返回 run_not_steerable 冲突。"""
    from fastapi import HTTPException

    await _seed_thread(session)
    await _create_request(session, request_id="request-upgrade")

    with pytest.raises(HTTPException) as exc_info:
        await steer_queued_request(request_id="request-upgrade", current_uid="user-1", db=session)

    assert exc_info.value.status_code == 409
    assert exc_info.value.detail["code"] == "run_not_steerable"


@pytest.mark.asyncio
async def test_second_pending_steer_is_rejected(session):
    """验证已有待处理 steer 请求时再次升级返回 steer_already_pending 冲突。"""
    from fastapi import HTTPException

    await _seed_thread(session)
    await _seed_active_run(session)
    session.add(Message(id=102, conversation_id=10, role="user", content="next"))
    await session.commit()
    await _create_request(session, request_id="request-steer", queue_policy="steer")
    await _create_request(session, request_id="request-next", msg_id=102)

    with pytest.raises(HTTPException) as exc_info:
        await steer_queued_request(request_id="request-next", current_uid="user-1", db=session)

    assert exc_info.value.status_code == 409
    assert exc_info.value.detail["code"] == "steer_already_pending"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "status", "run_type"),
    [
        ("agent_call", "running", "chat"),
        ("chat", "running", "resume"),
        ("chat", "cancel_requested", "chat"),
        ("chat", "pending", "chat"),
    ],
)
async def test_steer_rejects_unsupported_active_run_before_persisting(session, source, status, run_type):
    """验证活跃 Run 来源、状态或类型不支持 steer 时在落库前拒绝请求。"""
    from fastapi import HTTPException
    from copiaclaw.services.input_message_service import build_chat_input_message

    await _seed_thread(session)
    await _seed_active_run(session, source=source, status=status, run_type=run_type)

    with pytest.raises(HTTPException) as exc_info:
        await intake_request(
            db=session,
            request_id="request-steer",
            uid="user-1",
            agent_slug="main",
            thread_id="t1",
            queue_policy="steer",
            input_message=build_chat_input_message("steer"),
            agent_item=MagicMock(),
            agent_backend=MagicMock(),
        )

    assert exc_info.value.status_code == 409
    assert exc_info.value.detail["code"] == "run_not_steerable"
    assert (
        await session.scalar(
            select(sa_func.count()).select_from(AgentRunRequest).where(AgentRunRequest.request_id == "request-steer")
        )
        == 0
    )


@pytest.mark.asyncio
async def test_pending_steer_cannot_be_cancelled_until_active_run_finishes(session):
    """验证活跃 Run 未结束时不能取消待处理 steer，结束后才可取消。"""
    from fastapi import HTTPException
    from copiaclaw.storage.postgres.models_business import AgentRun

    await _seed_thread(session)
    await _seed_active_run(session)
    await _create_request(session, request_id="request-steer", queue_policy="steer")

    with pytest.raises(HTTPException) as exc_info:
        await cancel_queued_request(request_id="request-steer", current_uid="user-1", db=session)

    assert exc_info.value.status_code == 409
    assert exc_info.value.detail["code"] == "steer_in_progress"

    active_run = await session.get(AgentRun, "active-run")
    active_run.status = "cancelled"
    active_run.finished_at = utc_now_naive()
    await session.flush()

    assert await cancel_queued_request(request_id="request-steer", current_uid="user-1", db=session) == "cancelled"


# ── cancel_queued_request ──


@pytest.mark.asyncio
async def test_cancel_returns_404_for_missing(session):
    """验证取消不存在的请求返回 404。"""
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc_info:
        await cancel_queued_request(request_id="nope", current_uid="user-1", db=session)
    assert exc_info.value.status_code == 404


@pytest.mark.asyncio
async def test_cancel_returns_404_for_wrong_user(session):
    """验证跨用户取消请求返回 404，不泄露请求存在性。"""
    from fastapi import HTTPException

    await _seed_thread(session)
    await _create_request(session, request_id="req-1")

    with pytest.raises(HTTPException) as exc_info:
        await cancel_queued_request(request_id="req-1", current_uid="user-2", db=session)
    assert exc_info.value.status_code == 404


@pytest.mark.asyncio
@pytest.mark.parametrize("already_cancelled", [False, True])
async def test_cancel_returns_cancelled_status(session, already_cancelled):
    """验证取消排队请求返回 cancelled，重复取消保持幂等。"""
    await _seed_thread(session)
    await _create_request(session, request_id="req-1")
    if already_cancelled:
        from copiaclaw.repositories.agent_run_request_repository import AgentRunRequestRepository

        repo = AgentRunRequestRepository(session)
        request = await repo.lock_by_request_id("req-1")
        request.status = "cancelled"
        request.updated_at = utc_now_naive()
        await session.commit()
    status = await cancel_queued_request(request_id="req-1", current_uid="user-1", db=session)
    assert status == "cancelled"


@pytest.mark.asyncio
async def test_cancel_dispatched_raises_409(session):
    """验证取消已派发请求返回 409 与 request_already_dispatched 错误码。"""
    from fastapi import HTTPException

    await _seed_thread(session)
    repo = await _create_request(session, request_id="req-1")
    await repo.mark_dispatched("req-1", run_id="run-abc")
    await session.commit()

    with pytest.raises(HTTPException) as exc_info:
        await cancel_queued_request(request_id="req-1", current_uid="user-1", db=session)
    assert exc_info.value.status_code == 409
    assert exc_info.value.detail["code"] == "request_already_dispatched"


# ── 幂等性 ──


@pytest.mark.asyncio
async def test_intake_idempotent_returns_existing(session):
    """验证相同 request_id 重复 intake 返回既有请求快照且不重复插入。"""
    from copiaclaw.services.input_message_service import build_chat_input_message

    await _seed_thread(session)
    await _create_request(session, request_id="req-idem")
    binding = WorkdirBinding(
        conversation_id=10,
        thread_id="t1",
        uid="user-1",
        project_id="project-user-1-t1",
        workdir_path="projects/workdir-user-1-t1",
        directory_mode="managed",
    )

    result = await intake_request(
        db=session,
        request_id="req-idem",
        uid="user-1",
        agent_slug="main",
        thread_id="t1",
        input_message=build_chat_input_message("hello"),
        agent_item=MagicMock(),
        agent_backend=MagicMock(),
        workdir_binding=binding,
    )
    assert result.request_id == "req-idem"
    assert result.status == "queued"
    assert result.message_id == 100
    assert result.workdir_binding == binding

    count = await session.scalar(
        select(sa_func.count(AgentRunRequest.id)).where(AgentRunRequest.request_id == "req-idem")
    )
    assert count == 1


@pytest.mark.asyncio
async def test_intake_idempotent_rejects_cross_user(session):
    """验证相同 request_id 被其他用户复用时返回 409。"""
    from fastapi import HTTPException

    from copiaclaw.services.input_message_service import build_chat_input_message

    await _seed_thread(session)
    await _create_request(session, request_id="req-cross")

    with pytest.raises(HTTPException) as exc_info:
        await intake_request(
            db=session,
            request_id="req-cross",
            uid="user-2",
            agent_slug="main",
            thread_id="t1",
            input_message=build_chat_input_message("hello"),
            agent_item=MagicMock(),
            agent_backend=MagicMock(),
        )
    assert exc_info.value.status_code == 409


@pytest.mark.asyncio
async def test_intake_idempotent_rejects_scope_mismatch(session):
    """验证相同 request_id 但 Agent 或线程范围不同时返回 request_id_conflict 冲突。"""
    from fastapi import HTTPException

    from copiaclaw.services.input_message_service import build_chat_input_message
    from copiaclaw.storage.postgres.models_business import Conversation

    await _seed_thread(session)
    session.add(
        Conversation(
            id=11,
            thread_id="t2",
            project_id="project-user-1-t2",
            uid="user-1",
            agent_id="other",
            status="active",
        )
    )
    await _create_request(session, request_id="req-scope")

    with pytest.raises(HTTPException) as exc_info:
        await intake_request(
            db=session,
            request_id="req-scope",
            uid="user-1",
            agent_slug="other",
            thread_id="t2",
            source="chat",
            queue_policy="reject",
            input_message=build_chat_input_message("different request"),
            agent_item=MagicMock(),
            agent_backend=MagicMock(),
        )

    assert exc_info.value.status_code == 409
    assert exc_info.value.detail["code"] == "request_id_conflict"


# ── delivery_status: create_message ──


@pytest.mark.asyncio
async def test_create_message_with_queued_delivery_status(session):
    """验证创建输入消息时持久化 delivery_status=queued。"""
    from copiaclaw.services.agent_run_service import create_agent_run_input_message
    from copiaclaw.services.input_message_service import build_chat_input_message
    from copiaclaw.storage.postgres.models_business import Message

    await _seed_thread(session)
    msg = await create_agent_run_input_message(
        db=session,
        conversation_id=10,
        request_id="req-delivery",
        input_message=build_chat_input_message("hello"),
        delivery_status="queued",
    )
    await session.commit()
    loaded = await session.get(Message, msg.id)
    assert loaded.delivery_status == "queued"


# ── dispatch 设置 delivery_status=dispatched（修复 2） ──


@pytest.mark.asyncio
async def test_dispatch_sets_delivery_status_dispatched(session):
    """验证派发队头请求后输入消息绑定 run_id 并更新为 dispatched。"""
    from copiaclaw.repositories.agent_run_request_repository import AgentRunRequestRepository
    from copiaclaw.services.agent_request_queue_service import _dispatch_ready_head
    from copiaclaw.storage.postgres.models_business import Message

    await _seed_thread(session, msg_id=200)
    repo = AgentRunRequestRepository(session)
    await repo.create(
        request_id="req-dispatch-test",
        uid="user-1",
        agent_slug="main",
        conversation_thread_id="t1",
        input_message_id=200,
    )
    await session.commit()

    dispatched = await _dispatch_ready_head(
        db=session,
        uid="user-1",
        agent_slug="main",
        thread_id="t1",
        conversation_id=10,
        workdir_binding=WorkdirBinding(
            conversation_id=10,
            thread_id="t1",
            uid="user-1",
            project_id="project-user-1-t1",
            workdir_path="projects/workdir-user-1-t1",
            directory_mode="managed",
        ),
    )
    assert dispatched is not None

    msg = await session.get(Message, 200)
    assert msg.run_id == dispatched.run_id
    assert msg.delivery_status == "dispatched"


@pytest.mark.asyncio
async def test_dispatches_multiple_queued_requests_one_at_a_time(session):
    """验证队列请求按 FIFO 逐个派发，前序 Run 完成且清理结束前阻塞后续请求。"""
    from copiaclaw.repositories.agent_run_repository import AgentRunRepository
    from copiaclaw.repositories.agent_run_request_repository import AgentRunRequestRepository
    from copiaclaw.services.agent_request_queue_service import _dispatch_ready_head

    await _seed_thread(session, msg_id=300)
    session.add_all(
        [
            Message(id=301, conversation_id=10, role="user", content="B", delivery_status="queued"),
            Message(id=302, conversation_id=10, role="user", content="C", delivery_status="queued"),
        ]
    )
    request_repo = AgentRunRequestRepository(session)
    for request_id, message_id in (("request-b", 301), ("request-c", 302)):
        await request_repo.create(
            request_id=request_id,
            uid="user-1",
            agent_slug="main",
            conversation_thread_id="t1",
            input_message_id=message_id,
        )
    await session.commit()

    dispatched_b = await _dispatch_ready_head(
        db=session,
        uid="user-1",
        agent_slug="main",
        thread_id="t1",
        conversation_id=10,
        workdir_binding=WorkdirBinding(
            conversation_id=10,
            thread_id="t1",
            uid="user-1",
            project_id="project-user-1-t1",
            workdir_path="projects/workdir-user-1-t1",
            directory_mode="managed",
        ),
    )
    await session.commit()
    assert dispatched_b is not None
    run_b = dispatched_b.run_id
    assert (await request_repo.get_by_request_id("request-b")).dispatched_run_id == run_b
    assert await request_repo.get_queue_position("request-c") == 1

    run_repository = AgentRunRepository(session)
    worker_id = "queue-test-worker"
    _run, acquired = await run_repository.mark_running(
        run_b,
        worker_id=worker_id,
        lease_seconds=60,
    )
    assert acquired is True
    output_message = Message(
        conversation_id=10,
        run_id=run_b,
        request_id="request-b",
        role="assistant",
        content="B complete",
    )
    session.add(output_message)
    await session.flush()
    await run_repository.set_output_message(
        run_b,
        output_message.id,
        worker_id=worker_id,
    )
    _run, completed = await run_repository.set_terminal_status(
        run_b,
        status="completed",
        worker_id=worker_id,
    )
    assert completed is True
    await session.commit()
    blocked_c = await _dispatch_ready_head(
        db=session,
        uid="user-1",
        agent_slug="main",
        thread_id="t1",
        conversation_id=10,
        workdir_binding=WorkdirBinding(
            conversation_id=10,
            thread_id="t1",
            uid="user-1",
            project_id="project-user-1-t1",
            workdir_path="projects/workdir-user-1-t1",
            directory_mode="managed",
        ),
    )
    assert blocked_c is None
    persisted_b = await run_repository.get_run(run_b)
    persisted_b.runtime_cleanup_pending = False
    await session.commit()
    dispatched_c = await _dispatch_ready_head(
        db=session,
        uid="user-1",
        agent_slug="main",
        thread_id="t1",
        conversation_id=10,
        workdir_binding=WorkdirBinding(
            conversation_id=10,
            thread_id="t1",
            uid="user-1",
            project_id="project-user-1-t1",
            workdir_path="projects/workdir-user-1-t1",
            directory_mode="managed",
        ),
    )
    await session.commit()

    assert dispatched_c is not None
    run_c = dispatched_c.run_id
    assert run_c != run_b
    assert (await request_repo.get_by_request_id("request-c")).dispatched_run_id == run_c
    assert await request_repo.get_queue_position("request-c") == 0


# ── reject 持久化 request + message（修复 3） ──


@pytest.mark.asyncio
async def test_reject_with_active_run_persists_request_and_is_idempotent(session):
    """验证活跃 Run 下 reject 请求仍持久化请求与 rejected 消息，重复 intake 幂等返回同一消息。"""
    import uuid as _uuid

    from copiaclaw.services.input_message_service import build_chat_input_message
    from copiaclaw.storage.postgres.models_business import AgentRun, Message

    await _seed_thread(session)
    session.add(
        AgentRun(
            id=str(_uuid.uuid4()),
            conversation_thread_id="t1",
            runtime_scope_id="t1",
            agent_slug="main",
            uid="user-1",
            request_id="existing",
            input_payload={},
            status="running",
            run_type="chat",
        )
    )
    await session.commit()

    first = await intake_request(
        db=session,
        request_id="req-reject",
        uid="user-1",
        agent_slug="main",
        thread_id="t1",
        queue_policy="reject",
        input_message=build_chat_input_message("hello"),
        agent_item=MagicMock(),
        agent_backend=MagicMock(),
    )
    await session.commit()
    assert first.status == "rejected"
    assert first.message_id is not None

    req = await session.scalar(select(AgentRunRequest).where(AgentRunRequest.request_id == "req-reject"))
    assert req is not None
    assert req.status == "rejected"

    msg = await session.get(Message, first.message_id)
    assert msg.delivery_status == "rejected"

    second = await intake_request(
        db=session,
        request_id="req-reject",
        uid="user-1",
        agent_slug="main",
        thread_id="t1",
        queue_policy="reject",
        input_message=build_chat_input_message("hello"),
        agent_item=MagicMock(),
        agent_backend=MagicMock(),
    )
    assert second.status == "rejected"
    assert second.message_id == first.message_id


# ── 队列快照与手动继续 ──


async def _seed_queued_request(session, *, request_id: str, message_id: int, created_at):
    """在会话中写入指定创建时间的 queued 消息与排队请求。"""
    from copiaclaw.repositories.agent_run_request_repository import AgentRunRequestRepository

    session.add(Message(id=message_id, conversation_id=10, role="user", content=request_id, delivery_status="queued"))
    await session.flush()
    request = await AgentRunRequestRepository(session).create(
        request_id=request_id,
        uid="user-1",
        agent_slug="main",
        conversation_thread_id="t1",
        input_message_id=message_id,
    )
    request.created_at = created_at
    request.updated_at = created_at
    await session.flush()
    return request


async def _seed_terminal_run(session, *, run_id: str, status: str, created_at, finished_at):
    """在会话中写入指定时间与终态的 AgentRun。"""
    from copiaclaw.storage.postgres.models_business import AgentRun

    session.add(
        AgentRun(
            id=run_id,
            conversation_thread_id="t1",
            runtime_scope_id="t1",
            agent_slug="main",
            uid="user-1",
            request_id=f"request-{run_id}",
            input_payload={},
            status=status,
            run_type="chat",
            created_at=created_at,
            finished_at=finished_at,
        )
    )
    await session.flush()


@pytest.mark.asyncio
async def test_snapshot_marks_existing_backlog_paused_after_failed_run(session):
    """验证失败 Run 后已有积压请求的快照标记为 paused/failed 且可继续。"""
    from copiaclaw.services.agent_request_queue_service import get_thread_queue_snapshot

    await _seed_thread(session)
    now = utc_now_naive()
    await _seed_queued_request(session, request_id="request-b", message_id=101, created_at=now - timedelta(seconds=2))
    await _seed_terminal_run(
        session,
        run_id="run-a",
        status="failed",
        created_at=now - timedelta(seconds=3),
        finished_at=now,
    )
    await session.commit()

    snapshot = await get_thread_queue_snapshot(db=session, uid="user-1", agent_slug="main", thread_id="t1")

    assert snapshot["queue"] == {
        "status": "paused",
        "paused_reason": "failed",
        "blocking_run_id": "run-a",
        "can_continue": True,
    }


@pytest.mark.asyncio
async def test_snapshot_marks_interrupted_queue_as_non_continuable(session):
    """验证中断 Run 后队列快照为 interrupted 且不可继续。"""
    from copiaclaw.services.agent_request_queue_service import get_thread_queue_snapshot

    await _seed_thread(session)
    now = utc_now_naive()
    await _seed_queued_request(session, request_id="request-b", message_id=101, created_at=now)
    await _seed_terminal_run(
        session,
        run_id="run-a",
        status="interrupted",
        created_at=now - timedelta(seconds=1),
        finished_at=now,
    )
    await session.commit()

    snapshot = await get_thread_queue_snapshot(db=session, uid="user-1", agent_slug="main", thread_id="t1")

    assert snapshot["queue"]["status"] == "interrupted"
    assert snapshot["queue"]["blocking_run_id"] == "run-a"
    assert snapshot["queue"]["can_continue"] is False


@pytest.mark.asyncio
async def test_snapshot_marks_post_failure_request_ready(session):
    """验证失败 Run 之后新入队的请求快照为 ready。"""
    from copiaclaw.services.agent_request_queue_service import get_thread_queue_snapshot

    await _seed_thread(session)
    now = utc_now_naive()
    await _seed_terminal_run(
        session,
        run_id="run-a",
        status="cancelled",
        created_at=now - timedelta(seconds=2),
        finished_at=now - timedelta(seconds=1),
    )
    await _seed_queued_request(session, request_id="request-b", message_id=101, created_at=now)
    await session.commit()

    snapshot = await get_thread_queue_snapshot(db=session, uid="user-1", agent_slug="main", thread_id="t1")

    assert snapshot["queue"]["status"] == "ready"
    assert snapshot["queue"]["can_continue"] is False


@pytest.mark.asyncio
async def test_snapshot_rejects_terminal_run_without_finished_at(session):
    """验证终态 Run 缺少 finished_at 时快照构建显式报错。"""
    from copiaclaw.services.agent_request_queue_service import get_thread_queue_snapshot

    await _seed_thread(session)
    now = utc_now_naive()
    await _seed_terminal_run(
        session,
        run_id="run-a",
        status="failed",
        created_at=now - timedelta(seconds=1),
        finished_at=None,
    )
    await _seed_queued_request(session, request_id="request-b", message_id=101, created_at=now)
    await session.commit()

    with pytest.raises(RuntimeError, match="run-a.*missing finished_at"):
        await get_thread_queue_snapshot(db=session, uid="user-1", agent_slug="main", thread_id="t1")


@pytest.mark.asyncio
async def test_continue_dispatches_only_paused_fifo_head(session):
    """验证手动 continue 只派发暂停队列的 FIFO 队头并生成物化工作目录绑定。"""
    from copiaclaw.repositories.agent_run_request_repository import AgentRunRequestRepository
    from copiaclaw.services.agent_request_queue_service import continue_thread_queue

    await _seed_thread(session)
    now = utc_now_naive()
    await _seed_queued_request(session, request_id="request-b", message_id=101, created_at=now - timedelta(seconds=2))
    await _seed_queued_request(session, request_id="request-c", message_id=102, created_at=now - timedelta(seconds=1))
    await _seed_terminal_run(
        session,
        run_id="run-a",
        status="cancelled",
        created_at=now - timedelta(seconds=3),
        finished_at=now,
    )
    await session.commit()

    dispatched = await continue_thread_queue(
        db=session,
        uid="user-1",
        agent_slug="main",
        thread_id="t1",
    )

    repo = AgentRunRequestRepository(session)
    assert dispatched.request_id == "request-b"
    assert dispatched.workdir_binding.uid == "user-1"
    assert dispatched.workdir_binding.workdir_path == "projects/workdir-user-1-t1"
    assert dispatched.workdir_binding.materialize_managed is True
    assert (await repo.get_by_request_id("request-b")).status == "dispatched"
    assert await repo.get_queue_position("request-c") == 1


@pytest.mark.asyncio
async def test_reject_does_not_resume_paused_queue(session):
    """验证暂停队列期间的 reject 请求只拒绝新请求，不恢复已有排队请求。"""
    from copiaclaw.repositories.agent_run_request_repository import AgentRunRequestRepository
    from copiaclaw.services.input_message_service import build_chat_input_message

    await _seed_thread(session)
    now = utc_now_naive()
    await _seed_queued_request(session, request_id="request-b", message_id=101, created_at=now - timedelta(seconds=2))
    await _seed_terminal_run(
        session,
        run_id="run-a",
        status="failed",
        created_at=now - timedelta(seconds=3),
        finished_at=now,
    )
    await session.commit()

    result = await intake_request(
        db=session,
        request_id="request-c",
        uid="user-1",
        agent_slug="main",
        thread_id="t1",
        queue_policy="reject",
        input_message=build_chat_input_message("C"),
        agent_item=MagicMock(),
        agent_backend=MagicMock(),
    )

    repo = AgentRunRequestRepository(session)
    assert result.status == "rejected"
    assert (await repo.get_by_request_id("request-b")).status == "queued"
    assert (await repo.get_by_request_id("request-c")).status == "rejected"


@pytest.mark.asyncio
async def test_reject_marks_request_rejected_when_immediate_dispatch_loses_race(
    session,
    monkeypatch: pytest.MonkeyPatch,
):
    """验证 reject 请求在立即派发竞争失败时仍将请求与消息标记为 rejected。"""
    from copiaclaw.repositories.agent_run_request_repository import AgentRunRequestRepository
    from copiaclaw.services import agent_request_queue_service
    from copiaclaw.services.input_message_service import build_chat_input_message

    async def resolve_config(*_args):
        """返回固定模型与默认审批模式。"""
        return "model", "default"

    monkeypatch.setattr(agent_request_queue_service, "resolve_agent_run_config", resolve_config)

    async def lose_dispatch_race(**kwargs):
        """模拟派发竞争失败并返回 None。"""
        return None

    monkeypatch.setattr(agent_request_queue_service, "_dispatch_ready_head", lose_dispatch_race)
    await _seed_thread(session)

    result = await intake_request(
        db=session,
        request_id="request-reject",
        uid="user-1",
        agent_slug="main",
        thread_id="t1",
        queue_policy="reject",
        input_message=build_chat_input_message("reject me"),
        agent_item=MagicMock(),
        agent_backend=MagicMock(),
    )

    request = await AgentRunRequestRepository(session).get_by_request_id("request-reject")
    message = await session.get(Message, result.message_id)
    assert result.status == "rejected"
    assert request.status == "rejected"
    assert request.input_payload == {}
    assert message.delivery_status == "rejected"


@pytest.mark.asyncio
@pytest.mark.parametrize("queue_policy", ["enqueue", "reject"])
async def test_intake_rejects_message_while_run_is_interrupted(
    session, monkeypatch: pytest.MonkeyPatch, queue_policy: str
):
    """验证线程存在 interrupted Run 时 enqueue 与 reject 请求均被拒绝且不写入请求或消息。"""
    from fastapi import HTTPException
    from copiaclaw.repositories.agent_run_request_repository import AgentRunRequestRepository
    from copiaclaw.services import agent_request_queue_service
    from copiaclaw.services.input_message_service import build_chat_input_message

    async def resolve_config(*_args):
        """返回固定模型与默认审批模式。"""
        return "model", "default"

    monkeypatch.setattr(agent_request_queue_service, "resolve_agent_run_config", resolve_config)
    await _seed_thread(session)
    now = utc_now_naive()
    await _seed_queued_request(session, request_id="request-b", message_id=101, created_at=now)
    await _seed_terminal_run(
        session,
        run_id="run-a",
        status="interrupted",
        created_at=now - timedelta(seconds=1),
        finished_at=now,
    )
    await session.commit()

    with pytest.raises(HTTPException) as exc_info:
        await intake_request(
            db=session,
            request_id="request-c",
            uid="user-1",
            agent_slug="main",
            thread_id="t1",
            queue_policy=queue_policy,
            input_message=build_chat_input_message("C"),
            agent_item=MagicMock(),
            agent_backend=MagicMock(),
        )

    repo = AgentRunRequestRepository(session)
    assert exc_info.value.status_code == 409
    assert exc_info.value.detail == {
        "code": "run_interrupted",
        "message": "线程正在等待用户回答或审批",
    }
    assert (await repo.get_by_request_id("request-b")).status == "queued"
    assert await repo.get_by_request_id("request-c") is None
    message_count = await session.scalar(select(sa_func.count()).select_from(Message).where(Message.content == "C"))
    assert message_count == 0


@pytest.mark.asyncio
async def test_enqueue_after_empty_failed_queue_dispatches_new_request(session, monkeypatch: pytest.MonkeyPatch):
    """验证空失败队列之后的新请求不被旧失败阻塞，直接派发。"""
    from copiaclaw.services import agent_request_queue_service
    from copiaclaw.services.input_message_service import build_chat_input_message

    async def resolve_config(*_args):
        """返回固定模型与默认审批模式。"""
        return "model", "default"

    monkeypatch.setattr(agent_request_queue_service, "resolve_agent_run_config", resolve_config)
    await _seed_thread(session)
    now = utc_now_naive()
    await _seed_terminal_run(
        session,
        run_id="run-a",
        status="failed",
        created_at=now - timedelta(seconds=2),
        finished_at=now - timedelta(seconds=1),
    )
    await session.commit()

    result = await intake_request(
        db=session,
        request_id="request-b",
        uid="user-1",
        agent_slug="main",
        thread_id="t1",
        input_message=build_chat_input_message("B"),
        agent_item=MagicMock(),
        agent_backend=MagicMock(),
    )

    assert result.status == "dispatched"
    assert result.run_id is not None
