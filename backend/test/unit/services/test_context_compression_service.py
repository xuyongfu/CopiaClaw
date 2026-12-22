"""上下文压缩服务单元测试：覆盖线程锁定与空闲检查、运行时获取释放、checkpoint 压缩写回及忙碌线程拒绝。"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from copiaclaw.services import context_compression_service as service


class _Context:
    """上下文 schema 替身，支持按字典字段更新。"""
    uid = ""
    thread_id = ""

    def update_from_dict(self, values):
        """把字典键值写入上下文实例属性。"""
        for key, value in values.items():
            setattr(self, key, value)


class _Graph:
    """记录 aget_state/aupdate_state 调用的图替身，提供预置状态值。"""
    def __init__(self, values):
        """初始化 checkpointer 占位、预置状态与写回记录。"""
        self.checkpointer = object()
        self.values = values
        self.writes = []

    async def aget_state(self, _config):
        """返回预置的当前状态值。"""
        return SimpleNamespace(values=self.values)

    async def aupdate_state(self, config, values):
        """记录配置与写回值。"""
        self.writes.append((config, values))


@pytest.mark.unit
@pytest.mark.asyncio
async def test_compress_thread_context_uses_locked_idle_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证压缩线程上下文时按锁定会话、空闲检查、获取运行时、压缩、释放运行时、提交的顺序执行，并使用会话模型配置。"""
    events = []
    conversation = SimpleNamespace(
        uid="user-1",
        status="active",
        agent_id="assistant",
        extra_metadata={"model_spec": "provider:model"},
    )
    agent = SimpleNamespace(capabilities=["context_compression"], context_schema=_Context)

    class Db:
        """记录提交事件的数据库会话替身。"""
        async def commit(self):
            """记录一次事务提交事件。"""
            events.append("commit")

    class ConversationRepo:
        """按线程加锁并返回预置会话的仓库替身。"""
        def __init__(self, _db):
            """接收并忽略数据库会话。"""
            pass

        async def lock_conversation_by_thread_id(self, thread_id):
            """记录锁定事件并返回预置会话。"""
            events.append(("lock", thread_id))
            return conversation

    class AgentRepo:
        """按 slug 返回智能体配置的仓库替身。"""
        def __init__(self, _db):
            """接收并忽略数据库会话。"""
            pass

        async def get_visible_by_slug(self, **_kwargs):
            """返回具有 ChatbotAgent 后端与空上下文配置的智能体。"""
            return SimpleNamespace(backend_id="ChatbotAgent", config_json={"context": {}})

    async def idle(**_kwargs):
        """记录线程空闲检查事件。"""
        events.append("idle")

    async def normalize(*_args, **_kwargs):
        """返回规范化后的空上下文配置。"""
        return {}

    async def resolve_model(*_args, **_kwargs):
        """返回预置的模型规格。"""
        return "provider:model"

    async def workdir(**_kwargs):
        """返回预置项目工作目录路径。"""
        return "projects/project-1"

    async def runtime(**_kwargs):
        """记录运行时获取事件。"""
        events.append("runtime")

    async def release(**_kwargs):
        """记录运行时释放事件。"""
        events.append("release")

    async def build_context(agent_config, *, thread_id, uid):
        """合并智能体配置与线程、用户标识构建输入上下文。"""
        return {**agent_config, "thread_id": thread_id, "uid": uid}

    async def compress(**kwargs):
        """记录压缩时使用的模型并返回完成的压缩结果。"""
        events.append(("compress", kwargs["input_context"]["model"]))
        return {"status": "completed", "after_tokens": 300}

    monkeypatch.setattr(service, "ConversationRepository", ConversationRepo)
    monkeypatch.setattr(service, "AgentRepository", AgentRepo)
    monkeypatch.setattr(service, "_ensure_thread_idle", idle)
    monkeypatch.setattr(service, "normalize_agent_context_config", normalize)
    monkeypatch.setattr(service, "resolve_agent_run_model_spec", resolve_model)
    monkeypatch.setattr(service, "ensure_conversation_workdir_available", workdir)
    monkeypatch.setattr(service, "_ensure_runtime_available", runtime)
    monkeypatch.setattr(service, "_release_runtime", release)
    monkeypatch.setattr(service, "build_agent_input_context", build_context)
    monkeypatch.setattr(service, "_compress_agent_checkpoint", compress)
    monkeypatch.setattr(service.agent_manager, "get_agent", lambda _backend_id: agent)

    result = await service.compress_thread_context(
        thread_id="thread-1",
        current_user=SimpleNamespace(uid="user-1", role="user"),
        db=Db(),
    )

    assert result == {"status": "completed", "after_tokens": 300}
    assert events == [
        ("lock", "thread-1"),
        "idle",
        "runtime",
        ("compress", "provider:model"),
        "release",
        "commit",
    ]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_runtime_is_released_when_checkpoint_compression_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证 checkpoint 压缩抛错时仍释放运行时并向上传播原异常。"""
    events = []

    async def runtime(**_kwargs):
        """记录运行时获取事件。"""
        events.append("runtime")

    async def compress(**_kwargs):
        """记录压缩事件后抛出摘要失败异常。"""
        events.append("compress")
        raise RuntimeError("summary failed")

    async def release(**_kwargs):
        """记录运行时释放事件。"""
        events.append("release")

    monkeypatch.setattr(service, "_ensure_runtime_available", runtime)
    monkeypatch.setattr(service, "_compress_agent_checkpoint", compress)
    monkeypatch.setattr(service, "_release_runtime", release)

    with pytest.raises(RuntimeError, match="summary failed"):
        await service._compress_agent_checkpoint_in_runtime(
            agent=object(),
            input_context={},
            thread_id="thread-1",
            uid="user-1",
            workdir_path="projects/project-1",
        )

    assert events == ["runtime", "compress", "release"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_runtime_is_released_when_provisioning_fails_without_masking_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证运行时获取失败时仍尝试释放，且释放中的取消异常不会掩盖原始预置错误。"""
    events = []

    async def runtime(**_kwargs):
        """记录运行时获取事件并抛出预置失败异常。"""
        events.append("runtime")
        raise RuntimeError("provisioning failed")

    async def release(**_kwargs):
        """记录释放事件后抛出取消异常，验证不掩盖原始错误。"""
        events.append("release")
        raise asyncio.CancelledError("release cancelled")

    monkeypatch.setattr(service, "_ensure_runtime_available", runtime)
    monkeypatch.setattr(service, "_release_runtime", release)

    with pytest.raises(RuntimeError, match="provisioning failed"):
        await service._compress_agent_checkpoint_in_runtime(
            agent=object(),
            input_context={},
            thread_id="thread-1",
            uid="user-1",
            workdir_path="projects/project-1",
        )

    assert events == ["runtime", "release"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_compresses_checkpoint_through_canonical_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证通过规范图读取状态、调用摘要中间件并把摘要事件与压缩统计写回 checkpoint。"""
    graph = _Graph(
        {
            "messages": ["old"],
            "token_usage": {
                "system_tokens": 100,
                "tools_tokens": 20,
                "summary_trigger_tokens": 1000,
                "thread": {"total": {"total_tokens": 500}},
            },
        }
    )

    class Agent:
        """返回预置测试图并校验上下文标识的智能体替身。"""
        context_schema = _Context

        async def get_graph(self, *, context):
            """校验上下文 uid/thread_id 后返回测试图。"""
            assert context.uid == "user-1"
            assert context.thread_id == "thread-1"
            return graph

    class Compressor:
        """记录摘要输入并返回摘要事件与统计结果的摘要器替身。"""
        async def aforce_summarize(self, values):
            """校验传入消息并返回固定摘要事件与完成统计。"""
            assert values["messages"] == ["old"]
            return {"_summarization_event": {"cutoff_index": 1}}, {
                "status": "completed",
                "after_tokens": 300,
            }

    monkeypatch.setattr(service, "create_agent_composite_backend", lambda _context: object())
    monkeypatch.setattr(
        service,
        "create_summary_middleware_from_context",
        lambda _context, *, backend: Compressor(),
    )

    result = await service._compress_agent_checkpoint(
        agent=Agent(),
        input_context={"uid": "user-1", "thread_id": "thread-1", "summary_threshold": 2},
    )

    assert result == {"status": "completed", "after_tokens": 300}
    assert graph.writes == [
        (
            {"configurable": {"uid": "user-1", "thread_id": "thread-1"}},
            {
                "_summarization_event": {"cutoff_index": 1},
                "token_usage": {
                    "thread": {"total": {"total_tokens": 500}},
                    "compression": {"status": "completed", "after_tokens": 300},
                    "summary_active": True,
                    "summary_trigger_tokens": 2048,
                },
            },
        )
    ]


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("active_run", "latest_run", "queued_requests"),
    [
        (SimpleNamespace(status="running"), None, []),
        (None, SimpleNamespace(status="interrupted"), []),
        (None, None, [SimpleNamespace(status="queued")]),
    ],
)
async def test_rejects_non_idle_thread(active_run, latest_run, queued_requests, monkeypatch) -> None:
    """验证存在活动 Run、最近中断 Run 或排队请求时线程被判定忙碌并返回 409 thread_busy。"""
    class RunRepo:
        """按其查询类型返回预设活动或最新 Run 的仓库替身。"""
        def __init__(self, _db):
            """接收并忽略数据库会话。"""
            pass

        async def get_active_run_by_thread_for_user(self, **_kwargs):
            """返回预设的活动 Run。"""
            return active_run

        async def get_latest_chat_or_resume_run(self, **_kwargs):
            """返回预设的最新聊天或恢复 Run。"""
            return latest_run

    class RequestRepo:
        """返回预设排队请求列表的仓库替身。"""
        def __init__(self, _db):
            """接收并忽略数据库会话。"""
            pass

        async def list_queued(self, **_kwargs):
            """返回预设的排队请求列表。"""
            return queued_requests

    monkeypatch.setattr(service, "AgentRunRepository", RunRepo)
    monkeypatch.setattr(service, "AgentRunRequestRepository", RequestRepo)

    with pytest.raises(HTTPException) as exc_info:
        await service._ensure_thread_idle(
            db=object(),
            uid="user-1",
            agent_slug="main",
            thread_id="thread-1",
        )

    assert exc_info.value.status_code == 409
    assert exc_info.value.detail["code"] == "thread_busy"
