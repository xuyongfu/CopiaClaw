"""覆盖 Agent Run 创建与恢复、SSE 事件流、结果查询、Langfuse 链接与取消级联等视图契约的单元测试。"""
from __future__ import annotations

import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

import copiaclaw.services.agent_run_service as agent_run_service
from copiaclaw.services.input_message_service import (
    build_chat_input_message,
    build_chat_input_message_from_openai_content,
    restore_chat_input_message,
)


def _chat_input(content: str, image_content: str | None = None):
    """构造测试用聊天输入消息，可选附带图片内容。"""
    return build_chat_input_message(content, image_content)


def _sse_data(chunk: str) -> dict:
    """解析单个 SSE chunk 中的 data 行并返回 JSON 载荷。"""
    for line in chunk.splitlines():
        if line.startswith("data: "):
            return json.loads(line.removeprefix("data: "))
    raise AssertionError(f"SSE chunk has no data line: {chunk}")


def _run_state(status: str = "running", *, cleanup_pending: bool = False):
    """构造带状态、线程、请求与清理标记的最小 Run 状态替身。"""
    return SimpleNamespace(
        status=status,
        conversation_thread_id="thread-1",
        request_id="req-1",
        runtime_cleanup_pending=cleanup_pending,
    )


def _run_stream_event(seq: str, event_type: str, payload: dict) -> dict:
    """构造指定序号与事件类型的 Redis Run 流事件结构。"""
    return {
        "seq": seq,
        "event_type": event_type,
        "payload": {
            "schema_version": 1,
            "run_id": "run-1",
            "thread_id": "thread-1",
            "event": event_type,
            "payload": payload,
            "created_at": "2026-09-04T00:00:00+00:00",
        },
        "ts": int(seq.partition("-")[0]),
    }


def test_run_sse_poll_interval_caps_short_and_long_idle_periods():
    """验证 SSE 空轮询间隔按闲置时长递增，并在短空闲上限 1 秒、长空闲上限 4 秒内收敛。"""
    interval = agent_run_service.RUN_SSE_ACTIVE_POLL_SECONDS
    short_idle_intervals = []
    for _ in range(6):
        interval = agent_run_service._next_run_sse_poll_interval(interval, idle_seconds=30)
        short_idle_intervals.append(interval)

    assert short_idle_intervals == [0.2, 0.4, 0.8, 1.0, 1.0, 1.0]
    assert agent_run_service._next_run_sse_poll_interval(1.0, idle_seconds=120) == 2.0
    assert agent_run_service._next_run_sse_poll_interval(2.0, idle_seconds=120) == 4.0
    assert agent_run_service._next_run_sse_poll_interval(4.0, idle_seconds=120) == 4.0


def test_run_sse_poll_jitter_stays_within_twenty_percent(monkeypatch: pytest.MonkeyPatch):
    """验证 SSE 轮询抖动仅在基础间隔的正负 20 百分比内变化。"""
    multipliers = iter([0.8, 1.2])
    monkeypatch.setattr(agent_run_service, "uniform", lambda _low, _high: next(multipliers))

    assert agent_run_service._jitter_run_sse_poll_interval(1.0) == 0.8
    assert agent_run_service._jitter_run_sse_poll_interval(1.0) == 1.2


def test_openai_content_parts_build_and_restore_multimodal_message():
    """验证 OpenAI content parts 可构建多模态输入消息，并可从保存的 raw_message 还原 LangChain 消息。"""
    input_message = build_chat_input_message_from_openai_content(
        [
            {"type": "text", "text": "看图"},
            {"type": "image_url", "image_url": {"url": "https://example.test/image.png"}},
        ]
    )

    assert input_message.content == "看图"
    assert input_message.message_type == "multimodal_image"
    assert input_message.image_content is None
    raw_message = input_message.raw_message()
    assert raw_message["content"][1]["image_url"]["url"] == "https://example.test/image.png"

    restored = restore_chat_input_message(
        content=input_message.content, image_content=None, metadata={"raw_message": raw_message}
    )
    assert restored.message_type == "multimodal_image"
    assert restored.require_langchain_message().content == raw_message["content"]


def test_prepare_run_input_message_keeps_invocation_meta_namespaced():
    """验证准备 Run 输入消息时仅保留命名空间的调用元数据，丢弃顶层 legacy evaluation 与 custom_variables 字段。"""
    input_message = agent_run_service._prepare_run_input_message(
        run_type="chat",
        input_message=build_chat_input_message("hello"),
        resume=None,
        request_id="req-1",
        meta={
            "source": "agent_call",
            "agent_invocation_meta": {"trace_id": "trace-1"},
            "evaluation": {"dataset_name": "legacy-top-level"},
            "custom_variables": {"system_prompt": "legacy"},
        },
    )

    assert input_message.extra_metadata["source"] == "agent_call"
    assert input_message.extra_metadata["agent_invocation_meta"] == {"trace_id": "trace-1"}
    assert "evaluation" not in input_message.extra_metadata
    assert "custom_variables" not in input_message.extra_metadata


def _progress_event(seq: str, chunks: list[dict]) -> dict:
    """构造进度扫描使用的 messages 流事件。"""
    return {
        "seq": seq,
        "event_type": "messages",
        "payload": {
            "schema_version": 1,
            "run_id": "run-1",
            "thread_id": "thread-1",
            "event": "messages",
            "payload": {"items": chunks},
            "created_at": "2026-06-30T00:00:00+00:00",
        },
        "ts": 1700000000000,
    }


def _progress_chunk(stream_event: dict) -> dict:
    """将 stream_event 包装成带 loading 状态的进度 item。"""
    return {"status": "loading", "stream_event": stream_event}


@pytest.mark.asyncio
async def test_get_agent_run_progress_returns_empty_progress_for_empty_events(monkeypatch: pytest.MonkeyPatch):
    """验证无事件时进度返回默认 last_seq 与空消息列表，并按上限扫描最近事件。"""
    async def fake_list_recent_run_stream_events(run_id: str, *, limit: int):
        """断言进度查询参数并返回空事件列表。"""
        assert run_id == "run-1"
        assert limit == agent_run_service.RUN_PROGRESS_RECENT_EVENT_SCAN_LIMIT
        return []

    monkeypatch.setattr(agent_run_service, "list_recent_run_stream_events", fake_list_recent_run_stream_events)

    assert await agent_run_service.get_agent_run_progress("run-1") == {"last_seq": "0-0", "messages": []}


@pytest.mark.asyncio
async def test_get_agent_run_progress_extracts_recent_message_delta_events(monkeypatch: pytest.MonkeyPatch):
    """验证进度按时间顺序合并 message_delta 增量，保留消息标识并更新 last_seq。"""
    async def fake_list_recent_run_stream_events(run_id: str, *, limit: int):
        """返回乱序的 message_delta 流事件。"""
        del run_id, limit
        return [
            _progress_event(
                "2-0",
                [
                    _progress_chunk({"type": "message_delta", "message_id": "msg-1", "content": " world"}),
                    _progress_chunk({"type": "message_delta", "message_id": "msg-2", "content": "new"}),
                ],
            ),
            _progress_event(
                "1-0",
                [_progress_chunk({"type": "message_delta", "message_id": "msg-1", "content": "hello"})],
            ),
        ]

    monkeypatch.setattr(agent_run_service, "list_recent_run_stream_events", fake_list_recent_run_stream_events)

    progress = await agent_run_service.get_agent_run_progress("run-1")

    assert progress["last_seq"] == "2-0"
    assert progress["messages"] == [
        {
            "seq": "1-0",
            "kind": "assistant_message",
            "message_id": "msg-1",
            "content": "hello",
        },
        {
            "seq": "2-0",
            "kind": "assistant_message",
            "message_id": "msg-1",
            "content": "world",
        },
        {
            "seq": "2-0",
            "kind": "assistant_message",
            "message_id": "msg-2",
            "content": "new",
        },
    ]


@pytest.mark.asyncio
async def test_get_agent_run_progress_keeps_latest_three_readable_items(monkeypatch: pytest.MonkeyPatch):
    """验证进度消息仅保留最新三条可读项，同时 last_seq 仍取最大序号。"""
    events = [
        _progress_event(
            f"{seq}-0",
            [_progress_chunk({"type": "message_delta", "message_id": f"msg-{seq}", "content": f"message-{seq}"})],
        )
        for seq in range(4, 0, -1)
    ]

    async def fake_list_recent_run_stream_events(run_id: str, *, limit: int):
        """返回四条消息进度事件供截断断言。"""
        del run_id, limit
        return events

    monkeypatch.setattr(agent_run_service, "list_recent_run_stream_events", fake_list_recent_run_stream_events)

    progress = await agent_run_service.get_agent_run_progress("run-1")

    assert progress["last_seq"] == "4-0"
    assert [item["message_id"] for item in progress["messages"]] == ["msg-2", "msg-3", "msg-4"]


@pytest.mark.asyncio
async def test_get_agent_run_progress_extracts_tool_call_events(monkeypatch: pytest.MonkeyPatch):
    """验证进度将工具调用及其增量事件转换为可读的工具阶段消息。"""
    async def fake_list_recent_run_stream_events(run_id: str, *, limit: int):
        """返回工具调用与工具调用增量事件。"""
        del run_id, limit
        return [
            _progress_event(
                "3-0",
                [
                    _progress_chunk(
                        {
                            "type": "tool_call",
                            "message_id": "msg-3",
                            "tool_call_id": "call-3",
                            "name": "write_file",
                            "args": {"path": "/home/gem/user-data/outputs/report.md"},
                        }
                    )
                ],
            ),
            _progress_event(
                "2-0",
                [
                    _progress_chunk(
                        {
                            "type": "tool_call_delta",
                            "message_id": "msg-2",
                            "tool_call_id": "call-2",
                            "name": "read_file",
                            "args_delta": '{"path":',
                        }
                    )
                ],
            ),
        ]

    monkeypatch.setattr(agent_run_service, "list_recent_run_stream_events", fake_list_recent_run_stream_events)

    progress = await agent_run_service.get_agent_run_progress("run-1")

    assert progress["messages"][0]["kind"] == "tool_call_delta"
    assert progress["messages"][0]["tool_call_id"] == "call-2"
    assert progress["messages"][0]["content"] == "正在准备工具 read_file"
    assert progress["messages"][1]["kind"] == "tool_call"
    assert progress["messages"][1]["tool_call_id"] == "call-3"
    assert progress["messages"][1]["content"] == "调用工具 write_file"


class _FakeContext:
    """Agent 上下文替身，支持按属性更新模型与工具审批模式。"""
    def __init__(self):
        """初始化默认模型与默认工具审批模式。"""
        self.model = "agent-default-model"
        self.tool_approval_mode = "default"

    def update_from_dict(self, data: dict):
        """仅更新已存在的属性。"""
        for key, value in data.items():
            if hasattr(self, key):
                setattr(self, key, value)


class _FakeBackend:
    """暴露 _FakeContext 的最小后端替身。"""
    context_schema = _FakeContext


class _UserResult:
    """模拟数据库查询结果，返回固定用户身份。"""
    def scalar_one_or_none(self):
        """返回固定 uid 与 role 的用户对象。"""
        return SimpleNamespace(uid="user-1", role="user")


class _CreateRunDb:
    """创建 Run 流程使用的内存数据库替身，记录 flush、commit、delete、enqueue 顺序与查询参数。"""
    def __init__(
        self,
        *,
        message_id: int = 10,
        active_run: SimpleNamespace | None = None,
        active_run_after_rollback: SimpleNamespace | None = None,
        existing_run: SimpleNamespace | None = None,
        existing_run_after_rollback: SimpleNamespace | None = None,
        runs_by_id: dict[str, SimpleNamespace] | None = None,
        latest_run: SimpleNamespace | None = None,
        raise_create_integrity_error: bool = False,
    ):
        """初始化各类查询返回桩和操作顺序记录。"""
        self.added = []
        self.deleted = []
        self.committed = False
        self.created_run = None
        self.created_run_kwargs = None
        self.enqueued: list[tuple[str, str, str]] = []
        self.order: list[str] = []
        self.request_id_lookups: list[str] = []
        self.active_run_lookup = None
        self.active_run = active_run
        self.active_run_after_rollback = active_run_after_rollback
        self.existing_run = existing_run
        self.existing_run_after_rollback = existing_run_after_rollback
        self.runs_by_id = runs_by_id or {}
        self.latest_run = latest_run
        self.raise_create_integrity_error = raise_create_integrity_error
        self._message_id = message_id

    async def execute(self, stmt):
        """返回固定用户查询结果，忽略 SQL 语句。"""
        del stmt
        return _UserResult()

    def add(self, item):
        """记录新增对象以便断言持久化副作用。"""
        self.added.append(item)

    async def flush(self):
        """记录 flush 顺序并为无 ID 的新增对象补消息 ID。"""
        self.order.append("flush")
        for item in self.added:
            if getattr(item, "id", None) is None:
                item.id = self._message_id

    async def commit(self):
        """记录 commit 顺序并标记已提交。"""
        self.order.append("commit")
        self.committed = True

    async def rollback(self):
        """记录回滚事件。"""
        self.order.append("rollback")

    async def delete(self, item):
        """记录删除对象与顺序。"""
        self.deleted.append(item)
        self.order.append("delete")

    def begin_nested(self):
        """创建嵌套事务上下文，按异常类型记录回滚或释放保存点。"""
        db = self

        class NestedTransaction:
            """记录嵌套保存点进入、释放与回滚顺序的最小异步事务。"""
            async def __aenter__(self):
                """记录 begin_nested 并返回事务对象。"""
                db.order.append("begin_nested")
                return self

            async def __aexit__(self, exc_type, exc, tb):
                """遇 IntegrityError 记录 rollback_savepoint，否则记录 release_savepoint，且不吞异常。"""
                if exc_type is agent_run_service.IntegrityError:
                    db.order.append("rollback_savepoint")
                else:
                    db.order.append("release_savepoint")
                return False

        return NestedTransaction()


class _CreateRunRepo:
    """创建 Run 流程使用的仓储替身，按预置状态模拟查询与创建结果。"""
    def __init__(self, db_session):
        """保存数据库替身引用。"""
        self.db = db_session

    async def get_run_by_request_id(self, request_id: str):
        """记录 request_id 查询，并按保存点状态返回对应既有 Run。"""
        self.db.request_id_lookups.append(request_id)
        if "rollback_savepoint" in self.db.order and self.db.existing_run_after_rollback:
            return self.db.existing_run_after_rollback
        return self.db.existing_run

    async def get_active_run_by_thread_for_user(self, *, agent_slug: str, conversation_thread_id: str, uid: str):
        """记录活跃 Run 查询条件，并按保存点状态返回对应活跃 Run。"""
        self.db.active_run_lookup = {
            "agent_slug": agent_slug,
            "conversation_thread_id": conversation_thread_id,
            "uid": uid,
        }
        if "rollback_savepoint" in self.db.order and self.db.active_run_after_rollback:
            return self.db.active_run_after_rollback
        return self.db.active_run

    async def get_run_for_user(self, run_id: str, uid: str):
        """断言用户并按键返回预置 Run。"""
        assert uid == "user-1"
        return self.db.runs_by_id.get(run_id)

    async def get_latest_chat_or_resume_run(self, *, uid: str, agent_slug: str, conversation_thread_id: str):
        """断言查询范围并返回最新 Run 或父 Run。"""
        assert uid == "user-1"
        assert agent_slug == "default"
        assert conversation_thread_id == "thread-1"
        return self.db.latest_run or self.db.runs_by_id.get("parent-run")

    async def create_run(self, **kwargs):
        """记录创建参数，可按配置抛出 IntegrityError，否则返回新建 Run 替身。"""
        self.db.created_run_kwargs = kwargs
        if self.db.raise_create_integrity_error:
            raise agent_run_service.IntegrityError("insert agent_run", kwargs, Exception("duplicate request_id"))
        self.db.created_run = SimpleNamespace(
            id=kwargs["run_id"],
            conversation_thread_id=kwargs["conversation_thread_id"],
            agent_slug=kwargs["agent_slug"],
            status="pending",
            request_id=kwargs["request_id"],
            uid=kwargs["uid"],
            run_type=kwargs["run_type"],
            created_by_run_id=kwargs.get("created_by_run_id"),
            subagent_thread_relation_id=kwargs.get("subagent_thread_relation_id"),
        )
        return self.db.created_run


@pytest.mark.asyncio
async def test_stream_agent_run_events_emits_error_on_db_error(monkeypatch: pytest.MonkeyPatch):
    """验证数据库读取 Run 失败时 SSE 流输出结构化 db_error 事件后终止。"""
    @asynccontextmanager
    async def fake_session_ctx():
        """提供可进入的伪造数据库会话上下文。"""
        yield object()

    class BrokenRepo:
        """读取用户 Run 时抛出异常的仓储替身。"""
        def __init__(self, db):
            """保存数据库参数。"""
            self.db = db

        async def get_run_for_user(self, run_id: str, uid: str):
            """抛出 RuntimeError 模拟数据库不可用。"""
            del run_id, uid
            raise RuntimeError("db down")

    monkeypatch.setattr(agent_run_service.pg_manager, "get_async_session_context", fake_session_ctx)
    monkeypatch.setattr(agent_run_service, "AgentRunRepository", BrokenRepo)

    chunks = []
    async for chunk in agent_run_service.stream_agent_run_events(
        run_id="run-1",
        after_seq="0",
        current_uid="user-1",
    ):
        chunks.append(chunk)

    assert len(chunks) == 1
    assert chunks[0].startswith("event: error")
    assert '"reason": "db_error"' in chunks[0]


@pytest.mark.asyncio
async def test_stream_agent_run_events_authorizes_before_reading_redis(monkeypatch: pytest.MonkeyPatch):
    """验证未授权用户查询 Run 时返回不存在错误且不会读取 Redis 事件。"""
    async def fake_load_run(run_id: str, uid: str):
        """返回 None 模拟目标 Run 对当前用户不可见。"""
        del run_id, uid
        return None

    async def unexpected_list_events(*_args, **_kwargs):
        """未授权路径若读取 Redis 则让测试立即失败。"""
        pytest.fail("未授权连接不得读取 Redis Run 事件")

    monkeypatch.setattr(agent_run_service, "_load_stream_run_for_user", fake_load_run)
    monkeypatch.setattr(agent_run_service, "list_run_stream_events", unexpected_list_events)

    chunks = [
        chunk
        async for chunk in agent_run_service.stream_agent_run_events(
            run_id="run-1",
            after_seq="0",
            current_uid="other-user",
        )
    ]

    assert len(chunks) == 1
    assert chunks[0].startswith("event: error")
    assert "运行任务不存在" in chunks[0]


@pytest.mark.asyncio
async def test_stream_agent_run_events_emits_error_when_status_refresh_fails(monkeypatch: pytest.MonkeyPatch):
    """验证状态刷新失败时 SSE 流输出 db_error 事件后结束。"""
    async def fake_load_run(run_id: str, uid: str):
        """返回最小可见 Run 状态。"""
        del run_id, uid
        return _run_state()

    async def broken_refresh(run_id: str):
        """抛出 RuntimeError 模拟状态刷新失败。"""
        del run_id
        raise RuntimeError("db down")

    async def fake_list_events(*_args, **_kwargs):
        """返回空 Redis 事件列表。"""
        return []

    monkeypatch.setattr(agent_run_service, "_load_stream_run_for_user", fake_load_run)
    monkeypatch.setattr(agent_run_service, "_load_stream_run", broken_refresh)
    monkeypatch.setattr(agent_run_service, "list_run_stream_events", fake_list_events)
    monkeypatch.setattr(agent_run_service, "RUN_SSE_STATUS_POLL_SECONDS", 0.0)

    chunks = [
        chunk
        async for chunk in agent_run_service.stream_agent_run_events(
            run_id="run-1",
            after_seq="0",
            current_uid="user-1",
        )
    ]

    assert len(chunks) == 1
    assert chunks[0].startswith("event: error")
    assert '"reason": "db_error"' in chunks[0]


@pytest.mark.asyncio
async def test_stream_agent_run_events_reads_redis_and_ends_on_end_event(monkeypatch: pytest.MonkeyPatch):
    """验证 SSE 从 Redis 读取事件并转发 seq 与 id，在收到 end 事件后结束流。"""
    @asynccontextmanager
    async def fake_session_ctx():
        """提供伪造数据库会话上下文。"""
        yield object()

    class Repo:
        """返回已完成 Run 的仓储替身。"""
        def __init__(self, db):
            """保存数据库参数。"""
            self.db = db

        async def get_run_for_user(self, run_id: str, uid: str):
            """返回已完成状态的 Run 摘要。"""
            del run_id, uid
            return SimpleNamespace(status="completed", conversation_thread_id="thread-1")

    calls = {"count": 0}

    async def fake_list_events(run_id: str, *, after_seq: str, limit: int):
        """首次返回 messages 与 end 事件，后续返回空列表。"""
        del run_id, after_seq, limit
        calls["count"] += 1
        if calls["count"] == 1:
            return [
                {
                    "seq": "1700000000000-0",
                    "event_type": "messages",
                    "payload": {
                        "schema_version": 1,
                        "run_id": "run-1",
                        "thread_id": "thread-1",
                        "event": "messages",
                        "payload": {"items": [{"status": "loading", "response": "你"}]},
                        "created_at": "2026-05-27T00:00:00+00:00",
                    },
                    "ts": 1700000000000,
                },
                {
                    "seq": "1700000000001-0",
                    "event_type": "end",
                    "payload": {
                        "schema_version": 1,
                        "run_id": "run-1",
                        "thread_id": "thread-1",
                        "event": "end",
                        "payload": {"status": "completed"},
                        "created_at": "2026-05-27T00:00:01+00:00",
                    },
                    "ts": 1700000000001,
                },
            ]
        return []

    monkeypatch.setattr(agent_run_service.pg_manager, "get_async_session_context", fake_session_ctx)
    monkeypatch.setattr(agent_run_service, "AgentRunRepository", Repo)
    monkeypatch.setattr(agent_run_service, "list_run_stream_events", fake_list_events)

    chunks = []
    async for chunk in agent_run_service.stream_agent_run_events(
        run_id="run-1",
        after_seq="0",
        current_uid="user-1",
    ):
        chunks.append(chunk)

    assert chunks[0].startswith("event: messages")
    assert "id: 1700000000000-0" in chunks[0]
    assert chunks[-1].startswith("event: end")
    assert "id: 1700000000001-0" in chunks[-1]


@pytest.mark.asyncio
async def test_stream_agent_run_events_decouples_pg_checks_from_redis_polling(
    monkeypatch: pytest.MonkeyPatch,
):
    """高频 Redis 空轮询不得同步放大 PostgreSQL 可见性查询。"""
    pg_reads = 0

    async def fake_load_run(run_id: str, uid: str):
        """返回可见 Run 状态并统计 PG 可见性读取次数。"""
        nonlocal pg_reads
        del run_id, uid
        pg_reads += 1
        return _run_state()

    async def fake_refresh_run(run_id: str):
        """返回 Run 状态并统计 PG 状态刷新次数。"""
        nonlocal pg_reads
        del run_id
        pg_reads += 1
        return _run_state()

    redis_reads = 0

    async def fake_list_events(run_id: str, *, after_seq: str, limit: int):
        """统计 Redis 读取次数，第四次返回 end 事件。"""
        nonlocal redis_reads
        del run_id, after_seq, limit
        redis_reads += 1
        if redis_reads < 4:
            return []
        return [_run_stream_event("1700000000004-0", "end", {"status": "completed"})]

    sleep_intervals = []

    async def fake_sleep(seconds: float):
        """记录异步 sleep 间隔。"""
        sleep_intervals.append(seconds)

    monkeypatch.setattr(agent_run_service, "_load_stream_run_for_user", fake_load_run)
    monkeypatch.setattr(agent_run_service, "_load_stream_run", fake_refresh_run)
    monkeypatch.setattr(agent_run_service, "list_run_stream_events", fake_list_events)
    monkeypatch.setattr(agent_run_service.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(agent_run_service, "monotonic", lambda: 0.0)
    monkeypatch.setattr(agent_run_service, "uniform", lambda _low, _high: 1.0)

    chunks = []
    async for chunk in agent_run_service.stream_agent_run_events(
        run_id="run-1",
        after_seq="0",
        current_uid="user-1",
    ):
        chunks.append(chunk)

    assert pg_reads == 1
    assert redis_reads == 4
    assert sleep_intervals == [0.1, 0.2, 0.4]
    assert chunks[-1].startswith("event: end")


@pytest.mark.asyncio
async def test_stream_agent_run_events_resets_adaptive_poll_after_event(
    monkeypatch: pytest.MonkeyPatch,
):
    """任一 Run 事件都必须把退避后的轮询恢复到低延迟档。"""

    async def fake_load_run(run_id: str, uid: str):
        """返回可见 Run 状态供轮询恢复测试使用。"""
        del run_id, uid
        return _run_state()

    async def fake_refresh_run(run_id: str):
        """返回 Run 状态供轮询恢复测试使用。"""
        del run_id
        return _run_state()

    redis_results = iter(
        [
            [],
            [],
            [_run_stream_event("1700000000001-0", "messages", {"items": []})],
            [],
            [_run_stream_event("1700000000002-0", "end", {"status": "completed"})],
        ]
    )

    async def fake_list_events(run_id: str, *, after_seq: str, limit: int):
        """每次返回下一次预置 Redis 事件列表。"""
        del run_id, after_seq, limit
        return next(redis_results)

    sleep_intervals = []

    async def fake_sleep(seconds: float):
        """记录异步 sleep 间隔。"""
        sleep_intervals.append(seconds)

    monkeypatch.setattr(agent_run_service, "_load_stream_run_for_user", fake_load_run)
    monkeypatch.setattr(agent_run_service, "_load_stream_run", fake_refresh_run)
    monkeypatch.setattr(agent_run_service, "list_run_stream_events", fake_list_events)
    monkeypatch.setattr(agent_run_service.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(agent_run_service, "monotonic", lambda: 0.0)
    monkeypatch.setattr(agent_run_service, "uniform", lambda _low, _high: 1.0)

    chunks = []
    async for chunk in agent_run_service.stream_agent_run_events(
        run_id="run-1",
        after_seq="0",
        current_uid="user-1",
    ):
        chunks.append(chunk)

    assert sleep_intervals == [0.1, 0.2, 0.1, 0.1]
    assert [chunk.splitlines()[0] for chunk in chunks] == ["event: messages", "event: end"]


@pytest.mark.asyncio
async def test_stream_agent_run_events_refreshes_pg_before_cleanup_fallback(
    monkeypatch: pytest.MonkeyPatch,
):
    """Redis 缺少 end 时，低频 PG 探测仍须等待 cleanup fence 后补发终态。"""
    visibility_reads = 0
    status_reads = 0

    async def fake_load_run(run_id: str, uid: str):
        """返回带 cleanup_pending 的可见 Run 状态并统计读取次数。"""
        nonlocal visibility_reads
        del run_id, uid
        visibility_reads += 1
        return _run_state("completed", cleanup_pending=True)

    async def fake_refresh_run(run_id: str):
        """返回清理完成后的 Run 状态并统计刷新次数。"""
        nonlocal status_reads
        del run_id
        status_reads += 1
        return _run_state("completed")

    async def fake_list_events(run_id: str, *, after_seq: str, limit: int):
        """始终返回空 Redis 事件。"""
        del run_id, after_seq, limit
        return []

    async def fake_last_stream_seq(run_id: str):
        """返回固定最后流序号。"""
        del run_id
        return "0-0"

    clock = 0.0
    sleep_intervals = []

    async def fake_sleep(seconds: float):
        """记录并推进伪造时间以驱动清理等待逻辑。"""
        nonlocal clock
        sleep_intervals.append(seconds)
        clock += seconds

    monkeypatch.setattr(agent_run_service, "_load_stream_run_for_user", fake_load_run)
    monkeypatch.setattr(agent_run_service, "_load_stream_run", fake_refresh_run)
    monkeypatch.setattr(agent_run_service, "list_run_stream_events", fake_list_events)
    monkeypatch.setattr(agent_run_service, "get_last_run_stream_seq", fake_last_stream_seq)
    monkeypatch.setattr(agent_run_service.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(agent_run_service, "monotonic", lambda: clock)
    monkeypatch.setattr(agent_run_service, "uniform", lambda _low, _high: 1.2)
    monkeypatch.setattr(agent_run_service, "RUN_SSE_LONG_IDLE_AFTER_SECONDS", 0.0)

    chunks = []
    async for chunk in agent_run_service.stream_agent_run_events(
        run_id="run-1",
        after_seq="0",
        current_uid="user-1",
        verbose=False,
    ):
        chunks.append(chunk)

    assert visibility_reads == 1
    assert status_reads == 1
    assert clock == agent_run_service.RUN_SSE_STATUS_POLL_SECONDS
    assert sleep_intervals[-1] < 3.2 * 1.2
    assert len(chunks) == 1
    assert chunks[0].startswith("event: end")
    assert _sse_data(chunks[0])["payload"] == {"status": "completed"}


@pytest.mark.asyncio
async def test_stream_agent_run_events_compacts_verbose_false(monkeypatch: pytest.MonkeyPatch):
    """验证 verbose=False 时压缩 SSE 事件，去除冗余请求上下文与敏感消息字段并保留核心事件载荷。"""
    @asynccontextmanager
    async def fake_session_ctx():
        """提供伪造数据库会话上下文。"""
        yield object()

    class Repo:
        """返回已完成 Run 的仓储替身。"""
        def __init__(self, db):
            """保存数据库参数。"""
            self.db = db

        async def get_run_for_user(self, run_id: str, uid: str):
            """返回已完成状态与线程标识。"""
            del run_id, uid
            return SimpleNamespace(status="completed", conversation_thread_id="thread-1")

    async def fake_list_events(run_id: str, *, after_seq: str, limit: int):
        """返回 metadata、init、agent_state、messages 与 end 预置事件。"""
        del run_id, after_seq, limit
        return [
            {
                "seq": "1700000000000-0",
                "event_type": "metadata",
                "payload": {
                    "schema_version": 1,
                    "run_id": "run-1",
                    "thread_id": "thread-1",
                    "event": "metadata",
                    "payload": {
                        "request_id": "req-1",
                        "agent_slug": "deep-research",
                        "backend_id": "ChatbotAgent",
                        "uid": "user-1",
                        "run_type": "chat",
                        "source": "chat",
                    },
                    "created_at": "2026-05-27T00:00:00+00:00",
                },
                "ts": 1700000000000,
            },
            {
                "seq": "1700000000001-0",
                "event_type": "custom",
                "payload": {
                    "schema_version": 1,
                    "run_id": "run-1",
                    "thread_id": "thread-1",
                    "event": "custom",
                    "payload": {
                        "name": "copiaclaw.init",
                        "chunk": {
                            "request_id": "req-1",
                            "response": None,
                            "thread_id": "thread-1",
                            "status": "init",
                            "meta": {"query": "写一个冒泡排序", "uid": "user-1"},
                            "msg": {
                                "role": "user",
                                "content": "写一个冒泡排序",
                                "type": "human",
                                "image_content": "base64-image-data",
                                "extra_metadata": {
                                    "request_id": "req-1",
                                    "attachments": [],
                                    "debug": "drop-me",
                                },
                            },
                        },
                    },
                    "created_at": "2026-05-27T00:00:00+00:00",
                },
                "ts": 1700000000001,
            },
            {
                "seq": "1700000000002-0",
                "event_type": "custom",
                "payload": {
                    "schema_version": 1,
                    "run_id": "run-1",
                    "thread_id": "thread-1",
                    "event": "custom",
                    "payload": {
                        "name": "copiaclaw.agent_state",
                        "chunk": {
                            "request_id": "req-1",
                            "response": None,
                            "thread_id": "thread-1",
                            "status": "agent_state",
                            "agent_state": {
                                "todos": [],
                                "files": {},
                                "artifacts": [],
                                "subagent_runs": [],
                            },
                            "meta": {"uid": "user-1"},
                        },
                        "agent_state": {
                            "todos": [],
                            "files": {},
                            "artifacts": [],
                            "subagent_runs": [],
                        },
                    },
                    "created_at": "2026-05-27T00:00:00+00:00",
                },
                "ts": 1700000000002,
            },
            {
                "seq": "1700000000003-0",
                "event_type": "messages",
                "payload": {
                    "schema_version": 1,
                    "run_id": "run-1",
                    "thread_id": "thread-1",
                    "event": "messages",
                    "payload": {
                        "items": [
                            {
                                "request_id": "req-1",
                                "response": "你",
                                "thread_id": "thread-1",
                                "status": "loading",
                                "stream_event": {
                                    "type": "tool_call",
                                    "message_id": "msg-1",
                                    "tool_call_id": "call-1",
                                    "name": "ls",
                                    "args": {"path": "/home/gem/user-data/outputs"},
                                    "thread_id": "thread-1",
                                    "namespace": [],
                                },
                                "metadata": {
                                    "langfuse_user_id": "user-1",
                                    "langgraph_checkpoint_ns": "model:checkpoint",
                                },
                            }
                        ]
                    },
                    "created_at": "2026-05-27T00:00:01+00:00",
                },
                "ts": 1700000000003,
            },
            {
                "seq": "1700000000004-0",
                "event_type": "end",
                "payload": {
                    "schema_version": 1,
                    "run_id": "run-1",
                    "thread_id": "thread-1",
                    "event": "end",
                    "payload": {
                        "status": "completed",
                        "chunk": {"status": "finished", "request_id": "req-1", "meta": {"uid": "user-1"}},
                    },
                    "created_at": "2026-05-27T00:00:02+00:00",
                },
                "ts": 1700000000004,
            },
        ]

    monkeypatch.setattr(agent_run_service.pg_manager, "get_async_session_context", fake_session_ctx)
    monkeypatch.setattr(agent_run_service, "AgentRunRepository", Repo)
    monkeypatch.setattr(agent_run_service, "list_run_stream_events", fake_list_events)

    chunks = []
    async for chunk in agent_run_service.stream_agent_run_events(
        run_id="run-1",
        after_seq="0",
        current_uid="user-1",
        verbose=False,
    ):
        chunks.append(chunk)

    assert len(chunks) == 4

    metadata_data = _sse_data(chunks[0])
    assert metadata_data["payload"] == {"run_type": "chat", "source": "chat"}

    init_data = _sse_data(chunks[1])
    init_chunk = init_data["payload"]["chunk"]
    assert init_data["request_id"] == "req-1"
    assert init_data["payload"]["name"] == "copiaclaw.init"
    assert "meta" not in init_chunk
    assert "request_id" not in init_chunk
    assert "response" not in init_chunk
    assert "thread_id" not in init_chunk
    assert "image_content" not in init_chunk["msg"]
    assert "extra_metadata" not in init_chunk["msg"]

    message_data = _sse_data(chunks[2])
    message_chunk = message_data["payload"]["items"][0]
    assert message_data["request_id"] == "req-1"
    assert "request_id" not in message_chunk
    assert "metadata" not in message_chunk
    assert "response" not in message_chunk
    assert "thread_id" not in message_chunk
    assert message_chunk["stream_event"]["tool_call_id"] == "call-1"
    assert "thread_id" not in message_chunk["stream_event"]
    assert "namespace" not in message_chunk["stream_event"]

    end_data = _sse_data(chunks[3])
    assert end_data["request_id"] == "req-1"
    assert end_data["payload"]["status"] == "completed"
    assert "request_id" not in end_data["payload"]["chunk"]
    assert "meta" not in end_data["payload"]["chunk"]


@pytest.mark.asyncio
async def test_stream_agent_run_events_compact_fallback_end_keeps_request_id(monkeypatch: pytest.MonkeyPatch):
    """验证 Redis 无 end 事件时压缩合成 end 保留 request_id 并使用最后流序号。"""
    @asynccontextmanager
    async def fake_session_ctx():
        """提供伪造数据库会话上下文。"""
        yield object()

    class Repo:
        """返回已完成且清理结束的 Run 状态。"""
        def __init__(self, db):
            """保存数据库参数。"""
            self.db = db

        async def get_run_for_user(self, run_id: str, uid: str):
            """返回带 request_id 与清理状态的已完成 Run。"""
            del run_id, uid
            return SimpleNamespace(
                status="completed",
                conversation_thread_id="thread-1",
                request_id="req-1",
                runtime_cleanup_pending=False,
            )

    async def fake_list_events(run_id: str, *, after_seq: str, limit: int):
        """始终返回空 Redis 事件。"""
        del run_id, after_seq, limit
        return []

    async def fake_get_last_run_stream_seq(run_id: str):
        """返回固定最后流序号。"""
        del run_id
        return "1700000000004-0"

    monkeypatch.setattr(agent_run_service.pg_manager, "get_async_session_context", fake_session_ctx)
    monkeypatch.setattr(agent_run_service, "AgentRunRepository", Repo)
    monkeypatch.setattr(agent_run_service, "list_run_stream_events", fake_list_events)
    monkeypatch.setattr(agent_run_service, "get_last_run_stream_seq", fake_get_last_run_stream_seq)

    chunks = []
    async for chunk in agent_run_service.stream_agent_run_events(
        run_id="run-1",
        after_seq="0",
        current_uid="user-1",
        verbose=False,
    ):
        chunks.append(chunk)

    assert len(chunks) == 1
    assert chunks[0].startswith("event: end")
    assert "id: 1700000000004-0" in chunks[0]
    data = _sse_data(chunks[0])
    assert data["request_id"] == "req-1"
    assert data["payload"] == {"status": "completed"}


@pytest.mark.asyncio
async def test_stream_agent_run_events_does_not_fallback_end_before_runtime_cleanup(
    monkeypatch: pytest.MonkeyPatch,
):
    """PostgreSQL 已终态但 cleanup fence 未清除时，SSE 不能越过 worker 提前合成 end。"""

    @asynccontextmanager
    async def fake_session_ctx():
        """提供伪造数据库会话上下文。"""
        yield object()

    class Repo:
        """返回终态但仍待清理的 Run 状态。"""
        def __init__(self, db):
            """保存数据库参数。"""
            self.db = db

        async def get_run_for_user(self, run_id: str, uid: str):
            """返回 runtime_cleanup_pending=True 的已完成 Run。"""
            del run_id, uid
            return SimpleNamespace(
                status="completed",
                conversation_thread_id="thread-1",
                request_id="req-1",
                runtime_cleanup_pending=True,
            )

    async def fake_list_events(run_id: str, *, after_seq: str, limit: int):
        """始终返回空 Redis 事件。"""
        del run_id, after_seq, limit
        return []

    sleep_calls = 0

    async def stop_after_one_poll(_seconds: float):
        """首次 sleep 时抛出 CancelledError 以终止流循环并计数。"""
        nonlocal sleep_calls
        sleep_calls += 1
        raise agent_run_service.asyncio.CancelledError

    monkeypatch.setattr(agent_run_service.pg_manager, "get_async_session_context", fake_session_ctx)
    monkeypatch.setattr(agent_run_service, "AgentRunRepository", Repo)
    monkeypatch.setattr(agent_run_service, "list_run_stream_events", fake_list_events)
    monkeypatch.setattr(agent_run_service.asyncio, "sleep", stop_after_one_poll)

    chunks = []
    async for chunk in agent_run_service.stream_agent_run_events(
        run_id="run-1",
        after_seq="0",
        current_uid="user-1",
        verbose=False,
    ):
        chunks.append(chunk)

    assert sleep_calls == 1
    assert not any(chunk.startswith("event: end") for chunk in chunks)


@pytest.mark.asyncio
async def test_create_agent_run_persists_input_before_enqueue(monkeypatch: pytest.MonkeyPatch):
    """验证创建 Run 时先持久化输入消息和 Run、提交后再入队，且模型快照写入 payload 而非消息元数据。"""
    db = _patch_agent_run_creation(monkeypatch)

    result = await agent_run_service.create_agent_run_view(
        input_message=_chat_input("hello"),
        agent_slug="default",
        thread_id="thread-1",
        meta={"request_id": "req-1"},
        current_uid="user-1",
        db=db,
    )

    assert db.order[-2:] == ["commit", "enqueue"]
    assert result["run_id"] == db.created_run.id
    assert result["request_id"] == "req-1"
    assert db.request_id_lookups == ["req-1"]
    assert db.created_run_kwargs["request_id"] == "req-1"
    assert db.created_run_kwargs["conversation_id"] == 1
    assert db.created_run_kwargs["input_message_id"] == 10
    assert db.added[0].run_id == db.created_run.id
    assert db.added[0].request_id == "req-1"
    assert db.enqueued == [("process_agent_run", db.created_run.id, f"run:{db.created_run.id}")]
    assert db.created_run_kwargs["input_payload"] == {
        "model_spec": "agent-default-model",
        "tool_approval_mode": "default",
    }
    assert "model_spec" not in db.added[0].extra_metadata
    assert db.added[0].extra_metadata["raw_message"]["type"] == "human"
    assert db.added[0].extra_metadata["raw_message"]["content"] == "hello"
    assert "run_id" not in db.added[0].extra_metadata
    assert "run_type" not in db.added[0].extra_metadata


@pytest.mark.asyncio
async def test_create_agent_run_reuses_existing_only_with_same_request_scope(monkeypatch: pytest.MonkeyPatch):
    """验证相同 request_id 且作用域一致的既有 Run 会被幂等复用，不再创建或入队。"""
    existing_run = SimpleNamespace(
        id="existing-run",
        conversation_thread_id="thread-1",
        agent_slug="default",
        status="pending",
        request_id="req-1",
        uid="user-1",
        run_type="chat",
        created_by_run_id=None,
        subagent_thread_relation_id=None,
    )
    db = _patch_agent_run_creation(monkeypatch, existing_run=existing_run)

    result = await agent_run_service.create_agent_run_view(
        input_message=_chat_input("hello"),
        agent_slug="default",
        thread_id="thread-1",
        meta={"request_id": "req-1"},
        current_uid="user-1",
        db=db,
    )

    assert result["run_id"] == "existing-run"
    assert db.active_run_lookup is None
    assert db.created_run_kwargs is None


@pytest.mark.asyncio
async def test_create_agent_run_rejects_request_id_scope_mismatch(monkeypatch: pytest.MonkeyPatch):
    """验证相同 request_id 但线程作用域不同的既有 Run 返回 409 冲突。"""
    existing_run = SimpleNamespace(
        id="existing-run",
        conversation_thread_id="other-thread",
        agent_slug="default",
        status="pending",
        request_id="req-1",
        uid="user-1",
        run_type="chat",
        created_by_run_id=None,
        subagent_thread_relation_id=None,
    )
    db = _patch_agent_run_creation(monkeypatch, existing_run=existing_run)

    with pytest.raises(agent_run_service.HTTPException) as exc:
        await agent_run_service.create_agent_run_view(
            input_message=_chat_input("hello"),
            agent_slug="default",
            thread_id="thread-1",
            meta={"request_id": "req-1"},
            current_uid="user-1",
            db=db,
        )

    assert exc.value.status_code == 409
    assert exc.value.detail == "request_id 冲突"
    assert db.created_run_kwargs is None


@pytest.mark.asyncio
async def test_create_agent_run_integrity_error_reuses_same_request_scope(monkeypatch: pytest.MonkeyPatch):
    """验证插入竞争触发 IntegrityError 时回滚保存点、撤销消息并复用同作用域既有 Run。"""
    existing_run = SimpleNamespace(
        id="existing-run",
        conversation_thread_id="thread-1",
        agent_slug="default",
        status="pending",
        request_id="req-1",
        uid="user-1",
        run_type="chat",
        created_by_run_id=None,
        subagent_thread_relation_id=None,
    )
    db = _patch_agent_run_creation(
        monkeypatch,
        existing_run_after_rollback=existing_run,
        raise_create_integrity_error=True,
    )

    result = await agent_run_service.create_agent_run_view(
        input_message=_chat_input("hello"),
        agent_slug="default",
        thread_id="thread-1",
        meta={"request_id": "req-1"},
        current_uid="user-1",
        db=db,
    )

    assert result["run_id"] == "existing-run"
    assert "rollback_savepoint" in db.order
    assert "rollback" not in db.order
    assert db.deleted == [db.added[0]]
    assert "commit" not in db.order
    assert "enqueue" not in db.order


@pytest.mark.asyncio
async def test_create_agent_run_integrity_error_rejects_scope_mismatch(monkeypatch: pytest.MonkeyPatch):
    """验证 IntegrityError 后查到的既有 Run 作用域不一致时返回 409 且不提交。"""
    existing_run = SimpleNamespace(
        id="existing-run",
        conversation_thread_id="other-thread",
        agent_slug="default",
        status="pending",
        request_id="req-1",
        uid="user-1",
        run_type="chat",
        created_by_run_id=None,
        subagent_thread_relation_id=None,
    )
    db = _patch_agent_run_creation(
        monkeypatch,
        existing_run_after_rollback=existing_run,
        raise_create_integrity_error=True,
    )

    with pytest.raises(agent_run_service.HTTPException) as exc:
        await agent_run_service.create_agent_run_view(
            input_message=_chat_input("hello"),
            agent_slug="default",
            thread_id="thread-1",
            meta={"request_id": "req-1"},
            current_uid="user-1",
            db=db,
        )

    assert exc.value.status_code == 409
    assert exc.value.detail == "request_id 冲突"
    assert "rollback_savepoint" in db.order
    assert "rollback" not in db.order
    assert "commit" not in db.order


@pytest.mark.asyncio
async def test_create_agent_run_integrity_error_returns_run_busy_for_active_thread(
    monkeypatch: pytest.MonkeyPatch,
):
    """验证 IntegrityError 后若同线程已存在活跃 Run，返回 run_busy 并携带活跃 Run ID。"""
    db = _patch_agent_run_creation(
        monkeypatch,
        active_run_after_rollback=SimpleNamespace(id="active-run", status="pending"),
        raise_create_integrity_error=True,
    )

    with pytest.raises(agent_run_service.HTTPException) as exc:
        await agent_run_service.create_agent_run_view(
            input_message=_chat_input("hello"),
            agent_slug="default",
            thread_id="thread-1",
            meta={"request_id": "req-2"},
            current_uid="user-1",
            db=db,
        )

    assert exc.value.status_code == 409
    assert exc.value.detail["code"] == "run_busy"
    assert exc.value.detail["active_run_id"] == "active-run"
    assert db.request_id_lookups == ["req-2", "req-2"]
    assert "rollback_savepoint" in db.order
    assert "rollback" not in db.order
    assert "commit" not in db.order


@pytest.mark.asyncio
async def test_create_resume_run_marks_input_message_source(monkeypatch: pytest.MonkeyPatch):
    """验证恢复 Run 继承父运行来源与渠道、创建 resume 输入消息并标记 ask_user_question_resume 来源。"""
    db = _patch_agent_run_creation(
        monkeypatch,
        message_id=11,
        parent_run=SimpleNamespace(
            id="parent-run",
            conversation_thread_id="thread-1",
            status="interrupted",
            input_payload={"model_spec": "parent-model", "tool_approval_mode": "default"},
            source="agent_call",
            channel="api",
        ),
    )

    result = await agent_run_service.create_agent_run_view(
        input_message=None,
        agent_slug="default",
        thread_id="thread-1",
        meta={"request_id": "resume-req"},
        current_uid="user-1",
        db=db,
        resume={"language": "python"},
        created_by_run_id="parent-run",
    )

    assert result["run_id"] == db.created_run.id
    assert db.created_run_kwargs["run_type"] == "resume"
    assert db.created_run_kwargs["created_by_run_id"] == "parent-run"
    assert db.created_run_kwargs["input_message_id"] == 11
    assert db.created_run_kwargs["source"] == "agent_call"
    assert db.created_run_kwargs["channel"] == "api"
    assert db.added[0].message_type == "resume"
    assert db.added[0].extra_metadata["source"] == "ask_user_question_resume"


@pytest.mark.asyncio
async def test_create_resume_run_preserves_explicit_origin_snapshot(monkeypatch: pytest.MonkeyPatch):
    """验证显式传入的来源、渠道、外部 ID 与来源元数据在恢复 Run 中原样保留。"""
    db = _patch_agent_run_creation(
        monkeypatch,
        parent_run=SimpleNamespace(
            id="parent-run",
            conversation_thread_id="thread-1",
            status="interrupted",
            input_payload={"model_spec": "parent-model", "tool_approval_mode": "default"},
            source="agent_call",
            channel="api",
            external_id="original-message",
            origin_metadata={"original": "metadata"},
        ),
    )

    await agent_run_service.create_agent_run_view(
        input_message=None,
        agent_slug="default",
        thread_id="thread-1",
        meta={"request_id": "resume-req"},
        current_uid="user-1",
        db=db,
        resume={"decisions": [{"type": "approve"}]},
        created_by_run_id="parent-run",
        source="chat",
        channel="web",
        external_id="approval-message",
        origin_metadata={"approval": "metadata"},
    )

    assert db.created_run_kwargs["source"] == "chat"
    assert db.created_run_kwargs["channel"] == "web"
    assert db.created_run_kwargs["external_id"] == "approval-message"
    assert db.created_run_kwargs["origin_metadata"] == {"approval": "metadata"}


@pytest.mark.asyncio
async def test_create_resume_run_without_request_id_reuses_stable_key(monkeypatch: pytest.MonkeyPatch):
    """验证无 request_id 的恢复请求生成稳定 resume key，重试时复用既有 Run 且幂等入队。"""
    parent_run = SimpleNamespace(
        id="parent-run",
        conversation_thread_id="thread-1",
        status="interrupted",
        input_payload={"model_spec": "parent-model", "tool_approval_mode": "default"},
    )
    first_db = _patch_agent_run_creation(monkeypatch, parent_run=parent_run)

    await agent_run_service.create_agent_run_view(
        input_message=None,
        agent_slug="default",
        thread_id="thread-1",
        meta={},
        current_uid="user-1",
        db=first_db,
        resume={"language": "python", "answer": "ok"},
        created_by_run_id="parent-run",
    )

    request_id = first_db.created_run_kwargs["request_id"]
    existing_run = SimpleNamespace(
        id="existing-resume-run",
        conversation_thread_id="thread-1",
        agent_slug="default",
        status="pending",
        request_id=request_id,
        uid="user-1",
        run_type="resume",
        created_by_run_id="parent-run",
        subagent_thread_relation_id=None,
    )
    retry_db = _patch_agent_run_creation(monkeypatch, existing_run=existing_run, parent_run=parent_run)

    result = await agent_run_service.create_agent_run_view(
        input_message=None,
        agent_slug="default",
        thread_id="thread-1",
        meta={},
        current_uid="user-1",
        db=retry_db,
        resume={"answer": "ok", "language": "python"},
        created_by_run_id="parent-run",
    )

    assert result["run_id"] == "existing-resume-run"
    assert request_id.startswith("resume:")
    assert len(request_id) <= 64
    assert retry_db.request_id_lookups == [request_id]
    assert retry_db.created_run_kwargs is None
    assert retry_db.order[-2:] == ["commit", "enqueue"]
    assert retry_db.enqueued == [("process_agent_run", "existing-resume-run", "run:existing-resume-run")]


@pytest.mark.asyncio
async def test_create_resume_run_requires_parent_run_id(monkeypatch: pytest.MonkeyPatch):
    """验证恢复 Run 缺少 created_by_run_id 时返回 422。"""
    db = _patch_agent_run_creation(monkeypatch)

    with pytest.raises(agent_run_service.HTTPException) as exc:
        await agent_run_service.create_agent_run_view(
            input_message=None,
            agent_slug="default",
            thread_id="thread-1",
            meta={"request_id": "resume-req"},
            current_uid="user-1",
            db=db,
            resume={"language": "python"},
        )

    assert exc.value.status_code == 422
    assert exc.value.detail == "created_by_run_id 不能为空"
    assert db.created_run_kwargs is None


@pytest.mark.asyncio
async def test_create_resume_run_rejects_non_interrupted_parent(monkeypatch: pytest.MonkeyPatch):
    """验证父 Run 非 interrupted 状态时拒绝恢复并返回 409。"""
    db = _patch_agent_run_creation(
        monkeypatch,
        parent_run=SimpleNamespace(
            id="parent-run",
            conversation_thread_id="thread-1",
            status="running",
            input_payload={"model_spec": "parent-model", "tool_approval_mode": "default"},
        ),
    )

    with pytest.raises(agent_run_service.HTTPException) as exc:
        await agent_run_service.create_agent_run_view(
            input_message=None,
            agent_slug="default",
            thread_id="thread-1",
            meta={"request_id": "resume-req"},
            current_uid="user-1",
            db=db,
            resume={"language": "python"},
            created_by_run_id="parent-run",
        )

    assert exc.value.status_code == 409
    assert exc.value.detail == "只有 interrupted run 可以恢复"
    assert db.created_run_kwargs is None


@pytest.mark.asyncio
async def test_create_resume_run_rejects_superseded_interrupt(monkeypatch: pytest.MonkeyPatch):
    """验证父中断已被更新的 Run 取代时返回 resume_superseded 冲突。"""
    parent_run = SimpleNamespace(
        id="parent-run",
        conversation_thread_id="thread-1",
        status="interrupted",
        input_payload={"model_spec": "parent-model", "tool_approval_mode": "default"},
    )
    newer_run = SimpleNamespace(id="newer-run", status="failed")
    db = _patch_agent_run_creation(monkeypatch, parent_run=parent_run, latest_run=newer_run)

    with pytest.raises(agent_run_service.HTTPException) as exc:
        await agent_run_service.create_agent_run_view(
            input_message=None,
            agent_slug="default",
            thread_id="thread-1",
            meta={"request_id": "resume-req"},
            current_uid="user-1",
            db=db,
            resume={"language": "python"},
            created_by_run_id="parent-run",
        )

    assert exc.value.status_code == 409
    assert exc.value.detail["code"] == "resume_superseded"


@pytest.mark.asyncio
async def test_create_resume_run_rejects_parent_without_model_snapshot(monkeypatch: pytest.MonkeyPatch):
    """验证父 Run 缺少模型快照时拒绝恢复并返回 409。"""
    db = _patch_agent_run_creation(
        monkeypatch,
        parent_run=SimpleNamespace(
            id="parent-run",
            conversation_thread_id="thread-1",
            status="interrupted",
            input_payload={},
        ),
    )

    with pytest.raises(agent_run_service.HTTPException) as exc:
        await agent_run_service.create_agent_run_view(
            input_message=None,
            agent_slug="default",
            thread_id="thread-1",
            meta={"request_id": "resume-req"},
            current_uid="user-1",
            db=db,
            resume={"language": "python"},
            created_by_run_id="parent-run",
        )

    assert exc.value.status_code == 409
    assert exc.value.detail == "被恢复的运行任务缺少模型快照"
    assert db.created_run_kwargs is None


@pytest.mark.asyncio
async def test_create_agent_run_rejects_active_checkpoint_run(monkeypatch: pytest.MonkeyPatch):
    """验证线程存在活跃 Run 时创建新 Run 返回 run_busy 并携带活跃 Run ID。"""
    db = _patch_agent_run_creation(monkeypatch, active_run=SimpleNamespace(id="active-run", status="running"))

    with pytest.raises(agent_run_service.HTTPException) as exc:
        await agent_run_service.create_agent_run_view(
            input_message=_chat_input("hello"),
            agent_slug="default",
            thread_id="thread-1",
            meta={"request_id": "req-1"},
            current_uid="user-1",
            db=db,
        )

    assert exc.value.status_code == 409
    assert exc.value.detail["code"] == "run_busy"
    assert exc.value.detail["active_run_id"] == "active-run"
    assert db.active_run_lookup == {
        "agent_slug": "default",
        "conversation_thread_id": "thread-1",
        "uid": "user-1",
    }
    assert db.created_run_kwargs is None


# ==================== run 结果基础能力 ====================


@pytest.mark.asyncio
async def test_get_agent_run_result_uses_output_message_id(monkeypatch: pytest.MonkeyPatch):
    """验证结果查询按 output_message_id 读取输出消息，并返回内容、trace 与计时字段。"""
    run = SimpleNamespace(
        id="run-1",
        status="completed",
        agent_slug="default-chatbot",
        conversation_thread_id="thread-1",
        conversation_id=10,
        request_id="req-1",
        output_message_id=2,
        error_type=None,
        error_message=None,
    )
    output_message = SimpleNamespace(
        id=2,
        role="assistant",
        content="older",
        extra_metadata={"langfuse_trace_id": "trace-old"},
    )

    class RunOutputRepo:
        """断言输出查询参数并返回预置输出消息的仓储替身。"""
        def __init__(self, db):
            """断言注入的数据库对象就是测试传入的 fake_db。"""
            assert db is fake_db

        async def get_output_message(self, **kwargs):
            """断言查询绑定 run_id、conversation_id、output_message_id 与 legacy 回退标志后返回输出消息。"""
            assert kwargs == {
                "run_id": "run-1",
                "conversation_id": 10,
                "output_message_id": 2,
                "allow_legacy_fallback": True,
            }
            return output_message

    class RunRepo:
        """按用户返回固定 Run 的仓储替身。"""
        def __init__(self, db):
            """保存数据库引用。"""
            self.db = db

        async def get_run_for_user(self, run_id: str, uid: str):
            """断言 Run ID 与用户并返回固定 Run。"""
            assert run_id == "run-1"
            assert uid == "user-1"
            return run

    monkeypatch.setattr(agent_run_service, "AgentRunRepository", RunRepo)
    monkeypatch.setattr(agent_run_service, "AgentRunOutputRepository", RunOutputRepo)
    fake_db = object()

    payload = await agent_run_service.get_agent_run_result(run_id="run-1", current_uid="user-1", db=fake_db)

    assert payload["status"] == "completed"
    assert payload["output"] == "older"
    assert payload["final_message_id"] == 2
    assert payload["langfuse_trace_id"] == "trace-old"
    assert payload["timing"]["first_output_latency_ms"] is None
    assert "debug" not in payload


@pytest.mark.asyncio
async def test_get_agent_run_result_prefers_run_trace_without_final_message(monkeypatch: pytest.MonkeyPatch):
    """验证无最终输出消息时结果仍返回空输出，并优先使用 Run 自身 trace ID。"""
    run = SimpleNamespace(
        id="run-1",
        status="failed",
        agent_slug="default-chatbot",
        conversation_thread_id="thread-1",
        conversation_id=10,
        request_id="req-1",
        output_message_id=None,
        langfuse_trace_id="trace-run",
        error_type="model_error",
        error_message="failed before output",
    )

    class RunRepo:
        """按用户返回固定失败 Run 的仓储替身。"""
        def __init__(self, db):
            """忽略数据库引用。"""
            del db

        async def get_run_for_user(self, run_id: str, uid: str):
            """断言查询范围并返回固定 Run。"""
            assert (run_id, uid) == ("run-1", "user-1")
            return run

    class RunOutputRepo:
        """始终无输出消息的仓储替身。"""
        def __init__(self, db):
            """忽略数据库引用。"""
            del db

        async def get_output_message(self, **_kwargs):
            """返回 None 表示不存在输出消息。"""
            return None

    monkeypatch.setattr(agent_run_service, "AgentRunRepository", RunRepo)
    monkeypatch.setattr(agent_run_service, "AgentRunOutputRepository", RunOutputRepo)

    payload = await agent_run_service.get_agent_run_result(run_id="run-1", current_uid="user-1", db=object())

    assert payload["output"] == ""
    assert payload["final_message_id"] is None
    assert payload["langfuse_trace_id"] == "trace-run"


@pytest.mark.asyncio
async def test_get_agent_run_result_does_not_fallback_when_explicit_binding_is_invalid(
    monkeypatch: pytest.MonkeyPatch,
):
    """验证显式 output_message_id 无效时不做 legacy 回退，仅查询一次且返回空输出与空 trace。"""
    run = SimpleNamespace(
        id="run-1",
        status="completed",
        agent_slug="default-chatbot",
        conversation_thread_id="thread-1",
        conversation_id=10,
        request_id="req-1",
        output_message_id=99,
        error_type=None,
        error_message=None,
    )
    output_queries: list[dict] = []

    class RunRepo:
        """按用户返回固定 Run 的仓储替身。"""
        def __init__(self, db):
            """忽略数据库引用。"""
            del db

        async def get_run_for_user(self, run_id: str, uid: str):
            """断言查询范围并返回固定 Run。"""
            assert (run_id, uid) == ("run-1", "user-1")
            return run

    class RunOutputRepo:
        """记录输出查询参数并返回空结果的仓储替身。"""
        def __init__(self, db):
            """忽略数据库引用。"""
            del db

        async def get_output_message(self, **kwargs):
            """记录查询参数并返回 None。"""
            output_queries.append(kwargs)
            return None

    monkeypatch.setattr(agent_run_service, "AgentRunRepository", RunRepo)
    monkeypatch.setattr(agent_run_service, "AgentRunOutputRepository", RunOutputRepo)

    payload = await agent_run_service.get_agent_run_result(run_id="run-1", current_uid="user-1", db=object())

    assert output_queries == [
        {
            "run_id": "run-1",
            "conversation_id": 10,
            "output_message_id": 99,
            "allow_legacy_fallback": True,
        }
    ]
    assert payload["output"] == ""
    assert payload["final_message_id"] is None
    assert payload["langfuse_trace_id"] is None


@pytest.mark.asyncio
async def test_get_agent_run_result_missing_run_returns_failed(monkeypatch: pytest.MonkeyPatch):
    """验证 Run 不存在或不可见时结果返回 failed 与 run_not_found。"""
    class RunRepo:
        """始终找不到 Run 的仓储替身。"""
        def __init__(self, db):
            """保存数据库引用。"""
            self.db = db

        async def get_run_for_user(self, run_id: str, uid: str):
            """返回 None 模拟 Run 不存在。"""
            del run_id, uid
            return None

    monkeypatch.setattr(agent_run_service, "AgentRunRepository", RunRepo)

    payload = await agent_run_service.get_agent_run_result(run_id="run-x", current_uid="user-1", db=object())

    assert payload["status"] == "failed"
    assert payload["error"]["type"] == "run_not_found"


@pytest.mark.asyncio
async def test_get_agent_run_langfuse_link_resolves_bound_trace(monkeypatch: pytest.MonkeyPatch):
    """验证有 Langfuse trace 时先提交事务再解析 trace URL 并返回可用链接。"""
    class FakeDb:
        """记录 commit 是否发生的数据库替身。"""
        committed = False

        async def commit(self):
            """标记事务已提交。"""
            self.committed = True

    async def fake_result(*, run_id: str, current_uid: str, db):
        """断言查询参数并返回带 trace ID 的已完成结果。"""
        assert (run_id, current_uid, db) == ("run-1", "user-1", fake_db)
        return {"status": "completed", "langfuse_trace_id": "trace-1"}

    async def fake_trace_url(trace_id: str):
        """断言 trace ID 与提交顺序并返回预置 URL。"""
        assert trace_id == "trace-1"
        assert fake_db.committed is True
        return "https://langfuse.example/project/project-1/traces/trace-1"

    monkeypatch.setattr(agent_run_service, "get_agent_run_result", fake_result)
    monkeypatch.setattr(agent_run_service, "get_trace_url_by_id_async", fake_trace_url)
    fake_db = FakeDb()

    payload = await agent_run_service.get_agent_run_langfuse_link(
        run_id="run-1",
        current_uid="user-1",
        db=fake_db,
    )

    assert payload == {
        "run_id": "run-1",
        "available": True,
        "url": "https://langfuse.example/project/project-1/traces/trace-1",
    }


@pytest.mark.asyncio
async def test_get_agent_run_langfuse_link_does_not_resolve_without_trace(monkeypatch: pytest.MonkeyPatch):
    """验证 Run 无 trace ID 时不调用 Langfuse 并返回 trace_not_available。"""
    async def fake_result(**_kwargs):
        """返回不含 langfuse_trace_id 的结果。"""
        return {"status": "completed", "langfuse_trace_id": None}

    async def unexpected_trace_url(_trace_id: str):
        """无 trace 时若解析 URL 则让测试失败。"""
        raise AssertionError("无 trace 的 Run 不应调用 Langfuse")

    monkeypatch.setattr(agent_run_service, "get_agent_run_result", fake_result)
    monkeypatch.setattr(agent_run_service, "get_trace_url_by_id_async", unexpected_trace_url)

    payload = await agent_run_service.get_agent_run_langfuse_link(
        run_id="run-1",
        current_uid="user-1",
        db=object(),
    )

    assert payload == {"run_id": "run-1", "available": False, "reason": "trace_not_available"}


@pytest.mark.asyncio
async def test_get_agent_run_langfuse_link_reports_optional_provider_unavailable(monkeypatch: pytest.MonkeyPatch):
    """验证 Langfuse 可选服务不可用时返回 langfuse_unavailable 而非报错。"""
    class FakeDb:
        """提供 commit 方法的空数据库替身。"""
        async def commit(self):
            """空实现，模拟事务提交。"""
            return None

    async def fake_result(**_kwargs):
        """返回带 trace ID 的已完成结果。"""
        return {"status": "completed", "langfuse_trace_id": "trace-1"}

    async def fake_trace_url(_trace_id: str):
        """返回 None 模拟 Langfuse 不可用。"""
        return None

    monkeypatch.setattr(agent_run_service, "get_agent_run_result", fake_result)
    monkeypatch.setattr(agent_run_service, "get_trace_url_by_id_async", fake_trace_url)

    payload = await agent_run_service.get_agent_run_langfuse_link(
        run_id="run-1",
        current_uid="user-1",
        db=FakeDb(),
    )

    assert payload == {"run_id": "run-1", "available": False, "reason": "langfuse_unavailable"}


@pytest.mark.asyncio
async def test_get_agent_run_langfuse_link_hides_missing_run(monkeypatch: pytest.MonkeyPatch):
    """验证 Run 不存在时链接接口返回 404 并隐藏内部错误细节。"""
    async def fake_result(**_kwargs):
        """返回 run_not_found 失败结果。"""
        return {"status": "failed", "error": {"type": "run_not_found", "message": "运行任务不存在"}}

    monkeypatch.setattr(agent_run_service, "get_agent_run_result", fake_result)

    with pytest.raises(agent_run_service.HTTPException) as exc:
        await agent_run_service.get_agent_run_langfuse_link(
            run_id="run-x",
            current_uid="user-1",
            db=object(),
        )

    assert exc.value.status_code == 404
    assert exc.value.detail == "运行任务不存在"


@pytest.mark.asyncio
async def test_await_agent_run_result_drains_stream_then_loads_result(monkeypatch: pytest.MonkeyPatch):
    """验证等待 Run 结果会先完整消费 SSE 流，再从持久化结果加载最终输出。"""
    drained: list[str] = []

    async def fake_stream(*, run_id: str, after_seq: str, current_uid: str, verbose: bool):
        """按预期参数产出 messages 与 end 两个 SSE chunk 并记录消费。"""
        assert run_id == "run-1"
        assert after_seq == "0-0"
        assert current_uid == "user-1"
        assert verbose is False
        for chunk in ("event: messages\n\n", "event: end\n\n"):
            drained.append(chunk)
            yield chunk

    async def fake_load(*, run_id: str, current_uid: str):
        """断言参数并返回预置最终结果。"""
        assert run_id == "run-1"
        assert current_uid == "user-1"
        return {"status": "completed", "output": "final"}

    monkeypatch.setattr(agent_run_service, "stream_agent_run_events", fake_stream)
    monkeypatch.setattr(agent_run_service, "load_agent_run_result", fake_load)

    payload = await agent_run_service.await_agent_run_result(run_id="run-1", current_uid="user-1")

    assert len(drained) == 2
    assert payload == {"status": "completed", "output": "final"}


@pytest.mark.asyncio
async def test_await_agent_run_result_raises_when_stream_ends_before_terminal(monkeypatch: pytest.MonkeyPatch):
    """验证 SSE 流在终态前结束时抛出 AgentRunWaitTimeout 并携带最后一次结果。"""
    async def fake_stream(*, run_id: str, after_seq: str, current_uid: str, verbose: bool):
        """仅产出 heartbeat 后结束流。"""
        assert run_id == "run-1"
        assert after_seq == "0-0"
        assert current_uid == "user-1"
        assert verbose is False
        yield ": heartbeat\n\n"

    async def fake_load(*, run_id: str, current_uid: str):
        """返回仍在运行的 Run 结果。"""
        assert run_id == "run-1"
        assert current_uid == "user-1"
        return {"status": "running", "agent_run_id": run_id, "output": ""}

    monkeypatch.setattr(agent_run_service, "stream_agent_run_events", fake_stream)
    monkeypatch.setattr(agent_run_service, "load_agent_run_result", fake_load)

    with pytest.raises(agent_run_service.AgentRunWaitTimeout) as exc_info:
        await agent_run_service.await_agent_run_result(run_id="run-1", current_uid="user-1")

    assert exc_info.value.result == {"status": "running", "agent_run_id": "run-1", "output": ""}


@pytest.mark.asyncio
async def test_cancel_agent_run_view_cascades_children(monkeypatch: pytest.MonkeyPatch):
    """验证取消 Run 视图级联请求取消子 Run，并在提交事务后发布取消信号。"""
    parent_run = SimpleNamespace(id="parent-run", uid="user-1", to_dict=lambda: {"id": "parent-run"})
    child_runs = [SimpleNamespace(id="child-1"), SimpleNamespace(id="child-2")]
    requested: list[str] = []
    signals: list[tuple[list[str], bool]] = []

    class Db:
        """记录 commit 的数据库替身。"""
        committed = False

        async def commit(self):
            """标记事务已提交。"""
            self.committed = True

    class RunRepo:
        """请求取消执行树并返回父 Run 与待取消 Run 列表的仓储替身。"""
        def __init__(self, db):
            """保存数据库引用。"""
            self.db = db

        async def request_cancel_execution_tree(self, *, run_id: str, uid: str, cascade_descendants: bool):
            """断言取消范围与级联标志并返回取消结果。"""
            assert run_id == "parent-run"
            assert uid == "user-1"
            assert cascade_descendants is True
            requested.extend(["parent-run", *(child.id for child in child_runs)])
            return parent_run, list(requested)

    async def fake_publish_cancel_signals(run_ids: list[str]):
        """记录发布的 Run ID 列表及事务是否已提交。"""
        signals.append((run_ids, db.committed))

    monkeypatch.setattr(agent_run_service, "AgentRunRepository", RunRepo)
    monkeypatch.setattr(agent_run_service, "publish_cancel_signals", fake_publish_cancel_signals)
    db = Db()

    result = await agent_run_service.cancel_agent_run_view(
        run_id="parent-run",
        current_uid="user-1",
        db=db,
    )

    assert result["run"]["id"] == "parent-run"
    assert requested == ["parent-run", "child-1", "child-2"]
    assert signals == [(["parent-run", "child-1", "child-2"], True)]


@pytest.mark.asyncio
async def test_resolve_agent_run_model_spec_rejects_unknown_explicit_model(monkeypatch: pytest.MonkeyPatch):
    """验证显式指定未知模型时返回 422。"""
    monkeypatch.setattr(agent_run_service.model_cache, "get_model_info", lambda spec: None)
    with pytest.raises(agent_run_service.HTTPException) as exc:
        await agent_run_service.resolve_agent_run_model_spec("nope", "default:model")
    assert exc.value.status_code == 422


@pytest.mark.asyncio
async def test_resolve_agent_run_model_spec_rejects_non_chat_explicit_model(monkeypatch: pytest.MonkeyPatch):
    """验证显式指定非 chat 类型模型时返回 422。"""
    monkeypatch.setattr(
        agent_run_service.model_cache,
        "get_model_info",
        lambda spec: SimpleNamespace(model_type="embedding"),
    )
    with pytest.raises(agent_run_service.HTTPException) as exc:
        await agent_run_service.resolve_agent_run_model_spec("embed-1", "default:model")
    assert exc.value.status_code == 422


@pytest.mark.asyncio
async def test_resolve_agent_run_model_spec_strips_explicit_chat_model(monkeypatch: pytest.MonkeyPatch):
    """验证显式 chat 模型会去除首尾空白后返回并参与校验。"""
    seen = []

    def fake_get_model_info(spec):
        """记录校验的模型规格并返回 chat 类型。"""
        seen.append(spec)
        return SimpleNamespace(model_type="chat")

    monkeypatch.setattr(agent_run_service.model_cache, "get_model_info", fake_get_model_info)

    assert await agent_run_service.resolve_agent_run_model_spec(" gpt-x ", "default:model") == "gpt-x"
    assert seen == ["gpt-x"]


@pytest.mark.asyncio
async def test_resolve_agent_run_model_spec_uses_configured_model_without_loading_system_default(
    monkeypatch: pytest.MonkeyPatch,
):
    """验证已配置 Agent 模型时直接校验使用，不读取系统默认模型。"""
    async def unexpected_get(*_args):
        """配置模型路径若读取系统默认选项则让测试失败。"""
        raise AssertionError("configured model should not read system default")

    monkeypatch.setattr(type(agent_run_service.system_options), "get", unexpected_get)
    monkeypatch.setattr(
        agent_run_service.model_cache,
        "get_model_info",
        lambda spec: SimpleNamespace(model_type="chat") if spec == "agent:model" else None,
    )

    assert await agent_run_service.resolve_agent_run_model_spec(None, " agent:model ") == "agent:model"


@pytest.mark.asyncio
async def test_resolve_agent_run_model_spec_validates_configured_model(monkeypatch: pytest.MonkeyPatch):
    """验证配置的 Agent 模型无效时返回 422。"""
    monkeypatch.setattr(agent_run_service.model_cache, "get_model_info", lambda _spec: None)

    with pytest.raises(agent_run_service.HTTPException) as exc:
        await agent_run_service.resolve_agent_run_model_spec(None, "missing:model")

    assert exc.value.status_code == 422


def _patch_agent_run_creation(
    monkeypatch: pytest.MonkeyPatch,
    *,
    agent_config_json: dict | None = None,
    message_id: int = 10,
    active_run: SimpleNamespace | None = None,
    active_run_after_rollback: SimpleNamespace | None = None,
    existing_run: SimpleNamespace | None = None,
    existing_run_after_rollback: SimpleNamespace | None = None,
    parent_run: SimpleNamespace | None = None,
    latest_run: SimpleNamespace | None = None,
    raise_create_integrity_error: bool = False,
):
    """为 Run 创建视图安装全套仓储、模型与队列替身，并返回记录操作顺序的假数据库。"""
    runs_by_id = {
        "parent-agent-run": SimpleNamespace(
            id="parent-agent-run",
            conversation_id=99,
            conversation_thread_id="parent-thread",
        )
    }
    if parent_run:
        parent_run.agent_slug = getattr(parent_run, "agent_slug", "default")
        runs_by_id["parent-run"] = parent_run
    db = _CreateRunDb(
        message_id=message_id,
        active_run=active_run,
        active_run_after_rollback=active_run_after_rollback,
        existing_run=existing_run,
        existing_run_after_rollback=existing_run_after_rollback,
        runs_by_id=runs_by_id,
        latest_run=latest_run,
        raise_create_integrity_error=raise_create_integrity_error,
    )

    class ConvRepo:
        """返回固定活跃会话的会话仓储替身。"""
        def __init__(self, db_session):
            """忽略数据库参数。"""
            del db_session

        async def get_conversation_by_thread_id(self, thread_id: str):
            """返回固定活跃会话。"""
            del thread_id
            return SimpleNamespace(id=1, uid="user-1", status="active", agent_id="default")

        async def lock_conversation_by_thread_id(self, thread_id: str):
            """委托查询返回同一会话。"""
            return await self.get_conversation_by_thread_id(thread_id)

    class AgentRepo:
        """返回固定 Agent 定义与配置的仓储替身。"""
        def __init__(self, db_session):
            """忽略数据库参数。"""
            del db_session

        async def get_visible_by_slug(self, *, slug: str, user, kind="main"):
            """返回指定 slug、后端与配置的 Agent 替身。"""
            del user
            is_subagent = kind == "subagent"
            return SimpleNamespace(
                slug=slug,
                name="Default",
                backend_id="ChatbotAgent",
                config_json=agent_config_json or {"context": {}},
                is_subagent=is_subagent,
            )

    class Queue:
        """断言提交后入队并记录 ARQ 入队参数的队列替身。"""
        async def enqueue_job(self, job_name: str, run_id: str, _job_id: str):
            """断言数据库已提交并记录 job 名称、Run ID 与 job ID。"""
            assert db.committed is True
            db.order.append("enqueue")
            db.enqueued.append((job_name, run_id, _job_id))

    async def fake_get_arq_pool():
        """返回预置队列替身。"""
        return Queue()

    monkeypatch.setattr(agent_run_service.agent_manager, "get_agent", lambda backend_id: _FakeBackend())
    monkeypatch.setattr(agent_run_service, "AgentRepository", AgentRepo)
    monkeypatch.setattr(agent_run_service, "ConversationRepository", ConvRepo)
    monkeypatch.setattr(agent_run_service, "AgentRunRepository", _CreateRunRepo)
    monkeypatch.setattr(agent_run_service, "get_arq_pool", fake_get_arq_pool)

    async def get_system_options(_option, _db=None):
        """返回固定系统默认模型选项。"""
        return {"default_model": "system-default:model"}

    monkeypatch.setattr(type(agent_run_service.system_options), "get", get_system_options)
    monkeypatch.setattr(
        agent_run_service.model_cache,
        "get_model_info",
        lambda _spec: SimpleNamespace(model_type="chat"),
    )
    return db


@pytest.mark.asyncio
async def test_create_chat_run_persists_validated_model_spec(monkeypatch: pytest.MonkeyPatch):
    """验证显式传入且校验通过的 chat 模型被写入 Run 的输入快照。"""
    monkeypatch.setattr(
        agent_run_service.model_cache,
        "get_model_info",
        lambda spec: SimpleNamespace(model_type="chat"),
    )
    db = _patch_agent_run_creation(monkeypatch)

    await agent_run_service.create_agent_run_view(
        input_message=_chat_input("hello"),
        agent_slug="default",
        thread_id="thread-1",
        meta={"request_id": "req-1"},
        current_uid="user-1",
        db=db,
        model_spec="claude-x",
    )

    assert db.created_run_kwargs["input_payload"]["model_spec"] == "claude-x"


@pytest.mark.asyncio
async def test_create_chat_run_with_image_persists_multimodal_message_type(monkeypatch: pytest.MonkeyPatch):
    """验证带图片的聊天输入持久化为 multimodal_image 消息并构造含文本与图片 data URL 的 raw_message。"""
    db = _patch_agent_run_creation(monkeypatch)

    await agent_run_service.create_agent_run_view(
        input_message=_chat_input("看图", "base64-image"),
        agent_slug="default",
        thread_id="thread-1",
        meta={"request_id": "req-1"},
        current_uid="user-1",
        db=db,
    )

    assert db.created_run_kwargs["input_payload"] == {
        "model_spec": "agent-default-model",
        "tool_approval_mode": "default",
    }
    assert db.added[0].message_type == "multimodal_image"
    assert db.added[0].image_content == "base64-image"
    raw_message = db.added[0].extra_metadata["raw_message"]
    assert raw_message["type"] == "human"
    assert raw_message["content"][0] == {"type": "text", "text": "看图"}
    assert raw_message["content"][1]["image_url"]["url"] == "data:image/jpeg;base64,base64-image"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("configured_model", "expected_spec"),
    [
        ("agent-config-model", "agent-config-model"),
        ("", "system-default:model"),
    ],
)
async def test_create_chat_run_snapshots_model_spec_source(
    monkeypatch: pytest.MonkeyPatch, configured_model: str, expected_spec: str
):
    """验证 Run 模型快照优先使用 Agent 配置模型，否则回退系统默认模型且不写入消息元数据。"""
    db = _patch_agent_run_creation(
        monkeypatch,
        agent_config_json={"context": {"model": configured_model}},
    )

    await agent_run_service.create_agent_run_view(
        input_message=_chat_input("hello"),
        agent_slug="default",
        thread_id="thread-1",
        meta={"request_id": "req-1"},
        current_uid="user-1",
        db=db,
        model_spec=None,
    )

    assert db.created_run_kwargs["input_payload"]["model_spec"] == expected_spec
    assert "model_spec" not in db.added[0].extra_metadata


@pytest.mark.asyncio
async def test_create_resume_run_inherits_parent_model_spec(monkeypatch: pytest.MonkeyPatch):
    # 即使 resume 入参传了别的模型，也必须沿用父运行的模型
    """验证恢复 Run 忽略传入模型，继承父运行快照中的模型与工具审批模式。"""
    db = _patch_agent_run_creation(
        monkeypatch,
        parent_run=SimpleNamespace(
            id="parent-run",
            conversation_thread_id="thread-1",
            status="interrupted",
            input_payload={"model_spec": "parent-model", "tool_approval_mode": "always_trust"},
        ),
    )

    await agent_run_service.create_agent_run_view(
        input_message=None,
        agent_slug="default",
        thread_id="thread-1",
        meta={"request_id": "resume-req"},
        current_uid="user-1",
        db=db,
        model_spec="ignored-model",
        resume={"language": "python"},
        created_by_run_id="parent-run",
    )

    assert db.created_run_kwargs["input_payload"]["model_spec"] == "parent-model"
    assert db.created_run_kwargs["input_payload"]["tool_approval_mode"] == "always_trust"


@pytest.mark.asyncio
async def test_create_resume_run_defaults_tool_approval_mode_for_legacy_parent(monkeypatch: pytest.MonkeyPatch):
    # 旧版本固化的 input_payload 没有 tool_approval_mode，resume 必须回退默认值而不能报错。
    """验证旧父运行快照缺少 tool_approval_mode 时恢复 Run 回退默认值。"""
    db = _patch_agent_run_creation(
        monkeypatch,
        parent_run=SimpleNamespace(
            id="parent-run",
            conversation_thread_id="thread-1",
            status="interrupted",
            input_payload={"model_spec": "parent-model"},
        ),
    )

    await agent_run_service.create_agent_run_view(
        input_message=None,
        agent_slug="default",
        thread_id="thread-1",
        meta={"request_id": "resume-req"},
        current_uid="user-1",
        db=db,
        resume={"decisions": [{"type": "approve"}]},
        created_by_run_id="parent-run",
    )

    assert db.created_run_kwargs["input_payload"]["tool_approval_mode"] == "default"


def test_resolve_tool_approval_mode_uses_request_then_agent_config_then_default():
    """验证工具审批模式按请求、Agent 配置、默认值优先级解析。"""
    assert agent_run_service.resolve_agent_run_tool_approval_mode("default", "always_trust") == "default"
    assert agent_run_service.resolve_agent_run_tool_approval_mode(None, "always_trust") == "always_trust"
    assert agent_run_service.resolve_agent_run_tool_approval_mode(None, None) == "default"


def test_resolve_tool_approval_mode_rejects_unknown_value():
    """验证未知工具审批模式返回 422。"""
    with pytest.raises(agent_run_service.HTTPException) as exc:
        agent_run_service.resolve_agent_run_tool_approval_mode("unknown", None)

    assert exc.value.status_code == 422


def test_validate_resume_input_accepts_only_approve_and_reject_decisions():
    """验证恢复输入仅接受 approve 与 reject 决策，其他类型返回 422。"""
    agent_run_service._validate_resume_input({"decisions": [{"type": "approve"}, {"type": "reject", "message": "no"}]})

    with pytest.raises(agent_run_service.HTTPException) as exc:
        agent_run_service._validate_resume_input({"decisions": [{"type": "edit"}]})

    assert exc.value.status_code == 422


@pytest.mark.parametrize(
    ("field", "chunk"),
    [
        (
            "compression",
            {
                "request_id": "req-1",
                "response": None,
                "thread_id": "thread-1",
                "status": "context_compression",
                "compression": {"type": "copiaclaw.context_compression", "status": "started"},
                "meta": {"uid": "user-1"},
            },
        ),
        (
            "approval",
            {
                "status": "human_approval_required",
                "run_id": "run-1",
                "approval": {
                    "action_requests": [{"name": "execute", "args": {"command": "pytest -q"}}],
                    "review_configs": [{"action_name": "execute", "allowed_decisions": ["approve", "reject"]}],
                },
            },
        ),
    ],
)
def test_compact_stream_chunk_retains_status_and_field(field: str, chunk: dict):
    """验证压缩流 chunk 保留 status 与压缩或审批扩展字段。"""
    compact = agent_run_service._compact_stream_chunk(chunk)

    assert compact["status"] == chunk["status"]
    assert compact[field] == chunk[field]
