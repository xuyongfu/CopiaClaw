"""覆盖 run_worker 执行生命周期、取消与租约、事件缓冲、worker 启停及健康契约的单元测试。"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import importlib
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import copiaclaw.services.run_worker as run_worker
from arq.worker import RetryJob
from copiaclaw.config import options as config_options
from copiaclaw.services import task_service


@pytest.fixture(autouse=True)
def api_key_derivation_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    """为导入与执行路径提供满足最短长度要求的测试环境密钥。"""
    monkeypatch.setenv("JWT_SECRET_KEY", "test-jwt-secret-that-is-at-least-32-chars")
    monkeypatch.setenv("API_KEY_DERIVATION_SECRET", "test-api-key-derivation-secret-32-chars")
    monkeypatch.setenv("SANDBOX_PROVISIONER_TOKEN", "test-sandbox-token-that-is-at-least-32-chars")


class _RaisingAsyncIter:
    """在迭代时抛出指定异常的异步迭代器替身。"""
    def __init__(self, exc: Exception):
        """保存待抛出的异常。"""
        self._exc = exc

    def __aiter__(self):
        """返回自身作为异步迭代器。"""
        return self

    async def __anext__(self):
        """每次迭代都抛出构造时指定的异常。"""
        raise self._exc

    async def aclose(self):
        """模拟可关闭的执行流。"""


@pytest.mark.parametrize("cancellation", ["signal", "outer", "consumer_body"])
async def test_stream_cancellation_closes_execution_before_owner_cleanup(cancellation):
    """用户信号、基础设施取消及消费侧取消均不得留下旧执行副作用。"""
    entered, release, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()
    effects = []
    ctx = run_worker.RunContext(run_id="run-cancel", worker_id="owner")

    async def stream():
        """用独立屏障检测取消后仍继续执行的旧任务。"""
        try:
            if cancellation == "consumer_body":
                yield b"first"
            entered.set()
            await release.wait()
            effects.append("old execution continued")
            yield b"late"
        finally:
            closed.set()

    producer = stream()

    async def consume():
        """以 Worker 的相同 close 边界消费，退出代表允许外层释放 owner。"""
        async with run_worker.aclosing(run_worker._consume_stream_with_cancel(producer, ctx)) as chunks:
            async for _ in chunks:
                entered.set()
                await release.wait()

    consumer = asyncio.create_task(consume())
    try:
        await asyncio.wait_for(entered.wait(), 1)
        if cancellation == "signal":
            ctx.cancel_event.set()
        else:
            consumer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(consumer, 1)
        assert closed.is_set(), "释放 owner 时旧执行尚未关闭"
        release.set()
        await asyncio.sleep(0)
        assert effects == []
    finally:
        release.set()
        consumer.cancel()
        await asyncio.gather(consumer, return_exceptions=True)
        await asyncio.sleep(0)
        await producer.aclose()


async def test_cancel_waiter_is_reused_for_all_stream_chunks():
    """完整输出保持顺序，一个 Run 的取消等待器只启动一次。"""
    waiter_starts = 0

    class Context:
        """只提供消费器需要的取消协议。"""

        async def wait_cancelled(self):
            """持续等待，记录逻辑等待器的创建次数。"""
            nonlocal waiter_starts
            waiter_starts += 1
            await asyncio.Event().wait()

    async def stream():
        """生成连续事件。"""
        for index in range(50):
            yield index

    results = [row async for row in run_worker._consume_stream_with_cancel(stream(), Context())]
    assert results == list(range(50))
    assert waiter_starts == 1


async def test_repeated_cancel_waits_for_async_execution_cleanup():
    """二次取消不能越过异步收尾屏障而释放执行 owner。"""
    entered, cleanup_started, release_cleanup, closed = (asyncio.Event() for _ in range(4))
    ctx = run_worker.RunContext(run_id="repeat-cancel", worker_id="owner")

    async def stream():
        """用异步屏障模拟节点和执行流的清理。"""
        try:
            entered.set()
            await asyncio.Event().wait()
            yield b"unreachable"
        finally:
            cleanup_started.set()
            await release_cleanup.wait()
            closed.set()

    async def consume():
        """外层退出是 owner 允许释放的时点。"""
        async with run_worker.aclosing(run_worker._consume_stream_with_cancel(stream(), ctx)) as chunks:
            async for _ in chunks:
                pass

    consumer = asyncio.create_task(consume())
    try:
        await asyncio.wait_for(entered.wait(), 1)
        consumer.cancel()
        await asyncio.wait_for(cleanup_started.wait(), 1)
        consumer.cancel()
        await asyncio.sleep(0)
        assert not consumer.done(), "二次取消提前释放了仍在清理的 owner"
        release_cleanup.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(consumer, 1)
        assert closed.is_set(), "执行流的异步清理被二次取消打断"
    finally:
        release_cleanup.set()
        consumer.cancel()
        await asyncio.gather(consumer, return_exceptions=True)


def test_durable_task_outer_timeout_tracks_configured_worker_default():
    """process_task 的 ARQ 外层超时始终比 tasker 默认超时多 30 秒。"""
    durable_function = next(
        function
        for function in run_worker.WorkerSettings.functions
        if getattr(function, "name", getattr(function, "__name__", None)) == "process_task"
    )

    assert task_service.tasker.default_timeout_seconds == task_service.TASKER_DEFAULT_TIMEOUT_SECONDS
    assert durable_function.timeout_s == task_service.TASKER_DEFAULT_TIMEOUT_SECONDS + 30


def test_durable_task_shipping_worker_accepts_default_above_24_hours():
    """子进程加载 shipping worker 配置时接受超过 24 小时的默认 task 超时。"""
    env = os.environ.copy()
    env["TASKER_DEFAULT_TIMEOUT_SECONDS"] = "172800"
    script = """
from copiaclaw.services.run_worker import WorkerSettings
from copiaclaw.services.task_service import tasker

durable = next(
    function
    for function in WorkerSettings.functions
    if getattr(function, "name", getattr(function, "__name__", None)) == "process_task"
)
assert tasker.default_timeout_seconds == 172800
assert durable.timeout_s == 172830
"""

    completed = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)

    assert completed.returncode == 0, completed.stderr


class _BytesAsyncIter:
    """按序产出预置字节块并支持显式 aclose 的异步迭代器替身。"""
    async def aclose(self):
        """模拟真实 async generator 的显式收尾协议。"""

    def __init__(self, values: list[bytes]):
        """复制输入字节块并初始化游标。"""
        self._values = list(values)
        self._idx = 0

    def __aiter__(self):
        """返回自身作为异步迭代器。"""
        return self

    async def __anext__(self):
        """依次返回字节块，耗尽后抛出 StopAsyncIteration。"""
        if self._idx >= len(self._values):
            raise StopAsyncIteration
        value = self._values[self._idx]
        self._idx += 1
        return value


def _build_run() -> SimpleNamespace:
    """构造一条可执行 Chat AgentRun 的最小持久字段快照。"""
    return SimpleNamespace(
        id="run-1",
        status="pending",
        request_id="req-1",
        input_payload={"model_spec": "provider:model"},
        input_message_id=10,
        run_type="chat",
        agent_slug="ChatbotAgent",
        uid="user-1",
        conversation_id=7,
        conversation_thread_id="thread-1",
        runtime_scope_id="thread-1",
        runtime_cleanup_pending=False,
        created_by_run_id=None,
        subagent_thread_relation_id=None,
    )


@pytest.mark.asyncio
async def test_validate_run_workdir_binding_rejects_top_level_foreign_runtime_scope(
    monkeypatch: pytest.MonkeyPatch,
):
    """非 subagent Run 的 runtime_scope_id 偏离对话线程时绑定校验拒绝执行。"""
    run = _build_run()
    run.runtime_scope_id = "other-thread"

    @asynccontextmanager
    async def fake_session():
        """提供空异步数据库会话上下文。"""
        yield object()

    async def fake_resolve(**_kwargs):
        """返回仅含对话 id 的授权 workdir 绑定。"""
        return SimpleNamespace(conversation_id=run.conversation_id)

    monkeypatch.setattr(run_worker.pg_manager, "get_async_session_context", fake_session)
    monkeypatch.setattr(run_worker, "resolve_authorized_workdir", fake_resolve)

    with pytest.raises(run_worker.NonRetryableRunError, match="Chat AgentRun"):
        await run_worker._validate_run_workdir_binding(run)


@pytest.mark.asyncio
async def test_validate_run_workdir_binding_requires_subagent_creator_tree(
    monkeypatch: pytest.MonkeyPatch,
):
    """subagent 绑定需验证创建者执行树、runtime scope 与 Project 一致，否则拒绝。"""
    run = _build_run()
    run.run_type = "subagent"
    run.conversation_thread_id = "child-thread"
    run.runtime_scope_id = "root-thread"
    run.created_by_run_id = "creator-run"
    run.subagent_thread_relation_id = 3
    creator = SimpleNamespace(
        id="creator-run",
        run_type="chat",
        conversation_thread_id="root-thread",
        runtime_scope_id="root-thread",
        conversation_id=2,
        created_by_run_id=None,
        subagent_thread_relation_id=None,
    )

    @asynccontextmanager
    async def fake_session():
        """提供空异步数据库会话上下文。"""
        yield object()

    async def fake_resolve(**kwargs):
        """按子线程或根线程返回对应对话绑定，供一致性检查。"""
        if kwargs["thread_id"] == "child-thread":
            return SimpleNamespace(
                conversation_id=run.conversation_id,
                workdir_path="projects/shared",
                project_id="project-1",
            )
        assert kwargs["thread_id"] == "root-thread"
        return SimpleNamespace(
            conversation_id=creator.conversation_id,
            workdir_path="projects/shared",
            project_id="project-1",
        )

    class RunRepo:
        """按创建者与子 Run 返回预置执行对并断言查询参数。"""
        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def get_subagent_run_with_creator(self, **kwargs):
            """断言查询三元组并返回创建者与子 Run。"""
            assert kwargs == {
                "uid": "user-1",
                "created_by_run_id": "creator-run",
                "run_id": "run-1",
            }
            return creator, run

    monkeypatch.setattr(run_worker.pg_manager, "get_async_session_context", fake_session)
    monkeypatch.setattr(run_worker, "resolve_authorized_workdir", fake_resolve)
    monkeypatch.setattr(run_worker, "AgentRunRepository", RunRepo)

    binding = await run_worker._validate_run_workdir_binding(run)
    assert binding.conversation_id == run.conversation_id

    original_resolve = fake_resolve

    async def resolve_different_project(**kwargs):
        """在子线程绑定上注入不同 project_id 以验证拒绝路径。"""
        binding = await original_resolve(**kwargs)
        if kwargs["thread_id"] == "child-thread":
            binding.project_id = "project-2"
        return binding

    monkeypatch.setattr(run_worker, "resolve_authorized_workdir", resolve_different_project)
    with pytest.raises(run_worker.NonRetryableRunError, match="SubAgent Run"):
        await run_worker._validate_run_workdir_binding(run)

    monkeypatch.setattr(run_worker, "resolve_authorized_workdir", fake_resolve)
    creator.runtime_scope_id = "corrupted-root"
    with pytest.raises(run_worker.NonRetryableRunError, match="SubAgent Run"):
        await run_worker._validate_run_workdir_binding(run)


@pytest.mark.asyncio
async def test_cancelling_subagent_preserves_shared_runtime(monkeypatch: pytest.MonkeyPatch):
    """取消 subagent 时不释放共享 runtime，仅完成终态转换与事件发布。"""
    run = _build_run()
    run.run_type = "subagent"
    release_runtime = AsyncMock()

    async def fake_noop(*args, **kwargs):
        """异步空操作替身。"""
        del args, kwargs
        return None

    async def fake_tree_finished(*args, **kwargs):
        """模拟执行树后代已处理完毕。"""
        del args, kwargs
        return True

    async def fake_mark_terminal(*args, **kwargs):
        """返回 cancelled 且发生转换的终态结果。"""
        del args, kwargs
        return run_worker.TerminalTransition(status="cancelled", changed=True)

    monkeypatch.setattr(run_worker, "_flush_writer_best_effort", fake_noop)
    monkeypatch.setattr(run_worker, "_finish_execution_tree_children", fake_tree_finished)
    monkeypatch.setattr(run_worker, "_release_runtime_before_terminal_event", release_runtime)
    monkeypatch.setattr(run_worker, "mark_run_terminal", fake_mark_terminal)
    monkeypatch.setattr(run_worker, "_append_run_event_best_effort", fake_noop)
    monkeypatch.setattr(run_worker, "_append_end_event", fake_noop)

    transition = await run_worker._finish_user_cancel(
        run_id=run.id,
        request_id=run.request_id,
        thread_id=run.conversation_thread_id,
        current_user=None,
        worker_id="worker-1",
        writer=SimpleNamespace(),
        run=run,
    )

    assert transition == run_worker.TerminalTransition(status="cancelled", changed=True)
    release_runtime.assert_not_awaited()


def _patch_common(monkeypatch: pytest.MonkeyPatch, run_obj: SimpleNamespace):
    """为 process_agent_run 测试注入最小可用的会话、加载与执行替身。"""
    @asynccontextmanager
    async def fake_session_ctx():
        """提供带 commit mock 的异步会话上下文。"""
        yield SimpleNamespace(commit=AsyncMock())

    async def fake_noop(*args, **kwargs):
        """异步空操作替身。"""
        del args, kwargs
        return None

    async def fake_cleanup(*args, **kwargs):
        """模拟 runtime 空闲释放成功。"""
        del args, kwargs
        return True

    async def fake_mark_run_running(*args, **kwargs):
        """模拟成功取得 Run lease。"""
        del args, kwargs
        return True

    async def fake_get_run(run_id: str):
        """返回测试预置的 Run 对象。"""
        del run_id
        return run_obj

    async def fake_load_user(uid: str):
        """返回固定的未删除用户。"""
        del uid
        return SimpleNamespace(id=1, uid="user-1")

    async def fake_load_input_message(message_id: int | None):
        """断言输入消息 id 并返回预置消息。"""
        assert message_id == 10
        return SimpleNamespace(content="hello", image_content=None, extra_metadata={})

    async def fake_get_agent_state_view(**kwargs):
        """返回空的 agent_state 视图。"""
        del kwargs
        return {"agent_state": None}

    async def fake_not_cancelled(self):
        """模拟 RunContext 当前未取消。"""
        del self
        return False

    async def fake_tree_finished(*args, **kwargs):
        """模拟执行树后代终结成功。"""
        del args, kwargs
        return True

    monkeypatch.setattr(run_worker.pg_manager, "get_async_session_context", fake_session_ctx)
    monkeypatch.setattr(run_worker, "_get_run", fake_get_run)
    monkeypatch.setattr(run_worker, "_load_user", fake_load_user)
    monkeypatch.setattr(run_worker, "_load_input_message", fake_load_input_message)
    monkeypatch.setattr(run_worker, "get_agent_state_view", fake_get_agent_state_view)
    monkeypatch.setattr(run_worker, "mark_run_running", fake_mark_run_running)
    monkeypatch.setattr(run_worker, "release_run_lease_for_retry", fake_mark_run_running)
    monkeypatch.setattr(run_worker, "persist_run_manifest", fake_noop)
    monkeypatch.setattr(run_worker, "_record_run_timing_best_effort", fake_noop)
    monkeypatch.setattr(
        run_worker,
        "_validate_run_workdir_binding",
        AsyncMock(
            return_value=SimpleNamespace(
                workdir_path="projects/11111111-1111-4111-8111-111111111111",
                virtual_path="/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111",
            )
        ),
    )
    monkeypatch.setattr(run_worker, "_finish_execution_tree_children", fake_tree_finished)
    monkeypatch.setattr(run_worker, "_release_runtime_if_idle", fake_cleanup)
    monkeypatch.setattr(run_worker, "clear_cancel_signal", fake_noop)
    monkeypatch.setattr(run_worker, "stream_agent_chat", lambda **kwargs: object())
    monkeypatch.setattr(run_worker.RunContext, "start", fake_noop)
    monkeypatch.setattr(run_worker.RunContext, "close", fake_noop)
    monkeypatch.setattr(run_worker.RunContext, "is_cancelled", fake_not_cancelled)
    monkeypatch.setattr(
        run_worker,
        "get_sandbox_provider",
        lambda: SimpleNamespace(release=lambda *_args, **_kwargs: None),
    )


@pytest.mark.asyncio
async def test_process_agent_run_rejects_corrupted_runtime_scope_before_execution(
    monkeypatch: pytest.MonkeyPatch,
):
    """runtime scope 绑定校验失败时 Run 标记 failed/invalid_runtime_scope 且不进入执行流。"""
    run_obj = _build_run()
    run_obj.runtime_scope_id = "other-root-thread"
    _patch_common(monkeypatch, run_obj)
    terminal_calls: list[dict] = []
    stream_called = False

    async def reject_binding(_run):
        """模拟绑定校验发现 scope 不一致并抛不可重试错误。"""
        raise run_worker.NonRetryableRunError("AgentRun 的 runtime scope 与 Project Workdir 绑定不一致")

    async def fake_mark_terminal(run_id: str, status: str, *args, **kwargs):
        """记录终态调用并返回 changed 转换。"""
        terminal_calls.append({"run_id": run_id, "status": status, "args": args, **kwargs})
        return run_worker.TerminalTransition(status=status, changed=True)

    def fake_stream_agent_chat(**_kwargs):
        """记录执行流被调用（不应发生）。"""
        nonlocal stream_called
        stream_called = True
        return _BytesAsyncIter([])

    monkeypatch.setattr(run_worker, "_validate_run_workdir_binding", reject_binding)
    monkeypatch.setattr(run_worker, "mark_run_terminal", fake_mark_terminal)
    monkeypatch.setattr(run_worker, "stream_agent_chat", fake_stream_agent_chat)

    await run_worker.process_agent_run({"job_try": 1}, run_obj.id)

    assert stream_called is False
    assert terminal_calls[0]["status"] == "failed"
    assert terminal_calls[0]["args"][0] == "invalid_runtime_scope"


@pytest.mark.asyncio
async def test_process_agent_run_restores_invocation_meta(monkeypatch: pytest.MonkeyPatch):
    """从输入消息恢复 agent_invocation_meta 到执行元数据与 metadata 事件，同时剔除遗留字段。"""
    run_obj = _build_run()
    _patch_common(monkeypatch, run_obj)

    captured: dict[str, object] = {}
    events: list[dict] = []
    terminal_statuses: list[str] = []

    async def fake_load_input_message(message_id: int | None):
        """返回含 agent_call 来源、调用元数据与遗留字段的输入消息。"""
        assert message_id == 10
        return SimpleNamespace(
            content="hello",
            image_content=None,
            extra_metadata={
                "source": "agent_call",
                "agent_invocation_meta": {"trace_id": "trace-1"},
                "evaluation": {"dataset_name": "legacy-top-level"},
                "custom_variables": {"system_prompt": "legacy"},
            },
        )

    async def fake_append_event(run_id: str, event_type: str, payload: dict, **kwargs):
        """记录发布的事件类型与 payload。"""
        del kwargs
        events.append({"run_id": run_id, "event_type": event_type, "payload": payload})

    async def fake_mark_terminal(run_id: str, status: str, **kwargs):
        """记录终态状态并返回 changed 转换。"""
        del run_id, kwargs
        terminal_statuses.append(status)
        return run_worker.TerminalTransition(status=status, changed=True)

    def fake_stream_agent_chat(**kwargs):
        """捕获流参数并返回 finished 事件。"""
        captured.update(kwargs)
        return _BytesAsyncIter([b'{"status":"finished","request_id":"req-1","thread_id":"thread-1"}\n'])

    monkeypatch.setattr(run_worker, "_load_input_message", fake_load_input_message)
    monkeypatch.setattr(run_worker, "append_run_event", fake_append_event)
    monkeypatch.setattr(run_worker, "mark_run_terminal", fake_mark_terminal)
    monkeypatch.setattr(run_worker, "stream_agent_chat", fake_stream_agent_chat)

    await run_worker.process_agent_run({"job_try": 1}, "run-1")

    meta = captured["meta"]
    assert meta["source"] == "agent_call"
    assert meta["agent_invocation_meta"] == {"trace_id": "trace-1"}
    assert "evaluation" not in meta
    assert "custom_variables" not in meta
    metadata_event = next(event for event in events if event["event_type"] == "metadata")
    assert metadata_event["payload"]["agent_invocation_meta"] == {"trace_id": "trace-1"}
    assert "evaluation" not in metadata_event["payload"]
    assert "custom_variables" not in metadata_event["payload"]
    assert terminal_statuses == ["completed"]


@pytest.mark.asyncio
async def test_terminal_event_is_published_after_runtime_cleanup(monkeypatch: pytest.MonkeyPatch):
    """客户端看到 end 时，旧 runtime 必须已经释放，避免实时文件请求撞上删除。"""
    run_obj = _build_run()
    _patch_common(monkeypatch, run_obj)
    lifecycle: list[str] = []

    async def fake_append_event(run_id: str, event_type: str, payload: dict, **kwargs):
        """记录 end 事件发布时机。"""
        del run_id, payload, kwargs
        if event_type == "end":
            lifecycle.append("end")

    async def fake_release_runtime(run):
        """记录 runtime 释放时机并返回成功。"""
        assert run is run_obj
        lifecycle.append("release")
        return True

    def fake_stream_agent_chat(**kwargs):
        """返回带 terminal_committed 的 finished 事件。"""
        del kwargs
        return _BytesAsyncIter([b'{"status":"finished","thread_id":"thread-1","terminal_committed":true}\n'])

    monkeypatch.setattr(run_worker, "append_run_event", fake_append_event)
    monkeypatch.setattr(run_worker, "_release_runtime_if_idle", fake_release_runtime)
    monkeypatch.setattr(run_worker, "stream_agent_chat", fake_stream_agent_chat)

    await run_worker.process_agent_run({"job_try": 1}, "run-1")

    assert lifecycle[:2] == ["release", "end"]


@pytest.mark.asyncio
async def test_terminal_cleanup_failure_keeps_end_event_unpublished(monkeypatch: pytest.MonkeyPatch):
    """cleanup 失败必须保留 durable fence，不能先向客户端宣告 execution tree 已结束。"""
    run_obj = _build_run()
    _patch_common(monkeypatch, run_obj)
    end_event = AsyncMock()

    async def fail_cleanup(_run):
        """模拟 runtime cleanup 失败。"""
        raise RuntimeError("provisioner delete failed")

    monkeypatch.setattr(run_worker, "_release_runtime_if_idle", fail_cleanup)
    monkeypatch.setattr(run_worker, "_append_end_event", end_event)
    monkeypatch.setattr(
        run_worker,
        "stream_agent_chat",
        lambda **_kwargs: _BytesAsyncIter(
            [b'{"status":"finished","thread_id":"thread-1","terminal_committed":true}\n']
        ),
    )

    with pytest.raises(run_worker.RuntimeCleanupPendingError):
        await run_worker.process_agent_run({"job_try": 1}, "run-1")

    end_event.assert_not_awaited()


@pytest.mark.asyncio
async def test_cleanup_reconciler_reenqueues_pending_retry_without_worker_restart(
    monkeypatch: pytest.MonkeyPatch,
):
    """ARQ 尝试耗尽后，周期 cleanup 成功必须重新投递同一个 pending Run。"""
    run_obj = _build_run()
    run_obj.status = "pending"
    run_obj.runtime_cleanup_pending = True

    @asynccontextmanager
    async def fake_session_ctx():
        """提供空异步数据库会话上下文。"""
        yield object()

    class Repo:
        """返回待清理 Run 的 AgentRunRepository 替身。"""
        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def list_pending_runtime_cleanups(self):
            """返回预置待清理 Run 列表。"""
            return [run_obj]

    cleanup = AsyncMock(return_value=True)
    dispatch = AsyncMock(return_value=run_obj.id)
    append_end = AsyncMock()
    monkeypatch.setattr(run_worker.pg_manager, "get_async_session_context", fake_session_ctx)
    monkeypatch.setattr(run_worker, "AgentRunRepository", Repo)
    monkeypatch.setattr(run_worker, "_release_runtime_if_idle", cleanup)
    monkeypatch.setattr(run_worker, "dispatch_next_request", dispatch)
    monkeypatch.setattr(run_worker, "_append_end_event", append_end)

    cleaned = await run_worker.reconcile_pending_runtime_cleanups()

    assert cleaned == [run_obj.id]
    dispatch.assert_awaited_once_with(
        uid=run_obj.uid,
        agent_slug=run_obj.agent_slug,
        thread_id=run_obj.conversation_thread_id,
    )
    append_end.assert_not_awaited()


@pytest.mark.asyncio
async def test_process_agent_run_persists_usage_from_canonical_state(
    monkeypatch: pytest.MonkeyPatch,
):
    """仅采纳属于当前 Run 的规范 state 用量快照写入终态，忽略子线程、其他 Run 与终态 chunk 中的用量。"""
    run_obj = _build_run()
    _patch_common(monkeypatch, run_obj)
    terminal_calls: list[dict] = []

    async def fake_append_event(*args, **kwargs):
        """忽略事件发布。"""
        del args, kwargs

    async def fake_mark_terminal(run_id: str, status: str, **kwargs):
        """记录终态状态与 token_usage 参数。"""
        terminal_calls.append({"run_id": run_id, "status": status, **kwargs})
        return run_worker.TerminalTransition(status=status, changed=True)

    async def fake_get_agent_state_view(**kwargs):
        """断言查询线程与用户并返回当前 Run 的规范用量快照。"""
        assert kwargs["thread_id"] == "thread-1"
        assert kwargs["current_user"].uid == "user-1"
        return {
            "agent_state": {
                "token_usage": {
                    "current_run_id": "run-1",
                    "run": {
                        "schema_version": 2,
                        "models": {"provider:model": {}},
                        "total": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
                    },
                }
            }
        }

    def fake_stream_agent_chat(**kwargs):
        """返回多条 agent_state 与 finished chunk，用于筛选归属本 Run 的用量。"""
        del kwargs
        return _BytesAsyncIter(
            [
                (
                    b'{"status":"agent_state","thread_id":"thread-1","agent_state":{"token_usage":'
                    b'{"current_run_id":"run-1","run":{"schema_version":2,"models":{"provider:model":{}},'
                    b'"total":{"input_tokens":10,"output_tokens":2,"total_tokens":12}}}}}\n'
                ),
                (
                    b'{"status":"agent_state","thread_id":"child-thread","agent_state":{"token_usage":'
                    b'{"current_run_id":"run-1","run":{"schema_version":2,"models":{"child:model":{}},'
                    b'"total":{"input_tokens":999,"output_tokens":1,"total_tokens":1000}}}}}\n'
                ),
                (
                    b'{"status":"agent_state","thread_id":"thread-1","agent_state":{"token_usage":'
                    b'{"current_run_id":"other-run","run":{"schema_version":2,"models":{"other:model":{}},'
                    b'"total":{"input_tokens":500,"output_tokens":5,"total_tokens":505}}}}}\n'
                ),
                (
                    b'{"status":"finished","request_id":"req-1","thread_id":"thread-1",'
                    b'"token_usage":{"schema_version":2,"models":{"terminal:model":{}},'
                    b'"total":{"input_tokens":700,"output_tokens":7,"total_tokens":707}}}\n'
                ),
            ]
        )

    monkeypatch.setattr(run_worker, "append_run_event", fake_append_event)
    monkeypatch.setattr(run_worker, "mark_run_terminal", fake_mark_terminal)
    monkeypatch.setattr(run_worker, "get_agent_state_view", fake_get_agent_state_view)
    monkeypatch.setattr(run_worker, "stream_agent_chat", fake_stream_agent_chat)

    await run_worker.process_agent_run({"job_try": 1}, "run-1")

    assert terminal_calls[0]["status"] == "completed"
    assert terminal_calls[0]["token_usage"] == {
        "schema_version": 2,
        "models": {"provider:model": {}},
        "total": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
    }


@pytest.mark.asyncio
async def test_read_run_token_usage_from_state_rejects_other_run(monkeypatch: pytest.MonkeyPatch):
    """state 中的 token_usage 属于其他 Run 时读取返回 None。"""
    @asynccontextmanager
    async def fake_session_ctx():
        """提供空异步数据库会话上下文。"""
        yield object()

    async def fake_get_agent_state_view(**kwargs):
        """返回标记为 old-run 的用量状态。"""
        del kwargs
        return {
            "agent_state": {
                "token_usage": {
                    "current_run_id": "old-run",
                    "run": {"schema_version": 2, "models": {}, "total": {"total_tokens": 99}},
                }
            }
        }

    monkeypatch.setattr(run_worker.pg_manager, "get_async_session_context", fake_session_ctx)
    monkeypatch.setattr(run_worker, "get_agent_state_view", fake_get_agent_state_view)

    usage = await run_worker._read_run_token_usage_from_state(
        run_id="run-1",
        thread_id="thread-1",
        current_user=SimpleNamespace(uid="user-1"),
    )

    assert usage is None


@pytest.mark.asyncio
async def test_finish_run_marks_usage_unavailable_when_state_read_fails(monkeypatch: pytest.MonkeyPatch):
    """state 用量读取失败时终态记录 available=False 而非阻断完成。"""
    terminal_calls: list[dict] = []

    async def fake_read_usage(**kwargs):
        """模拟用量读取失败返回 None。"""
        del kwargs
        return None

    async def fake_mark_terminal(run_id: str, status: str, **kwargs):
        """记录终态参数。"""
        terminal_calls.append({"run_id": run_id, "status": status, **kwargs})
        return run_worker.TerminalTransition(status=status, changed=True)

    async def fake_append_end_event(*args, **kwargs):
        """忽略 end 事件发布。"""
        del args, kwargs

    async def fake_get_run(_run_id: str):
        """模拟 Run 查询不到。"""
        return None

    monkeypatch.setattr(run_worker, "_read_run_token_usage_from_state", fake_read_usage)
    monkeypatch.setattr(run_worker, "_get_run", fake_get_run)
    monkeypatch.setattr(run_worker, "mark_run_terminal", fake_mark_terminal)
    monkeypatch.setattr(run_worker, "_append_end_event", fake_append_end_event)

    await run_worker._finish_run(
        "run-1",
        "completed",
        thread_id="thread-1",
        chunk={"status": "finished"},
        current_user=SimpleNamespace(uid="user-1"),
        worker_id="worker-1:attempt-1",
    )

    assert terminal_calls[0]["token_usage"] == {"available": False}


@pytest.mark.asyncio
async def test_process_agent_run_publishes_interrupt_after_final_state(monkeypatch: pytest.MonkeyPatch):
    """审批中断必须在最终状态落流后结束，避免前端过早刷新历史。"""
    run_obj = _build_run()
    _patch_common(monkeypatch, run_obj)

    events: list[dict] = []
    terminal_statuses: list[str] = []
    lifecycle: list[str] = []

    async def fake_append_event(run_id: str, event_type: str, payload: dict, **kwargs):
        """记录事件顺序并在 interrupt/end 时标记生命周期。"""
        del run_id, kwargs
        events.append({"event_type": event_type, "payload": payload})
        if event_type in {"interrupt", "end"}:
            lifecycle.append(event_type)

    async def fake_release_runtime(run):
        """记录 runtime 释放时机并返回成功。"""
        assert run is run_obj
        lifecycle.append("release")
        return True

    async def fake_mark_terminal(run_id: str, status: str, **kwargs):
        """返回 interrupted 且未发生转换（由 chat 已提交）。"""
        del run_id, kwargs
        terminal_statuses.append(status)
        # chat_service 已在 Message/revision 的 owning transaction 内提交 interrupted。
        return run_worker.TerminalTransition(status=status, changed=False)

    def fake_stream_agent_chat(**kwargs):
        """返回待审批中断与 agent_state 事件流。"""
        del kwargs
        return _BytesAsyncIter(
            [
                (
                    b'{"status":"human_approval_required","thread_id":"thread-1","approval":'
                    b'{"action_requests":[{"name":"execute","args":{"command":"python app.py"}}],'
                    b'"review_configs":[{"action_name":"execute",'
                    b'"allowed_decisions":["approve","reject"]}]}}\n'
                ),
                b'{"status":"agent_state","thread_id":"thread-1","agent_state":{"artifacts":["/home/gem/user-data/outputs/app.py"]}}\n',
            ]
        )

    monkeypatch.setattr(run_worker, "append_run_event", fake_append_event)
    monkeypatch.setattr(run_worker, "mark_run_terminal", fake_mark_terminal)
    monkeypatch.setattr(run_worker, "_release_runtime_if_idle", fake_release_runtime)
    monkeypatch.setattr(run_worker, "stream_agent_chat", fake_stream_agent_chat)

    await run_worker.process_agent_run({"job_try": 1}, "run-1")

    assert [event["event_type"] for event in events] == ["metadata", "custom", "interrupt", "end"]
    assert terminal_statuses == ["interrupted"]
    assert lifecycle == ["release", "interrupt", "end"]


@pytest.mark.asyncio
async def test_committed_interrupt_cleanup_failure_keeps_terminal_events_unpublished(
    monkeypatch: pytest.MonkeyPatch,
):
    """Chat 已提交 interrupted 时，runtime cleanup 失败仍不能发布 interrupt/end。"""
    run_obj = _build_run()
    _patch_common(monkeypatch, run_obj)
    events: list[str] = []

    async def fake_append_event(run_id: str, event_type: str, payload: dict, **kwargs):
        """记录事件类型。"""
        del run_id, payload, kwargs
        events.append(event_type)

    async def fake_mark_terminal(run_id: str, status: str, **kwargs):
        """返回 interrupted 且未发生转换。"""
        del run_id, kwargs
        return run_worker.TerminalTransition(status=status, changed=False)

    async def fail_cleanup(_run):
        """模拟 runtime cleanup 失败。"""
        raise RuntimeError("provisioner delete failed")

    monkeypatch.setattr(run_worker, "append_run_event", fake_append_event)
    monkeypatch.setattr(run_worker, "mark_run_terminal", fake_mark_terminal)
    monkeypatch.setattr(run_worker, "_release_runtime_if_idle", fail_cleanup)
    monkeypatch.setattr(
        run_worker,
        "stream_agent_chat",
        lambda **_kwargs: _BytesAsyncIter(
            [b'{"status":"interrupted","thread_id":"thread-1","message":"input required","terminal_committed":true}\n']
        ),
    )

    with pytest.raises(run_worker.RuntimeCleanupPendingError):
        await run_worker.process_agent_run({"job_try": 1}, "run-1")

    assert events == ["metadata"]


@pytest.mark.asyncio
async def test_process_agent_run_non_retryable_error_marks_failed(monkeypatch: pytest.MonkeyPatch):
    """消费流抛出非可重试异常时发布 error 事件并将 Run 标记 failed。"""
    run_obj = _build_run()
    _patch_common(monkeypatch, run_obj)

    terminal_statuses: list[str] = []
    events: list[str] = []

    async def fake_append_event(run_id: str, event_type: str, payload: dict, **kwargs):
        """记录事件类型。"""
        del run_id, payload, kwargs
        events.append(event_type)

    async def fake_mark_terminal(run_id: str, status: str, **kwargs):
        """记录终态状态并返回 changed 转换。"""
        del run_id, kwargs
        terminal_statuses.append(status)
        return run_worker.TerminalTransition(status=status, changed=True)

    monkeypatch.setattr(run_worker, "append_run_event", fake_append_event)
    monkeypatch.setattr(run_worker, "mark_run_terminal", fake_mark_terminal)
    monkeypatch.setattr(
        run_worker,
        "_consume_stream_with_cancel",
        lambda stream, run_ctx: _RaisingAsyncIter(RuntimeError("boom")),
    )

    await run_worker.process_agent_run({"job_try": 1}, "run-1")

    assert "error" in events
    assert terminal_statuses == ["failed"]


@pytest.mark.asyncio
async def test_preflight_failure_after_lease_closes_context_and_writes_owned_terminal(
    monkeypatch: pytest.MonkeyPatch,
):
    """取得 lease 后预检失败也关闭 RunContext 并以本 owner token 写 failed 终态。"""
    run_obj = _build_run()
    _patch_common(monkeypatch, run_obj)
    closed: list[str] = []
    terminal_calls: list[dict] = []

    async def fail_input_load(_message_id):
        """模拟输入消息加载失败。"""
        raise RuntimeError("preflight failed")

    async def fake_close(context):
        """记录关闭的 worker_id。"""
        closed.append(context.worker_id)

    async def fake_mark_terminal(run_id: str, status: str, **kwargs):
        """记录终态参数并返回 changed 转换。"""
        terminal_calls.append({"run_id": run_id, "status": status, **kwargs})
        return run_worker.TerminalTransition(status=status, changed=True)

    monkeypatch.setattr(run_worker, "_load_input_message", fail_input_load)
    monkeypatch.setattr(run_worker, "mark_run_terminal", fake_mark_terminal)
    monkeypatch.setattr(run_worker.RunContext, "close", fake_close)

    await run_worker.process_agent_run({"worker_id": "worker-preflight", "job_try": 1}, "run-1")

    assert terminal_calls[0]["status"] == "failed"
    assert terminal_calls[0]["error_type"] == "worker_error"
    assert terminal_calls[0]["worker_id"].startswith("worker-preflight:")
    assert closed == [terminal_calls[0]["worker_id"]]


@pytest.mark.asyncio
async def test_redis_event_failure_cannot_block_owned_completed_terminal(monkeypatch: pytest.MonkeyPatch):
    """Redis 事件发布失败不阻断本 owner 完成终态写入与上下文关闭。"""
    run_obj = _build_run()
    _patch_common(monkeypatch, run_obj)
    terminal_calls: list[dict] = []
    closed: list[str] = []

    async def fail_event(*args, **kwargs):
        """模拟 Redis 事件写入失败。"""
        del args, kwargs
        raise ConnectionError("redis unavailable")

    async def fake_mark_terminal(run_id: str, status: str, **kwargs):
        """记录终态状态与 worker_id。"""
        terminal_calls.append({"run_id": run_id, "status": status, **kwargs})
        return run_worker.TerminalTransition(status=status, changed=True)

    async def fake_close(context):
        """记录关闭的 worker_id。"""
        closed.append(context.worker_id)

    def fake_stream_agent_chat(**kwargs):
        """返回 finished 事件流。"""
        del kwargs
        return _BytesAsyncIter([b'{"status":"finished","thread_id":"thread-1"}\n'])

    monkeypatch.setattr(run_worker, "append_run_event", fail_event)
    monkeypatch.setattr(run_worker, "mark_run_terminal", fake_mark_terminal)
    monkeypatch.setattr(run_worker, "release_run_lease_for_retry", AsyncMock(side_effect=AssertionError("no retry")))
    monkeypatch.setattr(run_worker.RunContext, "close", fake_close)
    monkeypatch.setattr(run_worker, "stream_agent_chat", fake_stream_agent_chat)

    await run_worker.process_agent_run({"worker_id": "worker-events", "job_try": 1}, "run-1")

    assert [call["status"] for call in terminal_calls] == ["completed"]
    assert terminal_calls[0]["worker_id"].startswith("worker-events:")
    assert closed == [terminal_calls[0]["worker_id"]]


@pytest.mark.asyncio
async def test_durable_cancel_without_redis_signal_never_enters_agent_stream(monkeypatch: pytest.MonkeyPatch):
    """PostgreSQL 已持久取消时即使无 Redis 信号也不进入执行流，直接收敛为 cancelled 并清理 runtime。"""
    run_obj = _build_run()
    run_obj.status = "cancel_requested"
    _patch_common(monkeypatch, run_obj)
    terminal_calls: list[dict] = []
    lifecycle: list[str] = []

    async def fake_mark_terminal(run_id: str, status: str, **kwargs):
        """更新 Run 状态、记录调用顺序并返回 changed 转换。"""
        lifecycle.append("terminal")
        terminal_calls.append({"run_id": run_id, "status": status, **kwargs})
        run_obj.status = status
        return run_worker.TerminalTransition(status=status, changed=True)

    def forbidden_stream(**kwargs):
        """断言已持久取消的 Run 不得进入执行流。"""
        del kwargs
        raise AssertionError("durably cancelled run must not execute")

    monkeypatch.setattr(run_worker, "mark_run_terminal", fake_mark_terminal)
    monkeypatch.setattr(run_worker, "stream_agent_chat", forbidden_stream)

    async def fake_release_sandbox(_run):
        """记录 runtime 释放顺序并返回成功。"""
        lifecycle.append("release")
        return True

    monkeypatch.setattr(run_worker, "_release_runtime_if_idle", fake_release_sandbox)

    await run_worker.process_agent_run({"worker_id": "worker-cancel", "job_try": 1}, "run-1")

    assert [call["status"] for call in terminal_calls] == ["cancelled"]
    assert terminal_calls[0]["worker_id"].startswith("worker-cancel:")
    assert lifecycle == ["terminal", "release"]


@pytest.mark.asyncio
async def test_infrastructure_cancel_releases_pending_and_propagates(monkeypatch: pytest.MonkeyPatch):
    """基础设施取消释放 Run lease、关闭上下文并继续传播 CancelledError。"""
    run_obj = _build_run()
    _patch_common(monkeypatch, run_obj)
    released: list[tuple[str, str]] = []
    closed: list[str] = []

    async def release(run_id: str, worker_id: str) -> bool:
        """记录释放的 run_id 与 owner token 并返回成功。"""
        released.append((run_id, worker_id))
        return True

    async def fake_close(context):
        """记录关闭的 worker_id。"""
        closed.append(context.worker_id)

    monkeypatch.setattr(run_worker, "append_run_event", AsyncMock())
    monkeypatch.setattr(run_worker, "mark_run_terminal", AsyncMock(side_effect=AssertionError("not user cancel")))
    monkeypatch.setattr(run_worker, "release_run_lease_for_retry", release)
    monkeypatch.setattr(run_worker.RunContext, "close", fake_close)
    monkeypatch.setattr(
        run_worker,
        "_consume_stream_with_cancel",
        lambda stream, context: _RaisingAsyncIter(asyncio.CancelledError("worker shutdown")),
    )

    with pytest.raises(asyncio.CancelledError, match="worker shutdown"):
        await run_worker.process_agent_run({"worker_id": "worker-shutdown", "job_try": 1}, "run-1")

    assert len(released) == 1
    assert released[0][0] == "run-1"
    assert released[0][1].startswith("worker-shutdown:")
    assert closed == [released[0][1]]


@pytest.mark.asyncio
async def test_release_failure_does_not_mask_infrastructure_cancel(monkeypatch: pytest.MonkeyPatch):
    """基础设施取消时 lease 释放失败也不能吞掉原始 CancelledError。"""
    run_obj = _build_run()
    _patch_common(monkeypatch, run_obj)

    async def fail_release(_run_id: str, _worker_id: str) -> bool:
        """模拟 lease 释放因数据库不可用失败。"""
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(run_worker, "append_run_event", AsyncMock())
    monkeypatch.setattr(run_worker, "release_run_lease_for_retry", fail_release)
    monkeypatch.setattr(
        run_worker,
        "_consume_stream_with_cancel",
        lambda stream, context: _RaisingAsyncIter(asyncio.CancelledError("worker shutdown")),
    )

    with pytest.raises(asyncio.CancelledError, match="worker shutdown"):
        await run_worker.process_agent_run({"worker_id": "worker-shutdown", "job_try": 1}, "run-1")


@pytest.mark.asyncio
async def test_run_context_stream_checks_only_local_cancel_event(
    monkeypatch: pytest.MonkeyPatch,
):
    """模型事件循环不得把取消检查放大为逐事件 PostgreSQL 查询。"""
    run_context = run_worker.RunContext(run_id="run-1", worker_id="worker-1:attempt-1")
    durable_read = AsyncMock(side_effect=AssertionError("stream check must not query PostgreSQL"))
    monkeypatch.setattr(run_worker, "_is_cancel_requested", durable_read)

    assert await run_context.is_cancelled() is False
    run_context.cancel_event.set()
    assert await run_context.is_cancelled() is True
    durable_read.assert_not_awaited()


@pytest.mark.asyncio
async def test_durable_cancel_watcher_stops_execution_when_postgres_fact_is_unreadable(
    monkeypatch: pytest.MonkeyPatch,
):
    """持久取消事实读取失败时 fail-closed 置位 cancel_event 停止执行。"""
    run_context = run_worker.RunContext(run_id="run-1", worker_id="worker-1:attempt-1")
    monkeypatch.setattr(run_worker, "_is_cancel_requested", AsyncMock(side_effect=RuntimeError("db unavailable")))

    await run_context._watch_durable_cancel()

    assert run_context.cancel_event.is_set()


@pytest.mark.asyncio
async def test_process_agent_run_retryable_error_retries_then_completes(monkeypatch: pytest.MonkeyPatch):
    """可重试错误释放 lease 与 runtime、发布 retryable error 并抛 RetryJob，下一 attempt 正常完成。"""
    run_obj = _build_run()
    _patch_common(monkeypatch, run_obj)

    terminal_statuses: list[str] = []
    events: list[dict] = []
    lifecycle: list[str] = []
    attempts = {"count": 0}

    async def fake_append_event(run_id: str, event_type: str, payload: dict, **kwargs):
        """记录事件类型与 payload。"""
        del run_id, kwargs
        events.append({"event_type": event_type, "payload": payload})

    async def fake_mark_terminal(run_id: str, status: str, **kwargs):
        """记录终态状态并返回 changed 转换。"""
        del run_id, kwargs
        terminal_statuses.append(status)
        return run_worker.TerminalTransition(status=status, changed=True)

    def fake_consume(stream, run_ctx):
        """首次抛 RetryableRunError，后续返回正常 finished 流。"""
        del stream, run_ctx
        attempts["count"] += 1
        if attempts["count"] == 1:
            return _RaisingAsyncIter(run_worker.RetryableRunError("temporary failure"))
        return _BytesAsyncIter([b'{"status":"finished","request_id":"req-1"}\n'])

    monkeypatch.setattr(run_worker, "append_run_event", fake_append_event)
    monkeypatch.setattr(run_worker, "mark_run_terminal", fake_mark_terminal)
    monkeypatch.setattr(run_worker, "_consume_stream_with_cancel", fake_consume)

    async def fake_release_lease(*_args, **_kwargs):
        """记录重试前 lease/后代释放顺序。"""
        lifecycle.append("lease-and-descendants")
        return True

    async def fake_release_runtime(*_args, **_kwargs):
        """记录 runtime 释放顺序。"""
        lifecycle.append("runtime")
        return True

    monkeypatch.setattr(run_worker, "release_run_lease_for_retry", fake_release_lease)
    monkeypatch.setattr(run_worker, "_release_runtime_if_idle", fake_release_runtime)

    with pytest.raises(run_worker.RetryableRunError) as retry:
        await run_worker.process_agent_run({"job_try": 1}, "run-1")

    assert isinstance(retry.value, RetryJob)
    assert terminal_statuses == []
    assert lifecycle == ["lease-and-descendants", "runtime"]
    assert any(
        item["event_type"] == "error" and item["payload"]["chunk"].get("error_type") == "retryable_worker_error"
        for item in events
    )

    await run_worker.process_agent_run({"job_try": 2}, "run-1")
    assert terminal_statuses == ["completed"]


@pytest.mark.asyncio
async def test_finish_run_terminal_loser_does_not_append_end_event(monkeypatch: pytest.MonkeyPatch):
    """终态竞争失败（changed=False）时 _finish_run 不发布 end 事件。"""
    events: list[tuple[str, dict]] = []

    async def fake_mark_terminal(run_id: str, status: str, **kwargs):
        """返回 cancelled 且未发生转换的终态结果。"""
        del run_id, status, kwargs
        return run_worker.TerminalTransition(status="cancelled", changed=False)

    async def fake_append_event(run_id: str, event_type: str, payload: dict, **kwargs):
        """记录被发布的事件。"""
        del run_id, kwargs
        events.append((event_type, payload))

    monkeypatch.setattr(run_worker, "mark_run_terminal", fake_mark_terminal)
    monkeypatch.setattr(run_worker, "append_run_event", fake_append_event)
    monkeypatch.setattr(run_worker, "_get_run", AsyncMock(return_value=None))

    transition = await run_worker._finish_run(
        "run-1",
        "completed",
        thread_id="thread-1",
        chunk={"status": "finished"},
        current_user=SimpleNamespace(uid="user-1"),
        worker_id="worker-1:attempt-1",
    )

    assert transition == run_worker.TerminalTransition(status="cancelled", changed=False)
    assert events == []


@pytest.mark.asyncio
async def test_process_subagent_run_restores_runtime_context(monkeypatch: pytest.MonkeyPatch):
    """subagent Run 从持久字段和 input_payload.runtime 恢复父子线程、runtime scope 与 workdir 上下文。"""
    run_obj = _build_run()
    run_obj.run_type = "subagent"
    run_obj.agent_slug = "worker"
    run_obj.conversation_thread_id = "child-thread"
    run_obj.runtime_scope_id = "parent-thread"
    run_obj.created_by_run_id = "parent-run"
    run_obj.input_payload = {
        "model_spec": "provider:model",
        "runtime": {
            "parent_thread_id": "parent-thread",
        },
    }
    _patch_common(monkeypatch, run_obj)

    captured: dict[str, object] = {}
    terminal_statuses: list[str] = []

    async def fake_append_event(run_id: str, event_type: str, payload: dict, **kwargs):
        """忽略事件发布。"""
        del run_id, event_type, payload, kwargs

    async def fake_mark_terminal(run_id: str, status: str, **kwargs):
        """记录终态状态并返回 changed 转换。"""
        del run_id, kwargs
        terminal_statuses.append(status)
        return run_worker.TerminalTransition(status=status, changed=True)

    def fake_stream_agent_chat(**kwargs):
        """捕获流参数并返回 finished 事件。"""
        captured.update(kwargs)
        return _BytesAsyncIter([b'{"status":"finished","request_id":"req-1","thread_id":"child-thread"}\n'])

    monkeypatch.setattr(run_worker, "append_run_event", fake_append_event)
    monkeypatch.setattr(run_worker, "mark_run_terminal", fake_mark_terminal)
    monkeypatch.setattr(run_worker, "stream_agent_chat", fake_stream_agent_chat)

    await run_worker.process_agent_run({"job_try": 1}, "run-1")

    meta = captured["meta"]
    assert meta["run_type"] == "subagent"
    assert meta["parent_thread_id"] == "parent-thread"
    assert meta["runtime_scope_id"] == "parent-thread"
    assert meta["workdir_relative_path"] == "projects/11111111-1111-4111-8111-111111111111"
    assert captured["agent_slug"] == "worker"
    assert captured["thread_id"] == "child-thread"
    assert captured["input_message"].content == "hello"
    assert captured["input_message"].langchain_message.content == "hello"
    assert "image_content" not in captured
    assert terminal_statuses == ["completed"]


@pytest.mark.asyncio
async def test_process_agent_run_rejects_unknown_run_type(monkeypatch: pytest.MonkeyPatch):
    """不支持的 run_type 直接以 invalid_run_type 标记 failed，不进入 chat 流。"""
    run_obj = _build_run()
    run_obj.run_type = "unknown"
    _patch_common(monkeypatch, run_obj)

    terminal_errors: list[dict] = []

    async def fake_mark_terminal(run_id: str, status: str, error_type=None, error_message=None, **kwargs):
        """记录终态错误类型与消息并返回 changed 转换。"""
        terminal_errors.append(
            {
                "run_id": run_id,
                "status": status,
                "error_type": error_type,
                "error_message": error_message,
            }
        )
        return run_worker.TerminalTransition(status=status, changed=True)

    def fail_stream_agent_chat(**kwargs):
        """断言未知 run_type 不进入执行流。"""
        del kwargs
        raise AssertionError("unknown run_type must not enter chat stream")

    monkeypatch.setattr(run_worker, "mark_run_terminal", fake_mark_terminal)
    monkeypatch.setattr(run_worker, "stream_agent_chat", fail_stream_agent_chat)

    await run_worker.process_agent_run({"job_try": 1}, "run-1")

    assert terminal_errors == [
        {
            "run_id": "run-1",
            "status": "failed",
            "error_type": "invalid_run_type",
            "error_message": "不支持的 run_type: unknown",
        }
    ]


@pytest.mark.asyncio
async def test_process_agent_run_rejects_invalid_raw_input_message(monkeypatch: pytest.MonkeyPatch):
    """无法恢复的 raw_message 以 invalid_input_message 标记 failed 且不进入执行流。"""
    run_obj = _build_run()
    _patch_common(monkeypatch, run_obj)

    terminal_errors: list[dict] = []

    async def fake_load_input_message(message_id: int | None):
        """返回包含非可序列化 raw_message 的输入消息。"""
        assert message_id == 10
        return SimpleNamespace(
            content="hello",
            image_content=None,
            extra_metadata={"raw_message": {"type": "human", "content": object()}},
        )

    async def fake_mark_terminal(run_id: str, status: str, error_type=None, error_message=None, **kwargs):
        """记录终态错误类型与消息并返回 changed 转换。"""
        terminal_errors.append(
            {
                "run_id": run_id,
                "status": status,
                "error_type": error_type,
                "error_message": error_message,
            }
        )
        return run_worker.TerminalTransition(status=status, changed=True)

    def fail_stream_agent_chat(**kwargs):
        """断言非法输入消息不进入执行流。"""
        del kwargs
        raise AssertionError("invalid input message must not enter chat stream")

    monkeypatch.setattr(run_worker, "_load_input_message", fake_load_input_message)
    monkeypatch.setattr(run_worker, "mark_run_terminal", fake_mark_terminal)
    monkeypatch.setattr(run_worker, "stream_agent_chat", fail_stream_agent_chat)

    await run_worker.process_agent_run({"job_try": 1}, "run-1")

    assert terminal_errors == [
        {
            "run_id": "run-1",
            "status": "failed",
            "error_type": "invalid_input_message",
            "error_message": "invalid raw_message for chat input message",
        }
    ]


@pytest.mark.asyncio
async def test_chunked_event_writer_flushes_loading_chunks_by_thread(monkeypatch: pytest.MonkeyPatch):
    """ChunkedEventWriter 按线程分别缓冲 loading chunk，flush 时按线程发布 messages 事件。"""
    events: list[dict] = []

    async def fake_append_run_event(run_id: str, event_type: str, payload: dict, *, thread_id: str | None = None):
        """记录事件参数与 thread_id。"""
        events.append({"run_id": run_id, "event_type": event_type, "payload": payload, "thread_id": thread_id})

    monkeypatch.setattr(run_worker, "append_run_event", fake_append_run_event)

    writer = run_worker.ChunkedEventWriter("run-1", "parent-thread")
    await writer.append({"status": "loading", "response": "parent", "thread_id": "parent-thread"})
    await writer.append({"status": "loading", "response": "child", "thread_id": "child-thread"})
    await writer.flush()

    assert events == [
        {
            "run_id": "run-1",
            "event_type": "messages",
            "payload": {"items": [{"status": "loading", "response": "parent", "thread_id": "parent-thread"}]},
            "thread_id": "parent-thread",
        },
        {
            "run_id": "run-1",
            "event_type": "messages",
            "payload": {"items": [{"status": "loading", "response": "child", "thread_id": "child-thread"}]},
            "thread_id": "child-thread",
        },
    ]


@pytest.mark.asyncio
async def test_chunked_event_writer_flushes_semantic_tool_call_immediately(monkeypatch: pytest.MonkeyPatch):
    """完整 tool_call 语义事件绕过缓冲立即发布对应线程的 messages 事件。"""
    events: list[dict] = []

    async def fake_append_run_event(run_id: str, event_type: str, payload: dict, *, thread_id: str | None = None):
        """记录立即发布的事件参数与 thread_id。"""
        events.append({"run_id": run_id, "event_type": event_type, "payload": payload, "thread_id": thread_id})

    monkeypatch.setattr(run_worker, "append_run_event", fake_append_run_event)

    writer = run_worker.ChunkedEventWriter("run-1", "parent-thread")
    chunk = {
        "status": "loading",
        "response": "",
        "thread_id": "parent-thread",
        "stream_event": {
            "type": "tool_call",
            "message_id": "msg-1",
            "tool_call_id": "call-1",
            "name": "task",
            "args": {"description": "do work"},
            "index": 0,
            "thread_id": "parent-thread",
            "namespace": [],
        },
    }
    await writer.append(chunk)

    assert events == [
        {
            "run_id": "run-1",
            "event_type": "messages",
            "payload": {"items": [chunk]},
            "thread_id": "parent-thread",
        }
    ]


def test_model_output_detection_accepts_text_reasoning_and_tool_calls_only():
    """_contains_model_output 只把非空文本、推理文本或工具调用数据识别为模型输出。"""
    assert run_worker._contains_model_output({"stream_event": {"type": "message_delta", "content": "你"}})
    assert run_worker._contains_model_output({"stream_event": {"type": "message_delta", "reasoning_content": "思考"}})
    assert run_worker._contains_model_output({"stream_event": {"type": "tool_call_delta", "args_delta": "{"}})
    assert not run_worker._contains_model_output({"status": "metadata", "run_id": "run-1"})
    assert not run_worker._contains_model_output({"stream_event": {"type": "message_delta", "content": ""}})
    assert not run_worker._contains_model_output({"stream_event": {"type": "tool_call_delta", "args_delta": ""}})


@pytest.mark.asyncio
async def test_timing_persistence_failure_does_not_fail_agent_execution(monkeypatch: pytest.MonkeyPatch):
    """阶段时间持久化失败只记录告警，不向上抛出影响执行。"""
    class FailingRepository:
        """record_prepared 恒定失败的 AgentRunRepository 替身。"""
        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def record_prepared(self, *_args, **_kwargs):
            """模拟阶段时间写入失败。"""
            raise RuntimeError("timing storage unavailable")

    @asynccontextmanager
    async def fake_session():
        """提供空异步数据库会话上下文。"""
        yield object()

    monkeypatch.setattr(run_worker.pg_manager, "get_async_session_context", fake_session)
    monkeypatch.setattr(run_worker, "AgentRunRepository", FailingRepository)

    await run_worker._record_run_timing_best_effort("run-1", "worker-1:token", "prepared")


def test_run_owner_token_has_stable_worker_prefix_and_unique_attempt_suffix():
    """owner token 以 worker identity 为稳定前缀，并为每次 attempt 生成唯一后缀。"""
    ctx = {"worker_id": "worker-stable"}

    first = run_worker._run_owner_token(ctx)
    second = run_worker._run_owner_token(ctx)

    assert first.startswith("worker-stable:")
    assert second.startswith("worker-stable:")
    assert first != second


@pytest.mark.asyncio
async def test_run_context_stops_when_heartbeat_cannot_renew(monkeypatch: pytest.MonkeyPatch):
    """lease 续租失败且本 attempt 未终态时置 lease_lost 与 cancel_event 停止执行。"""
    renew = AsyncMock(return_value=False)
    monkeypatch.setattr(run_worker, "RUN_HEARTBEAT_SECONDS", 0)
    monkeypatch.setattr(run_worker, "renew_run_lease", renew)
    monkeypatch.setattr(run_worker, "_run_attempt_finished", AsyncMock(return_value=False))
    run_ctx = run_worker.RunContext(run_id="run-1", worker_id="worker-1:attempt-1")

    await run_ctx._heartbeat_lease()

    renew.assert_awaited_once_with("run-1", "worker-1:attempt-1")
    assert run_ctx.lease_lost is True
    assert run_ctx.cancel_event.is_set()


@pytest.mark.asyncio
async def test_run_context_fails_closed_when_terminal_attempt_check_fails(monkeypatch: pytest.MonkeyPatch):
    """无法确认本 attempt 的终态时，继续按丢失 ownership 停止执行。"""
    monkeypatch.setattr(run_worker, "RUN_HEARTBEAT_SECONDS", 0)
    monkeypatch.setattr(run_worker, "renew_run_lease", AsyncMock(return_value=False))
    monkeypatch.setattr(
        run_worker, "_run_attempt_finished", AsyncMock(side_effect=RuntimeError("database unavailable"))
    )
    context = run_worker.RunContext(run_id="run-1", worker_id="worker-1:attempt-1")

    await context._heartbeat_lease()

    assert context.lease_lost and context.cancel_event.is_set()


@pytest.mark.asyncio
async def test_worker_startup_ensures_builtin_mcp_servers(monkeypatch: pytest.MonkeyPatch):
    """worker 启动按序初始化依赖、执行一次性收敛，并把可选内置 MCP 失败隔离后继续运行循环。"""
    calls: list[str] = []

    def fake_initialize():
        """记录 pg_manager 初始化调用。"""
        calls.append("initialize")

    async def fake_require_current_schema():
        """记录 schema 校验调用。"""
        calls.append("require_current_schema")

    async def fake_ensure_builtin_mcp_servers_in_db():
        """记录内置 MCP 初始化调用。"""
        calls.append("ensure_builtin_mcp_servers_in_db")

    @asynccontextmanager
    async def fake_session_ctx():
        """提供带 commit mock 的异步会话上下文。"""
        yield SimpleNamespace(commit=AsyncMock())

    async def fake_init_builtin_skills(session):
        """记录内置技能初始化调用。"""
        del session
        calls.append("init_builtin_skills")

    async def fake_ensure_options_in_db(session):
        """记录系统选项初始化调用。"""
        del session
        calls.append("ensure_options_in_db")

    async def fake_invalidate_option_cache(key):
        """记录选项缓存失效调用。"""
        del key
        calls.append("invalidate_option_cache")

    async def fake_recover_pending_dispatches():
        """记录待派发请求恢复调用。"""
        calls.append("recover_pending_dispatches")

    async def fake_publish_reconciliation_health():
        """记录 AgentRun 收敛健康续租调用。"""
        calls.append("publish_reconciliation_health")

    async def fake_publish_task_reconciliation_health():
        """记录 Task 收敛健康续租调用。"""
        calls.append("publish_task_reconciliation_health")

    async def fake_reconcile_expired_run_leases():
        """记录过期 Run lease 收敛调用并返回空列表。"""
        calls.append("reconcile_expired_run_leases")
        return []

    async def fake_reconcile_pending_runtime_cleanups():
        """记录待清理 runtime 收敛调用并返回空列表。"""
        calls.append("reconcile_pending_runtime_cleanups")
        return []

    async def fake_reconciliation_loop():
        """记录后台 AgentRun 收敛循环启动。"""
        calls.append("reconciliation_loop")

    async def fake_reconcile_and_publish_tasks():
        """记录通用 Task 收敛调用并返回空列表。"""
        calls.append("reconcile_and_publish_tasks")
        return []

    async def fake_task_reconciliation_loop():
        """记录后台 Task 收敛循环启动。"""
        calls.append("task_reconciliation_loop")

    async def fake_recover_scheduled_dispatches():
        """记录定时调度恢复调用。"""
        calls.append("recover_scheduled_dispatches")

    async def fake_claim_and_dispatch_due_jobs():
        """记录到期定时任务领取与派发调用。"""
        calls.append("claim_and_dispatch_due_jobs")

    monkeypatch.setattr(run_worker.pg_manager, "initialize", fake_initialize)
    monkeypatch.setattr(run_worker.pg_manager, "require_current_schema", fake_require_current_schema)
    monkeypatch.setattr(run_worker.pg_manager, "get_async_session_context", fake_session_ctx)
    monkeypatch.setattr(run_worker, "ensure_builtin_mcp_servers_in_db", fake_ensure_builtin_mcp_servers_in_db)
    monkeypatch.setattr(run_worker, "init_builtin_skills", fake_init_builtin_skills)
    monkeypatch.setattr(config_options, "ensure_options_in_db", fake_ensure_options_in_db)
    monkeypatch.setattr(config_options, "invalidate_option_cache", fake_invalidate_option_cache)
    monkeypatch.setattr(run_worker, "recover_pending_dispatches", fake_recover_pending_dispatches)
    monkeypatch.setattr(run_worker, "reconcile_expired_run_leases", fake_reconcile_expired_run_leases)
    monkeypatch.setattr(
        run_worker,
        "reconcile_pending_runtime_cleanups",
        fake_reconcile_pending_runtime_cleanups,
    )
    monkeypatch.setattr(run_worker, "_publish_reconciliation_health", fake_publish_reconciliation_health)
    monkeypatch.setattr(run_worker, "_publish_task_reconciliation_health", fake_publish_task_reconciliation_health)
    monkeypatch.setattr(run_worker, "_reconcile_agent_run_leases_forever", fake_reconciliation_loop)
    monkeypatch.setattr(run_worker, "reconcile_and_publish_tasks", fake_reconcile_and_publish_tasks)
    monkeypatch.setattr(run_worker, "_reconcile_durable_tasks_forever", fake_task_reconciliation_loop)
    monkeypatch.setattr(run_worker, "recover_scheduled_dispatches", fake_recover_scheduled_dispatches)
    monkeypatch.setattr(run_worker, "claim_and_dispatch_due_jobs", fake_claim_and_dispatch_due_jobs)
    options_module = importlib.import_module("copiaclaw.config.options")
    monkeypatch.setattr(options_module, "ensure_options_in_db", fake_ensure_options_in_db)

    ctx = {}
    await run_worker._worker_startup(ctx)
    await ctx[run_worker._RECONCILIATION_TASK_KEY]
    await ctx[run_worker._TASK_RECONCILIATION_TASK_KEY]

    assert calls == [
        "initialize",
        "require_current_schema",
        "ensure_options_in_db",
        "invalidate_option_cache",
        "ensure_builtin_mcp_servers_in_db",
        "init_builtin_skills",
        "reconcile_expired_run_leases",
        "reconcile_pending_runtime_cleanups",
        "recover_pending_dispatches",
        "reconcile_and_publish_tasks",
        "publish_task_reconciliation_health",
        "recover_scheduled_dispatches",
        "claim_and_dispatch_due_jobs",
        "publish_reconciliation_health",
        "reconciliation_loop",
        "task_reconciliation_loop",
    ]
    assert ctx["worker_id"] == run_worker.WORKER_ID


async def test_durable_task_publication_failure_does_not_refresh_health(monkeypatch):
    """durable task 收敛/发布失败时不续租成功健康租约，下一轮继续重试。"""
    sleep_calls = 0
    health_calls = 0

    async def controlled_sleep(_seconds):
        """记录 sleep 次数并在第二轮抛 CancelledError 结束循环。"""
        nonlocal sleep_calls
        sleep_calls += 1
        if sleep_calls > 1:
            raise asyncio.CancelledError

    async def fail_reconciliation():
        """模拟 durable task 发布失败。"""
        raise ConnectionError("arq publication failed")

    async def publish_health():
        """记录健康租约续租调用次数。"""
        nonlocal health_calls
        health_calls += 1

    monkeypatch.setattr(run_worker.asyncio, "sleep", controlled_sleep)
    monkeypatch.setattr(run_worker, "reconcile_and_publish_tasks", fail_reconciliation)
    monkeypatch.setattr(run_worker, "_publish_task_reconciliation_health", publish_health)

    with pytest.raises(asyncio.CancelledError):
        await run_worker._reconcile_durable_tasks_forever()

    assert health_calls == 0


def test_worker_settings_publish_short_ttl_versioned_health_contract():
    """WorkerSettings 暴露环境并发上限、版本化健康 key 与短 TTL 健康检查间隔。"""
    assert run_worker.WorkerSettings.max_jobs == run_worker.worker_max_jobs()
    assert run_worker.WorkerSettings.health_check_key == "copiaclaw:worker:health:agent-run-v1"
    assert 0 < run_worker.WorkerSettings.health_check_interval <= 10


async def test_worker_polls_new_requests_within_interactive_latency_budget():
    """真实 ARQ 配置必须把空闲队列轮询等待限制在 50ms 内。"""
    from arq.worker import create_worker

    worker = create_worker(run_worker.WorkerSettings, handle_signals=False)
    assert 0 < worker.poll_delay_s <= 0.05


def test_worker_settings_max_jobs_uses_environment():
    """ARQ_MAX_JOBS 环境变量决定 worker 并发上限。"""
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("ARQ_MAX_JOBS", "50")

        assert run_worker.worker_max_jobs() == 50


def test_worker_settings_reject_invalid_redis_dsn_instead_of_using_arq_default():
    """导入 worker 配置时遇到非法 Redis DSN 立即失败而非回退 ARQ 默认值。"""
    env = os.environ.copy()
    env["REDIS_URL"] = "http://configured-redis.invalid:6379/0"

    completed = subprocess.run(
        [sys.executable, "-c", "import copiaclaw.services.run_worker"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode != 0
    assert "invalid DSN scheme" in completed.stderr


@pytest.mark.asyncio
async def test_reconciliation_failure_does_not_refresh_success_lease(monkeypatch: pytest.MonkeyPatch):
    """AgentRun 收敛异常时不续租成功健康租约。"""
    calls = {"reconcile": 0, "publish": 0}

    async def no_wait(_seconds: float):
        """跳过循环等待以便测试立即推进。"""
        return None

    async def fail_then_cancel():
        """首次收敛抛异常，第二次抛 CancelledError 结束循环。"""
        calls["reconcile"] += 1
        if calls["reconcile"] == 1:
            raise RuntimeError("database schema mismatch")
        raise asyncio.CancelledError

    async def publish():
        """记录健康租约续租调用次数。"""
        calls["publish"] += 1

    monkeypatch.setattr(run_worker.asyncio, "sleep", no_wait)
    monkeypatch.setattr(run_worker, "reconcile_expired_run_leases", fail_then_cancel)
    monkeypatch.setattr(run_worker, "_publish_reconciliation_health", publish)

    with pytest.raises(asyncio.CancelledError):
        await run_worker._reconcile_agent_run_leases_forever()

    assert calls == {"reconcile": 2, "publish": 0}


@pytest.mark.asyncio
async def test_worker_startup_fails_when_system_options_cannot_initialize(monkeypatch: pytest.MonkeyPatch):
    """启动时系统选项初始化失败直接向上抛出，阻止 worker 就绪。"""

    monkeypatch.setattr(run_worker.pg_manager, "initialize", lambda: None)
    monkeypatch.setattr(run_worker.pg_manager, "require_current_schema", AsyncMock())

    @asynccontextmanager
    async def fake_session_ctx():
        """提供空异步数据库会话上下文。"""
        yield object()

    async def fail_initialize(_session):
        """模拟系统选项加载失败。"""
        raise RuntimeError("config load failed")

    monkeypatch.setattr(run_worker.pg_manager, "get_async_session_context", fake_session_ctx)
    monkeypatch.setattr(config_options, "ensure_options_in_db", fail_initialize)

    with pytest.raises(RuntimeError, match="config load failed"):
        await run_worker._worker_startup({})


@pytest.mark.asyncio
async def test_worker_shutdown_closes_queue_clients_before_postgres(monkeypatch: pytest.MonkeyPatch):
    """worker 关闭先取消后台收敛任务，再依次关闭 Redis 队列客户端与 PostgreSQL。"""
    calls: list[str] = []
    never_finishes = asyncio.Event()
    reconciliation_task = asyncio.create_task(never_finishes.wait())

    async def fake_close_queue_clients():
        """记录队列客户端关闭顺序。"""
        calls.append("redis")

    async def fake_close_postgres():
        """记录 PostgreSQL 关闭顺序。"""
        calls.append("postgres")

    monkeypatch.setattr("copiaclaw.services.run_queue_service.close_queue_clients", fake_close_queue_clients)
    monkeypatch.setattr(run_worker.pg_manager, "close", fake_close_postgres)

    await run_worker._worker_shutdown({run_worker._RECONCILIATION_TASK_KEY: reconciliation_task})

    assert calls == ["redis", "postgres"]
    assert reconciliation_task.cancelled()


@pytest.mark.asyncio
async def test_manifest_persist_failure_fails_run_before_execution(monkeypatch: pytest.MonkeyPatch):
    """manifest 固化失败时 Run 显式失败，且不得进入执行流。"""
    run_obj = _build_run()
    _patch_common(monkeypatch, run_obj)
    terminal_calls: list[dict] = []
    stream_called = asyncio.Event()

    async def fake_persist_manifest(**kwargs):
        """模拟 manifest 固化失败。"""
        del kwargs
        raise RuntimeError("manifest db unavailable")

    async def fake_mark_terminal(run_id: str, status: str, **kwargs):
        """记录终态参数并返回 changed 转换。"""
        terminal_calls.append({"run_id": run_id, "status": status, **kwargs})
        return run_worker.TerminalTransition(status=status, changed=True)

    def fake_stream_agent_chat(**kwargs):
        """标记执行流被调用（不应发生）。"""
        del kwargs
        stream_called.set()
        return _BytesAsyncIter([])

    monkeypatch.setattr(run_worker, "persist_run_manifest", fake_persist_manifest)
    monkeypatch.setattr(run_worker, "mark_run_terminal", fake_mark_terminal)
    monkeypatch.setattr(run_worker, "stream_agent_chat", fake_stream_agent_chat)

    await run_worker.process_agent_run({"job_try": 1}, "run-1")

    assert not stream_called.is_set()
    assert len(terminal_calls) == 1
    assert terminal_calls[0]["status"] == "failed"
    assert terminal_calls[0]["error_type"] == "manifest_persist_failed"
    assert "执行未开始" in terminal_calls[0]["error_message"]


def test_retry_requires_new_manifest_fingerprint_to_match_write_once_fact():
    """重试必须复用与已记录 write-once manifest 指纹一致的运行资产，否则报错。"""
    persisted = SimpleNamespace(manifest_fingerprint="a" * 64)

    run_worker._require_persisted_manifest_match(persisted, recorded=False, fingerprint="a" * 64)
    with pytest.raises(RuntimeError, match="运行资产已在重试前变化"):
        run_worker._require_persisted_manifest_match(persisted, recorded=False, fingerprint="b" * 64)
