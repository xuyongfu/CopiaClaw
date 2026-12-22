"""Durable Task 行为单元测试：持久提交、Handler 重建、lease 与终态。"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import timedelta
from types import SimpleNamespace
from typing import Any

import pytest

from copiaclaw.services import task_queue_service, task_service
from copiaclaw.services.task_service import TaskContext, Tasker, process_task
from copiaclaw.utils.datetime_utils import format_utc_datetime, utc_now_naive


@pytest.fixture(autouse=True)
def disable_pending_publication(monkeypatch: pytest.MonkeyPatch) -> None:
    """默认隔离任务完成后的下一批发布，专项测试再覆盖它。"""

    async def no_pending_tasks(*, limit: int = 200) -> list[str]:
        """空实现的待发布查询协程，避免测试触发额外发布。"""
        return []

    monkeypatch.setattr(task_service, "publish_pending_tasks", no_pending_tasks)


class FakeRecord(SimpleNamespace):
    """带序列化辅助的任务记录替身，模拟持久层记录字段。"""
    def to_dict(self) -> dict[str, Any]:
        """把记录字段转换为字典并把时间戳格式化为 UTC 字符串。"""
        data = vars(self).copy()
        for key in ("created_at", "updated_at", "started_at", "completed_at", "heartbeat_at", "lease_expires_at"):
            data[key] = format_utc_datetime(data.get(key))
        return data


def make_record(**overrides) -> FakeRecord:
    """构造带默认字段的任务记录，并允许通过关键字覆盖测试所需状态。"""
    now = utc_now_naive()
    data = {
        "id": "task-1",
        "name": "demo",
        "type": "demo",
        "status": "pending",
        "progress": 0.0,
        "message": "等待执行",
        "payload": {},
        "result": None,
        "error": None,
        "cancel_requested": 0,
        "handler_version": 1,
        "dedupe_key": None,
        "attempt_count": 0,
        "worker_id": None,
        "heartbeat_at": None,
        "lease_expires_at": None,
        "timeout_seconds": 60.0,
        "created_at": now,
        "updated_at": now,
        "started_at": None,
        "completed_at": None,
    }
    data.update(overrides)
    return FakeRecord(**data)


class FakeRepo:
    """实现 Task Service 单元测试所需的持久边界。"""

    def __init__(self, record: FakeRecord | None = None):
        """初始化内存状态、事件记录与各持久化桩的默认成功标志。"""
        self.record = record
        self.events: list[str] = []
        self.updates: list[dict[str, Any]] = []
        self.finish_calls: list[dict[str, Any]] = []
        self.claim_allowed = True
        self.live_owner = True
        self.renew_error: Exception | None = None
        self.release_calls: list[str] = []

    async def create(self, task_id: str, data: dict[str, Any]):
        """记录持久化事件，按 dedupe_key 命中时返回已有记录，否则新建记录并报告 created。"""
        self.events.append("persist")
        if self.record is not None and self.record.dedupe_key == data.get("dedupe_key"):
            return self.record, False
        self.record = make_record(id=task_id, **data)
        return self.record, True

    async def get_by_id(self, task_id: str):
        """按任务 ID 返回当前内存记录，不匹配时返回 None。"""
        return self.record if self.record and self.record.id == task_id else None

    async def list(self, status=None, limit=100):
        """按状态过滤当前内存任务并以单元素列表返回。"""
        if self.record is None or (status and self.record.status != status):
            return []
        return [self.record]

    async def claim(self, task_id: str, *, worker_id: str, lease_seconds: float, max_running: int | None = None):
        """在允许 claim 且任务为 pending 时转入 running，并写入 owner、lease 与 attempt 计数。"""
        if not self.claim_allowed or self.record is None or self.record.status != "pending":
            return self.record, False
        now = utc_now_naive()
        self.record.status = "running"
        self.record.worker_id = worker_id
        self.record.lease_expires_at = now + timedelta(seconds=lease_seconds)
        self.record.heartbeat_at = now
        self.record.attempt_count += 1
        return self.record, True

    async def check_control(self, task_id: str, *, worker_id: str):
        """返回当前 owner 是否存活及任务是否收到取消请求。"""
        return self.live_owner, bool(self.record.cancel_requested if self.record else False)

    async def renew_lease(self, task_id: str, *, worker_id: str, lease_seconds: float):
        """模拟租约续期：可配置抛错，否则返回 owner 存活与取消状态。"""
        if self.renew_error is not None:
            raise self.renew_error
        return self.live_owner, bool(self.record.cancel_requested if self.record else False)

    async def update_owned(self, task_id: str, *, worker_id: str, data: dict[str, Any]):
        """仅当 owner 存活且匹配时记录更新字段并写回内存记录。"""
        if not self.live_owner or self.record is None or self.record.worker_id != worker_id:
            return False
        self.updates.append(data)
        for key, value in data.items():
            setattr(self.record, key, value)
        return True

    async def finish_owned(self, task_id: str, *, worker_id: str, **data):
        """仅当 owner 存活且匹配时记录终态数据并更新任务状态、结果与错误。"""
        if not self.live_owner or self.record is None or self.record.worker_id != worker_id:
            return False
        self.finish_calls.append(data)
        self.record.status = data["status"]
        self.record.message = data["message"]
        if "result" in data:
            self.record.result = data["result"]
        self.record.error = data.get("error")
        self.record.worker_id = None
        return True

    async def release_interrupted_owner(self, task_id: str, *, worker_id: str, error: str, before_fail=None):
        """记录中断释放错误并把任务终结为 failed。"""
        self.release_calls.append(error)
        self.record.status = "failed"
        self.record.error = error
        return self.record.status

    async def request_cancel(self, task_id: str, *, before_cancel=None):
        """对非终态任务写入取消标记，pending 任务直接转为 cancelled。"""
        if self.record is None or self.record.status in {"success", "failed", "cancelled"}:
            return None
        self.record.cancel_requested = 1
        if self.record.status == "pending":
            self.record.status = "cancelled"
        return self.record

    async def delete_terminal(self, task_id: str):
        """仅删除终态任务并清空内存记录。"""
        if self.record and self.record.status in {"success", "failed", "cancelled"}:
            self.record = None
            return True
        return False


@dataclass
class FakeDefinition:
    """任务定义替身，提供可配置 Handler 与固定版本号。"""
    handler: Any
    version: int = 1

    def load_handler(self):
        """返回构造时注入的 Handler。"""
        return self.handler

    def load_success_handler(self):
        """成功 Hook 桩，默认返回 None。"""
        return None

    def load_failure_handler(self):
        """失败 Hook 桩，默认返回 None。"""
        return None


async def test_arq_publication_uses_fresh_messages_instead_of_stale_job_lock(monkeypatch):
    """publish_task 必须通过当前 ARQ 池投递最新 process_task 消息，而非复用旧 job 锁信息。"""
    calls = []

    class Pool:
        """捕获 enqueue_job 调用的 ARQ 池替身。"""
        async def enqueue_job(self, *args, **kwargs):
            """记录 ARQ 投递参数，供断言任务名与 ID。"""
            calls.append((args, kwargs))

    async def pool():
        """返回捕获池替身的异步工厂。"""
        return Pool()

    monkeypatch.setattr(task_queue_service, "get_arq_pool", pool)

    await task_queue_service.publish_task("task-1")

    assert calls == [(("process_task", "task-1"), {})]


async def test_submit_persists_before_arq_publication(monkeypatch):
    """enqueue 必须先持久化 pending 任务再发布到 ARQ，并保留 payload 与初始状态。"""
    repo = FakeRepo()
    tasker = Tasker()
    tasker._repo = repo

    async def publish(task_id: str):
        """断言任务已持久化后记录发布事件并返回成功。"""
        assert repo.record is not None
        repo.events.append("publish")
        return True

    monkeypatch.setattr(task_service, "get_task_definition", lambda _task_type: FakeDefinition(None))
    monkeypatch.setattr(task_service, "publish_task", publish)

    task = await tasker.enqueue(name="demo", task_type="demo", payload={"value": 1})

    assert repo.events == ["persist", "publish"]
    assert task.payload == {"value": 1}
    assert task.status == "pending"


async def test_publication_failure_keeps_persisted_pending_intent(monkeypatch):
    """ARQ 发布失败不得删除已持久化的 pending 任务意图。"""
    repo = FakeRepo()
    tasker = Tasker()
    tasker._repo = repo

    async def fail_publication(*_args):
        """模拟 Redis 不可用的发布失败。"""
        raise ConnectionError("redis unavailable")

    monkeypatch.setattr(task_service, "get_task_definition", lambda _task_type: FakeDefinition(None))
    monkeypatch.setattr(task_service, "publish_task", fail_publication)

    task = await tasker.enqueue(name="demo", task_type="demo", payload={"value": 1})

    assert task.status == "pending"
    assert repo.record is not None
    assert repo.record.payload == {"value": 1}


async def test_unique_submit_uses_database_dedupe_and_does_not_republish(monkeypatch):
    """按 payload 去重提交时，数据库命中已有任务必须返回原记录且不重复发布。"""
    repo = FakeRepo()
    tasker = Tasker()
    tasker._repo = repo
    published: list[str] = []

    async def publish(task_id: str):
        """记录被发布的 task_id 并返回成功。"""
        published.append(task_id)
        return True

    monkeypatch.setattr(task_service, "get_task_definition", lambda _task_type: FakeDefinition(None))
    monkeypatch.setattr(task_service, "publish_task", publish)

    first, first_created = await tasker.enqueue_unique_by_payload(
        name="demo",
        task_type="demo",
        payload={"kb_id": "kb-1"},
        payload_match={"kb_id": "kb-1"},
    )
    second, second_created = await tasker.enqueue_unique_by_payload(
        name="demo",
        task_type="demo",
        payload={"kb_id": "kb-1"},
        payload_match={"kb_id": "kb-1"},
    )

    assert first_created is True
    assert second_created is False
    assert second.id == first.id
    assert published == [first.id]


async def test_task_context_throttles_progress_and_rejects_lost_lease(monkeypatch):
    """TaskContext 仅持久化有变化或带消息的进度更新；owner 失效后写入必须因 lease 丢失而取消。"""
    record = make_record(status="running", worker_id="owner")
    record.lease_expires_at = utc_now_naive() + timedelta(seconds=30)
    repo = FakeRepo(record)
    monkeypatch.setattr(task_service, "TaskRepository", lambda: repo)
    context = TaskContext(record.id, "owner", {"value": 1})

    await context.set_progress(10)
    await context.set_progress(11, "第二步")
    await context.set_progress(12)

    assert context.payload == {"value": 1}
    assert [update["progress"] for update in repo.updates] == [10, 11]
    assert repo.updates[-1]["message"] == "第二步"

    repo.live_owner = False
    with pytest.raises(asyncio.CancelledError, match="lease was lost"):
        await context.set_message("迟到更新")


async def test_task_context_tracks_messages_written_outside_progress_updates(monkeypatch):
    """单独写入的 message 也要参与去重比较，避免随后的相同进度更新覆盖或丢失消息。"""
    record = make_record(status="running", worker_id="owner")
    repo = FakeRepo(record)
    monkeypatch.setattr(task_service, "TaskRepository", lambda: repo)
    context = TaskContext(record.id, "owner")

    await context.set_progress(10, "A")
    await context.set_message("B")
    await context.set_progress(11, "A")

    assert repo.updates == [
        {"progress": 10.0, "message": "A"},
        {"message": "B"},
        {"progress": 11.0, "message": "A"},
    ]


async def test_process_task_rebuilds_handler_and_persists_success(monkeypatch):
    """process_task 按任务定义重建 Handler，执行并持久化成功结果与 attempt 计数。"""
    record = make_record(payload={"value": 7})
    repo = FakeRepo(record)
    seen: list[int] = []

    async def handler(context: TaskContext):
        """记录收到的 payload 值，上报进度并返回成功结果。"""
        seen.append(context.payload["value"])
        await context.set_progress(50, "执行中")
        return {"ok": True}

    monkeypatch.setattr(task_service, "TaskRepository", lambda: repo)
    monkeypatch.setattr(task_service, "get_task_definition", lambda *_args: FakeDefinition(handler))

    await process_task({"worker_id": "worker-1"}, record.id)

    assert seen == [7]
    assert repo.record.status == "success"
    assert repo.finish_calls[-1]["result"] == {"ok": True}
    assert repo.record.attempt_count == 1


async def test_process_task_uses_failure_hook_when_success_hook_cannot_load(monkeypatch):
    """成功 Hook 无法加载时任务以失败终态收尾，并保留 failure hook 在结束前处理加载错误。"""
    record = make_record(type="dataset_generation")
    repo = FakeRepo(record)
    failure_calls: list[str] = []

    async def failure_hook(_session, _record, error: str):
        """记录 failure hook 收到的错误文本。"""
        failure_calls.append(error)

    class BrokenSuccessDefinition(FakeDefinition):
        """成功 Hook 加载抛错、失败 Hook 可用的任务定义替身。"""
        def load_success_handler(self):
            """模拟成功 Hook 缺失并抛出 ImportError。"""
            raise ImportError("success hook missing")

        def load_failure_handler(self):
            """返回测试提供的 failure hook。"""
            return failure_hook

    monkeypatch.setattr(task_service, "TaskRepository", lambda: repo)
    monkeypatch.setattr(task_service, "get_task_definition", lambda *_args: BrokenSuccessDefinition(None))

    await process_task({"worker_id": "worker-1"}, record.id)

    assert repo.record.status == "failed"
    assert repo.finish_calls[-1]["message"] == "任务 Handler 无法加载"
    before_finish = repo.finish_calls[-1]["before_finish"]
    assert before_finish is not None
    await before_finish(object(), record)
    assert failure_calls == ["success hook missing"]


async def test_process_task_republishes_pending_tasks_after_slot_release(monkeypatch):
    """任务完成释放并发槽后，应按最大运行数上限触发待处理任务发布。"""
    record = make_record()
    repo = FakeRepo(record)
    publication_limits: list[int] = []

    async def handler(_context: TaskContext):
        """立即返回成功结果的任务 Handler 桩。"""
        return {"ok": True}

    async def publish_pending(*, limit: int = 200) -> list[str]:
        """记录发布上限并返回空列表。"""
        publication_limits.append(limit)
        return []

    monkeypatch.setattr(task_service, "TaskRepository", lambda: repo)
    monkeypatch.setattr(task_service, "get_task_definition", lambda *_args: FakeDefinition(handler))
    monkeypatch.setattr(task_service, "publish_pending_tasks", publish_pending)

    await process_task({"worker_id": "worker-1"}, record.id)

    assert publication_limits == [task_service.DURABLE_TASK_MAX_RUNNING]


async def test_duplicate_delivery_cannot_execute_without_claim(monkeypatch):
    """无法 claim 任务的重复投递不得执行 Handler 或写入终态。"""
    record = make_record(status="running", worker_id="other-owner")
    repo = FakeRepo(record)
    repo.claim_allowed = False
    called = False

    async def handler(context: TaskContext):
        """标记 Handler 被执行以便断言未运行。"""
        nonlocal called
        called = True

    monkeypatch.setattr(task_service, "TaskRepository", lambda: repo)
    monkeypatch.setattr(task_service, "get_task_definition", lambda *_args: FakeDefinition(handler))

    await process_task({"worker_id": "worker-1"}, record.id)

    assert called is False
    assert repo.finish_calls == []


async def test_heartbeat_error_cancels_handler_as_lost_lease(monkeypatch):
    """心跳续租异常必须取消运行中的 Handler，并以 lease_lost 作为取消原因且不写入正常终态。"""
    record = make_record(timeout_seconds=1)
    repo = FakeRepo(record)
    repo.renew_error = ConnectionError("database unavailable")
    observed_reason: list[str | None] = []

    async def handler(context: TaskContext):
        """阻塞等待取消并记录上下文中的取消原因。"""
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            observed_reason.append(context.cancellation_reason)
            raise

    monkeypatch.setattr(task_service, "TASK_HEARTBEAT_SECONDS", 0)
    monkeypatch.setattr(task_service, "TaskRepository", lambda: repo)
    monkeypatch.setattr(task_service, "get_task_definition", lambda *_args: FakeDefinition(handler))

    await process_task({"worker_id": "worker-1"}, record.id)

    assert observed_reason == ["lease_lost"]
    assert repo.finish_calls == []


async def test_parent_job_cancellation_waits_for_handler_exit(monkeypatch):
    """父任务取消必须等待 Handler 退出，再以 worker 关闭原因释放中断 owner。"""
    record = make_record()
    repo = FakeRepo(record)
    started = asyncio.Event()
    stopped = asyncio.Event()

    async def handler(context: TaskContext):
        """设置启动事件后阻塞，退出时设置停止事件。"""
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    monkeypatch.setattr(task_service, "TaskRepository", lambda: repo)
    monkeypatch.setattr(task_service, "get_task_definition", lambda *_args: FakeDefinition(handler))

    job = asyncio.create_task(process_task({"worker_id": "worker-1"}, record.id))
    await started.wait()
    job.cancel()
    with pytest.raises(asyncio.CancelledError):
        await job

    assert stopped.is_set()
    assert repo.release_calls == ["worker_shutdown: worker 停止时任务中断"]


async def test_process_task_timeout_persists_failed_terminal(monkeypatch):
    """超时任务应取消 Handler、持久化带超时信息的 failed 终态，并传递 timeout 取消原因。"""
    record = make_record(timeout_seconds=0.01)
    repo = FakeRepo(record)

    observed_reason: list[str | None] = []

    async def handler(context: TaskContext):
        """等待取消并记录取消原因。"""
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            observed_reason.append(context.cancellation_reason)
            raise

    monkeypatch.setattr(task_service, "TaskRepository", lambda: repo)
    monkeypatch.setattr(task_service, "get_task_definition", lambda *_args: FakeDefinition(handler))

    await process_task({"worker_id": "worker-1"}, record.id)

    assert repo.record.status == "failed"
    assert observed_reason == ["timeout"]
    assert repo.finish_calls[-1]["message"] == "任务执行超时"
    assert "0.01-second" in repo.finish_calls[-1]["error"]


async def test_pending_cancel_becomes_terminal_without_worker(monkeypatch):
    """取消 pending 任务时无需 worker 即可直接进入 cancelled 终态，并允许删除。"""
    repo = FakeRepo(make_record())
    tasker = Tasker()
    tasker._repo = repo

    monkeypatch.setattr(task_service, "get_failure_task_definition", lambda *_args: FakeDefinition(None))
    task = await tasker.cancel_task("task-1")

    assert task is not None
    assert task.status == "cancelled"
    assert task.cancel_requested is True
    assert await tasker.delete_task("task-1") is True


async def test_unknown_nonlegacy_handler_version_does_not_run_current_failure_hook(monkeypatch):
    """未知的非 legacy Handler 版本取消任务时必须返回失败，不得调用当前版本的 failure hook。"""
    record = make_record(type="knowledge_parse", handler_version=2)
    repo = FakeRepo(record)
    tasker = Tasker()
    tasker._repo = repo
    cancel_calls: list[str] = []

    async def cancel_hook(_record):
        """标记 failure hook 被调用的桩。"""
        cancel_calls.append("called")

    def get_failure_definition(_task_type: str, handler_version: int):
        """仅接受版本 1，其他版本抛出 ValueError。"""
        if handler_version != 1:
            raise ValueError("unsupported version")
        return FakeDefinition(None)

    monkeypatch.setattr(task_service, "get_failure_task_definition", get_failure_definition)
    monkeypatch.setattr(FakeDefinition, "load_failure_handler", lambda _self: cancel_hook)

    assert await tasker.cancel_task(record.id) is None
    assert cancel_calls == []
    assert record.cancel_requested == 0


def test_task_timeout_accepts_existing_values_above_24_hours():
    """worker 默认超时允许配置为超过 24 小时并原样用于任务。"""
    assert Tasker(default_timeout_seconds=172800.0)._resolve_timeout_seconds(None) == 172800.0


def test_task_timeout_override_cannot_exceed_worker_default():
    """任务级超时覆盖可以小于等于 worker 默认值，超过时必须拒绝。"""
    tasker = Tasker(default_timeout_seconds=60.0)

    assert tasker._resolve_timeout_seconds(30.0) == 30.0
    with pytest.raises(ValueError, match="cannot exceed the worker default"):
        tasker._resolve_timeout_seconds(61.0)
