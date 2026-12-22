"""覆盖数据集生成与评估运行任务被取消/超时时不提前写终态、终态交由任务 hook 投影的契约。"""
import asyncio
from copy import deepcopy

import pytest

from copiaclaw.knowledge.eval import service as evaluation_module
from copiaclaw.knowledge.eval.service import EvaluationService


class FakeContext:
    """提供任务 payload、取消状态与消息记录的最小任务上下文替身。"""
    def __init__(self, payload: dict, *, cancel_requested: bool, cancellation_reason: str | None = None):
        """保存 payload 与取消标志，初始化消息列表。"""
        self.payload = payload
        self.task_id = "task-1"
        self.cancel_requested = cancel_requested
        self.cancellation_reason = cancellation_reason
        self.messages: list[str] = []

    async def set_progress(self, progress: float, message: str | None = None) -> None:
        """忽略进度上报。"""
        return None

    async def set_message(self, message: str) -> None:
        """记录一条状态消息。"""
        self.messages.append(message)

    def is_cancel_requested(self) -> bool:
        """返回预设的取消请求标志。"""
        return self.cancel_requested

    async def run_owned_transaction(self, operation) -> None:
        """直接执行传入的异步操作并传入占位 session。"""
        await operation(None, None)


class FakeEvaluationRepository:
    """记录数据集/运行更新调用并可在读取时被取消的评估仓储替身。"""
    def __init__(self):
        """初始化数据集与运行更新记录列表。"""
        self.dataset_updates: list[tuple[str, dict]] = []
        self.run_updates: list[tuple[str, dict]] = []

    async def count_dataset_items(self, dataset_id: str) -> int:
        """返回已有题目数为 0。"""
        return 0

    async def update_dataset_in_session(self, session, dataset_id: str, data: dict):
        """异步记录数据集更新并返回占位对象。"""
        await asyncio.sleep(0)
        self.dataset_updates.append((dataset_id, deepcopy(data)))
        return object()

    async def update_dataset(self, dataset_id: str, data: dict) -> None:
        """委托 update_dataset_in_session 记录更新。"""
        await self.update_dataset_in_session(None, dataset_id, data)

    async def get_dataset(self, dataset_id: str):
        """读取数据集时立即抛出 CancelledError 模拟取消。"""
        raise asyncio.CancelledError

    async def update_run(self, run_id: str, data: dict) -> None:
        """异步记录评估运行更新。"""
        await asyncio.sleep(0)
        self.run_updates.append((run_id, deepcopy(data)))


async def test_dataset_cancellation_defers_terminal_status_to_task_hook(monkeypatch):
    """取消数据集生成任务时不写入 failed 或有 error_message，保持 running 交给 task hook。"""
    repo = FakeEvaluationRepository()
    service = EvaluationService.__new__(EvaluationService)
    service.eval_repo = repo
    context = FakeContext(
        {
            "dataset_id": "dataset-1",
            "kb_id": "kb-1",
            "count": 10,
            "neighbors_count": 1,
            "concurrency_count": 1,
            "llm_model_spec": "provider:model",
            "generation_mode": "vector",
            "graph_expand_top_k": 1,
        },
        cancel_requested=True,
    )

    loading = asyncio.Event()

    async def cancelled_get_config(kb_id: str):
        """标记已进入读取配置阶段后永久挂起，供测试取消任务。"""
        loading.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(evaluation_module.kb_manager, "get_kb_config", cancelled_get_config)

    task = asyncio.create_task(service._generate_dataset_task(context))
    await asyncio.wait_for(loading.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    build_metadata = repo.dataset_updates[-1][1]["build_metadata"]
    assert build_metadata["status"] == "running"
    assert "error_message" not in build_metadata


async def test_evaluation_timeout_defers_run_terminal_to_task_hook():
    """评估运行超时取消时不更新运行终态，仅记录超时消息。"""
    repo = FakeEvaluationRepository()
    service = EvaluationService.__new__(EvaluationService)
    service.eval_repo = repo
    context = FakeContext(
        {
            "run_id": "run-1",
            "kb_id": "kb-1",
            "dataset_id": "dataset-1",
            "retrieval_config": {},
        },
        cancel_requested=False,
        cancellation_reason="timeout",
    )

    loading = asyncio.Event()

    async def cancelled_get_dataset(dataset_id: str):
        """标记已进入读取数据集阶段后永久挂起，供测试取消任务。"""
        loading.set()
        await asyncio.Event().wait()

    repo.get_dataset = cancelled_get_dataset
    task = asyncio.create_task(service._run_evaluation_task(context))
    await asyncio.wait_for(loading.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert repo.run_updates == []
    assert context.messages == ["Error: 任务执行超时"]
