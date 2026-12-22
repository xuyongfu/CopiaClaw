"""覆盖消息反馈提交视图的持久化、Langfuse 评分同步与回滚语义的单元测试。"""
from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import pytest

from copiaclaw.services import feedback_service as svc


class _FakeResult:
    """模拟 SQLAlchemy 查询结果并返回预置标量对象。"""
    def __init__(self, value):
        """保存预置标量查询结果。"""
        self.value = value

    def scalar_one_or_none(self):
        """返回预置标量结果。"""
        return self.value


class _FakeSession:
    """记录新增与事务行为并按序返回查询结果的异步会话替身。"""
    def __init__(self, results):
        """初始化待消费查询结果队列与事务状态标记。"""
        self.results = list(results)
        self.added = []
        self.committed = False
        self.rolled_back = False

    async def execute(self, _query):
        """按顺序弹出并返回下一条查询结果。"""
        return _FakeResult(self.results.pop(0))

    def add(self, item):
        """记录待新增对象。"""
        self.added.append(item)

    async def commit(self):
        """标记会话已提交。"""
        self.committed = True

    async def refresh(self, item):
        """填充新反馈对象的 id 与 created_at，模拟数据库回填。"""
        item.id = 9
        item.created_at = datetime(2026, 1, 2, 3, 4, 5)

    async def rollback(self):
        """标记会话已回滚。"""
        self.rolled_back = True


@pytest.mark.asyncio
async def test_submit_message_feedback_syncs_langfuse_score(monkeypatch: pytest.MonkeyPatch):
    """验证提交消息反馈在事务提交后按消息 trace_id 同步 Langfuse 布尔评分，并返回序列化反馈。"""
    message = SimpleNamespace(
        id=3,
        conversation_id=7,
        extra_metadata={"langfuse_trace_id": "trace-1"},
    )
    conversation = SimpleNamespace(id=7, uid="user-1")
    db = _FakeSession([message, conversation, None])
    calls = []

    monkeypatch.setattr(svc, "submit_user_feedback_score", lambda **kwargs: calls.append(kwargs) or True)

    result = await svc.submit_message_feedback_view(
        message_id=3,
        rating="like",
        reason=None,
        db=db,
        current_uid="user-1",
    )

    assert result == {
        "id": 9,
        "message_id": 3,
        "rating": "like",
        "reason": None,
        "created_at": "2026-01-02T03:04:05",
    }
    assert db.committed is True
    assert db.rolled_back is False
    assert calls == [
        {
            "trace_id": "trace-1",
            "feedback_id": 9,
            "message_id": 3,
            "conversation_id": 7,
            "uid": "user-1",
            "rating": "like",
            "reason": None,
        }
    ]


@pytest.mark.asyncio
async def test_submit_message_feedback_skips_langfuse_without_trace_id(monkeypatch: pytest.MonkeyPatch):
    """验证消息缺少 langfuse_trace_id 时提交反馈仍成功但不调用 Langfuse 评分同步。"""
    message = SimpleNamespace(id=3, conversation_id=7, extra_metadata={})
    conversation = SimpleNamespace(id=7, uid="user-1")
    db = _FakeSession([message, conversation, None])
    calls = []

    monkeypatch.setattr(svc, "submit_user_feedback_score", lambda **kwargs: calls.append(kwargs) or True)

    result = await svc.submit_message_feedback_view(
        message_id=3,
        rating="dislike",
        reason="不相关",
        db=db,
        current_uid="user-1",
    )

    assert result["rating"] == "dislike"
    assert result["reason"] == "不相关"
    assert calls == []
