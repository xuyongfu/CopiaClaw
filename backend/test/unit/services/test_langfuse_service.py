"""Langfuse 服务可选降级、trace 上下文构造、trace URL 源站校验与用户反馈评分同步的单元测试。"""
from __future__ import annotations

import pytest

from copiaclaw.services import langfuse_service as svc


class _FakeLangfuseClient:
    """记录初始化参数、评分调用与 flush 次数的 Langfuse 客户端替身。"""
    instances = []

    def __init__(self, **kwargs):
        """保存构造参数、评分记录与 flush 计数，并登记实例。"""
        self.kwargs = kwargs
        self.scores = []
        self.flush_count = 0
        self.raise_on_score = False
        self.__class__.instances.append(self)

    def create_trace_id(self, *, seed: str | None = None) -> str:
        """按 seed 生成确定性 trace ID。"""
        return f"trace-{seed}"

    def create_score(self, **kwargs) -> None:
        """记录评分参数，可配置抛出异常模拟远端失败。"""
        if self.raise_on_score:
            raise RuntimeError("score failed")
        self.scores.append(kwargs)

    def get_trace_url(self, *, trace_id: str | None = None) -> str | None:
        """按 trace_id 返回测试域名 URL，空 ID 返回 None。"""
        if trace_id is None:
            return None
        return f"https://langfuse.local/trace/{trace_id}"

    def flush(self) -> None:
        """递增 flush 调用计数。"""
        self.flush_count += 1


class _FakeCallbackHandler:
    """记录 trace_context 与 public_key 的回调 handler 替身。"""
    def __init__(self, *, public_key=None, trace_context=None):
        """保存传入的 public_key、trace_context 并初始化 last_trace_id。"""
        self.public_key = public_key
        self.trace_context = trace_context
        self.last_trace_id = None


@pytest.fixture
def run_context_with_last_trace(monkeypatch):
    """配置测试 Langfuse 环境、替换客户端与回调，并返回携带运行时 trace_id 的 Run 上下文。"""
    _FakeLangfuseClient.instances.clear()
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://langfuse.local")
    monkeypatch.setattr(svc, "Langfuse", _FakeLangfuseClient)
    monkeypatch.setattr(svc, "CallbackHandler", _FakeCallbackHandler)
    svc.get_langfuse_client.cache_clear()

    run_context = svc.build_run_context(
        user_id="user-1",
        thread_id="thread-1",
        agent_id="agent-a",
        request_id="req-1",
        operation="agent_chat_stream",
    )
    run_context.callbacks[0].last_trace_id = "trace-runtime"
    return run_context


def test_build_run_context_includes_trace_metadata(monkeypatch):
    """验证启用 Langfuse 时按 request_id 生成 trace_id、绑定回调并写入用户/线程/后端/部门 metadata 与基础标签。"""
    _FakeLangfuseClient.instances.clear()
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://cloud.langfuse.example")
    monkeypatch.delenv("LANGFUSE_ENABLED", raising=False)
    monkeypatch.setattr(svc, "Langfuse", _FakeLangfuseClient)
    monkeypatch.setattr(svc, "CallbackHandler", _FakeCallbackHandler)
    svc.get_langfuse_client.cache_clear()

    run_context = svc.build_run_context(
        user_id="user-1",
        thread_id="thread-1",
        agent_id="agent-a",
        request_id="req-1",
        operation="agent_chat_stream",
        backend_id="ChatbotAgent",
        message_type="text",
        username="alice",
        login_user_id="alice-login",
        department_id=7,
    )

    assert run_context.trace_id == "trace-req-1"
    assert len(run_context.callbacks) == 1
    assert run_context.callbacks[0].trace_context == {"trace_id": "trace-req-1"}
    assert run_context.metadata["langfuse_user_id"] == "user-1"
    assert run_context.metadata["langfuse_session_id"] == "thread-1"
    assert run_context.metadata["backend_id"] == "ChatbotAgent"
    assert run_context.metadata["department_id"] == "7"
    assert run_context.tags == [
        "copiaclaw",
        "chat",
        "agent_chat_stream",
        "agent:agent-a",
        "message_type:text",
    ]


def test_build_run_context_merges_evaluation_metadata_and_tags(monkeypatch):
    """验证 build_run_context 合并评估扩展 metadata，并对扩展标签去重且保留顺序。"""
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    svc.get_langfuse_client.cache_clear()

    run_context = svc.build_run_context(
        user_id="user-1",
        thread_id="thread-1",
        agent_id="agent-a",
        request_id="req-1",
        operation="agent_chat_stream",
        extra_metadata={
            "source": "agent_evaluation",
            "feature": "agent_evaluation",
            "evaluation": {"dataset_name": "agent-eval-smoke"},
        },
        extra_tags=["agent_evaluation", "dataset:agent-eval-smoke", "agent_evaluation"],
    )

    assert run_context.metadata["source"] == "agent_evaluation"
    assert run_context.metadata["feature"] == "agent_evaluation"
    assert run_context.metadata["evaluation"] == {"dataset_name": "agent-eval-smoke"}
    assert run_context.tags == [
        "copiaclaw",
        "chat",
        "agent_chat_stream",
        "agent:agent-a",
        "agent_evaluation",
        "dataset:agent-eval-smoke",
    ]


def test_get_trace_info_keeps_precreated_trace_id_when_handler_differs(run_context_with_last_trace):
    """验证上下文预创建 trace_id 优先于回调 last_trace_id，并返回写入消息 metadata 的 trace 标识。"""
    trace_info = svc.get_trace_info(run_context_with_last_trace)

    assert trace_info == {
        "langfuse_trace_id": "trace-req-1",
        "langfuse_user_id": "user-1",
        "langfuse_session_id": "thread-1",
    }


async def test_get_trace_url_by_id_async_uses_precreated_trace_id(run_context_with_last_trace):
    """验证按 trace ID 异步解析已配置源站的 trace URL。"""
    trace_url = await svc.get_trace_url_by_id_async("trace-req-1")

    assert trace_url == "https://langfuse.local/trace/trace-req-1"


async def test_get_trace_url_by_id_async_rejects_non_http_url(run_context_with_last_trace):
    """验证拒绝 Langfuse 返回的非 http/https 协议 trace URL。"""
    client = svc.get_langfuse_client()
    client.get_trace_url = lambda **_kwargs: "javascript:alert(1)"

    trace_url = await svc.get_trace_url_by_id_async("trace-runtime")

    assert trace_url is None


async def test_get_trace_url_by_id_async_rejects_other_https_origin(run_context_with_last_trace):
    """验证拒绝与配置源站不同的 https trace URL。"""
    client = svc.get_langfuse_client()
    client.get_trace_url = lambda **_kwargs: "https://attacker.example/project/1/traces/trace-runtime"

    trace_url = await svc.get_trace_url_by_id_async("trace-runtime")

    assert trace_url is None


async def test_get_trace_url_by_id_async_fails_closed_for_invalid_config(run_context_with_last_trace, monkeypatch):
    """验证 LANGFUSE_BASE_URL 非法时 fail-closed 返回 None。"""
    monkeypatch.setenv("LANGFUSE_BASE_URL", "not-a-url")

    trace_url = await svc.get_trace_url_by_id_async("trace-runtime")

    assert trace_url is None


async def test_get_trace_url_by_id_async_accepts_default_cloud_origin(run_context_with_last_trace, monkeypatch):
    """验证未配置 base URL 时接受默认云源站 trace URL。"""
    monkeypatch.delenv("LANGFUSE_BASE_URL")
    client = svc.get_langfuse_client()
    client.get_trace_url = lambda **_kwargs: "https://cloud.langfuse.com/project/1/traces/trace-runtime"

    trace_url = await svc.get_trace_url_by_id_async("trace-runtime")

    assert trace_url == "https://cloud.langfuse.com/project/1/traces/trace-runtime"


def test_submit_user_feedback_score_creates_boolean_score(monkeypatch):
    """验证提交用户反馈创建布尔 Langfuse score，携带稳定 score_id 与元数据并 flush。"""
    _FakeLangfuseClient.instances.clear()
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    monkeypatch.setattr(svc, "Langfuse", _FakeLangfuseClient)
    monkeypatch.setattr(svc, "CallbackHandler", _FakeCallbackHandler)
    svc.get_langfuse_client.cache_clear()

    created = svc.submit_user_feedback_score(
        trace_id="trace-1",
        feedback_id=12,
        message_id=34,
        conversation_id=56,
        uid="user-1",
        rating="dislike",
        reason="答案不准确",
    )

    client = _FakeLangfuseClient.instances[-1]
    assert created is True
    assert client.scores == [
        {
            "trace_id": "trace-1",
            "score_id": "copiaclaw-message-feedback-12",
            "name": "user-feedback",
            "value": 0,
            "data_type": "BOOLEAN",
            "comment": "答案不准确",
            "metadata": {
                "source": "copiaclaw",
                "feedback_id": 12,
                "message_id": 34,
                "conversation_id": 56,
                "uid": "user-1",
                "rating": "dislike",
            },
        }
    ]
    assert client.flush_count == 1


def test_submit_user_feedback_score_returns_false_when_langfuse_fails(monkeypatch):
    """验证 Langfuse 创建评分抛错时返回 False 且不执行 flush，不向反馈主链路抛异常。"""
    _FakeLangfuseClient.instances.clear()
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    monkeypatch.setattr(svc, "Langfuse", _FakeLangfuseClient)
    monkeypatch.setattr(svc, "CallbackHandler", _FakeCallbackHandler)
    svc.get_langfuse_client.cache_clear()
    client = svc.get_langfuse_client()
    client.raise_on_score = True

    created = svc.submit_user_feedback_score(
        trace_id="trace-1",
        feedback_id=12,
        message_id=34,
        conversation_id=56,
        uid="user-1",
        rating="like",
    )

    assert created is False
    assert client.flush_count == 0
