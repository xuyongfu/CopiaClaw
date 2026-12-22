"""BaseAgent 运行配置与生命周期单元测试：覆盖 stream/invoke 透传 callbacks、metadata、tags、步数限制及 prepared 回调时序。"""
from __future__ import annotations

from contextlib import aclosing
from types import SimpleNamespace

import pytest

from copiaclaw.agents.base import BaseAgent


class _FakeGraph:
    """记录 astream/ainvoke 接收的配置并返回最小事件或结果的假图。"""
    def __init__(self):
        """初始化最近一次流式与调用配置记录。"""
        self.last_stream_config = None
        self.last_invoke_config = None

    async def astream(self, payload, *, stream_mode, context, config):
        """保存流式配置并产出一个模型消息事件。"""
        self.last_stream_config = config
        yield SimpleNamespace(model_dump=lambda: {"type": "ai"}), {"node": "llm"}

    async def ainvoke(self, payload, *, context, config):
        """保存调用配置并返回空消息状态。"""
        self.last_invoke_config = config
        return {"messages": []}


class _LifecycleGraph:
    """按阶段记录生命周期事件的假图，用于验证 prepared 时序。"""
    def __init__(self, lifecycle):
        """绑定用于记录阶段顺序的事件列表。"""
        self.lifecycle = lifecycle

    async def aget_state(self, config):
        """最终状态只在流耗尽后读取。"""
        self.lifecycle.append("checkpoint")
        return {"messages": []}

    async def astream_events(self, *_args, **_kwargs):
        """记录流创建与首事件阶段，并返回可异步关闭的事件流。"""
        self.lifecycle.append("stream-created")

        async def events():
            """先记录首事件到达再产出 values 事件。"""
            self.lifecycle.append("first-event")
            yield {"method": "values", "params": {"namespace": [], "data": {}}}

        return aclosing(events())


class _TestAgent(BaseAgent):
    """最小 BaseAgent 测试子类，延迟创建并缓存假图。"""
    name = "test_agent"
    description = "test"

    async def get_graph(self, **kwargs):
        """首次访问时创建并缓存 _FakeGraph，后续复用同一实例。"""
        if getattr(self, "_graph", None) is None:
            self._graph = _FakeGraph()
        return self._graph


_TestAgent.__module__ = "copiaclaw.agents.tests.fake"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["stream", "invoke"])
async def test_base_agent_passes_callbacks_metadata_and_tags(mode):
    """验证 stream_messages 与 invoke_messages 将 thread/uid、recursion_limit、callbacks、metadata 与 tags 完整传给图。"""
    agent = _TestAgent()

    if mode == "stream":
        items = []
        async for item in agent.stream_messages(
            ["hello"],
            input_context={"uid": "user-1", "thread_id": "thread-1"},
            callbacks=["handler-1"],
            metadata={"langfuse_user_id": "user-1"},
            tags=["copiaclaw"],
        ):
            items.append(item)
        assert len(items) == 1
        config_attr = "last_stream_config"
    else:
        await agent.invoke_messages(
            ["hello"],
            input_context={"uid": "user-1", "thread_id": "thread-1"},
            callbacks=["handler-1"],
            metadata={"langfuse_user_id": "user-1"},
            tags=["copiaclaw"],
        )
        config_attr = "last_invoke_config"

    graph = await agent.get_graph()
    assert getattr(graph, config_attr) == {
        "configurable": {"thread_id": "thread-1", "uid": "user-1"},
        "recursion_limit": 300,
        "callbacks": ["handler-1"],
        "metadata": {"langfuse_user_id": "user-1"},
        "tags": ["copiaclaw"],
    }


@pytest.mark.asyncio
async def test_base_agent_uses_configured_max_execution_steps():
    """验证运行时出现的 max_execution_steps 会覆盖默认 recursion_limit。"""
    agent = _TestAgent()

    await agent.invoke_messages(
        ["hello"],
        input_context={"uid": "user-1", "thread_id": "thread-1", "max_execution_steps": 42},
    )

    graph = await agent.get_graph()
    assert graph.last_invoke_config["recursion_limit"] == 42


@pytest.mark.asyncio
async def test_base_agent_records_prepared_after_stream_creation_before_first_event():
    """验证 on_prepared 在流创建后、首个事件前触发，并在流耗尽后读取最终 checkpoint。"""
    lifecycle = []

    class LifecycleAgent(_TestAgent):
        """返回共享生命周期假图的测试 Agent。"""
        async def get_graph(self, **kwargs):
            """记录图就绪阶段并返回绑定同一事件列表的 _LifecycleGraph。"""
            lifecycle.append("graph-ready")
            return _LifecycleGraph(lifecycle)

    async def on_prepared():
        """记录 prepared 阶段到生命周期列表。"""
        lifecycle.append("prepared")

    agent = LifecycleAgent()
    events = []
    async for event in agent.stream_messages_with_state(
        ["hello"],
        input_context={"uid": "user-1", "thread_id": "thread-1"},
        on_prepared=on_prepared,
    ):
        events.append(event)

    assert events == [("values", {}), ("checkpoint", {"messages": []})]
    assert lifecycle == ["graph-ready", "stream-created", "prepared", "first-event", "checkpoint"]
