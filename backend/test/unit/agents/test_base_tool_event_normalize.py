"""覆盖 BaseAgent 流式事件契约：并发执行各图 checkpoint 隔离、Command 工具结果归一化，以及 StreamMux 顺序与时间元数据保留。"""
from __future__ import annotations

import asyncio
from contextlib import aclosing

import pytest
from langchain_core.messages import AIMessageChunk, ToolMessage
from langgraph.types import Command

from copiaclaw.agents.base import BaseAgent, _json_safe, _normalize_tool_event_data


@pytest.mark.asyncio
async def test_final_checkpoint_belongs_to_each_executed_graph():
    """共享 Agent 的并发执行必须回读各自图，不能重建或共享可变缓存。"""

    class Graph:
        """状态只由本图的执行写入，未执行的新图读不到结果。"""

        state = None

        async def astream_events(self, graph_input, **kwargs):
            """交错执行两个用户，模拟最终持久状态。"""

            async def events():
                """先让出事件循环再写入本图状态，模拟多个并发执行交错完成。"""
                await asyncio.sleep(0)
                self.state = (kwargs["config"]["configurable"], graph_input["messages"])
                if False:
                    yield None

            return aclosing(events())

        async def aget_state(self, config):
            """校验读取者没有改用相邻 Thread。"""
            assert self.state is not None, "收尾重新构图，丢失本次执行结果"
            assert self.state[0] == config["configurable"]
            return self.state

    class Agent(BaseAgent):
        """注册表中的同一 Agent 服务不同用户。"""

        async def get_graph(self, **kwargs):
            """每轮返回独立图。"""
            return Graph()

    agent = Agent()

    async def run(uid):
        """耗尽后保留唯一的最终 checkpoint。"""
        return [
            event
            async for event in agent.stream_messages_with_state(
                [uid], input_context={"uid": uid, "thread_id": uid + "-thread"}
            )
        ]

    results = await asyncio.gather(run("a"), run("b"))
    for uid, events in zip(("a", "b"), results, strict=True):
        assert events == [("checkpoint", ({"uid": uid, "thread_id": uid + "-thread"}, [uid]))]


def _command_tool_finished(tool_call_id: str) -> dict:
    """模拟 write_todos / task 这类返回 Command 的工具的 tool-finished 事件。"""
    tool_message = ToolMessage(
        content="Updated todo list to [{'content': '步骤一', 'status': 'in_progress'}]",
        tool_call_id=tool_call_id,
    )
    command = Command(update={"todos": [{"content": "步骤一", "status": "in_progress"}], "messages": [tool_message]})
    return {"event": "tool-finished", "tool_call_id": tool_call_id, "output": command}


def test_command_tool_finished_extracts_tool_message_for_frontend_association():
    """Command 形式的 tool-finished 输出被规整为与 tool_call_id 匹配的 ToolMessage，经 JSON 安全转换后仍保留前端关联字段。"""
    tool_call_id = "call_abc"
    data = _normalize_tool_event_data(_command_tool_finished(tool_call_id))
    safe = _json_safe(data)
    output = safe["output"]

    # 前端按 tool_call_id 关联结果，并要求 output 是对象（dict），否则会被丢弃。
    assert isinstance(output, dict)
    assert output["tool_call_id"] == tool_call_id
    assert output["type"] == "tool"
    assert "步骤一" in output["content"]


def test_command_tool_finished_prefers_message_matching_tool_call_id():
    """Command 中携带多个 ToolMessage 时优先返回 tool_call_id 与事件一致的那条。"""
    other = ToolMessage(content="别的工具结果", tool_call_id="call_other")
    target = ToolMessage(content="目标结果", tool_call_id="call_target")
    data = {
        "event": "tool-finished",
        "tool_call_id": "call_target",
        "output": Command(update={"messages": [other, target]}),
    }

    output = _normalize_tool_event_data(data)["output"]
    assert isinstance(output, ToolMessage)
    assert output.tool_call_id == "call_target"
    assert output.content == "目标结果"


@pytest.mark.parametrize(
    "data",
    [
        {"event": "tool-finished", "tool_call_id": "call_x", "output": {"content": "plain", "type": "tool"}},
        {"event": "tool-started", "tool_call_id": "call_x", "output": None},
        {
            "event": "tool-finished",
            "tool_call_id": "call_x",
            "output": Command(update={"todos": [{"content": "无消息", "status": "pending"}]}),
        },
    ],
)
def test_untouched_tool_event_data_is_returned_as_is(data):
    """不满足 Command 与 ToolMessage 条件的事件保持原对象引用不变，避免无谓重写。"""
    assert _normalize_tool_event_data(data) is data


@pytest.mark.asyncio
async def test_stream_with_state_preserves_protocol_sequence_and_timestamp():
    """Model/Tool 生命周期转换不得丢失 StreamMux 顺序与观察时间。"""

    class FakeGraph:
        """提供确定性流事件与 checkpoint 的假图，用于验证协议事件转换。"""
        async def aget_state(self, config):
            """完成流后读取同一图的 checkpoint。"""
            return {"checkpoint": config["configurable"]}

        async def astream_events(self, *_args, **_kwargs):
            """按 messages、tools 顺序产生带 seq、timestamp 与 namespace 的模拟事件流。"""
            async def events():
                """产出两条带独立时间戳与命名空间的流事件，模拟 Model 与 Tool 阶段。"""
                yield {
                    "seq": 7,
                    "method": "messages",
                    "params": {
                        "timestamp": 1_777_000_123_456,
                        "namespace": ["model:abc"],
                        "data": (AIMessageChunk(content="hello"), {"node": "model"}),
                    },
                }
                yield {
                    "seq": 8,
                    "method": "tools",
                    "params": {
                        "timestamp": 1_777_000_123_789,
                        "namespace": ["tools:abc"],
                        "data": {"event": "tool-started", "tool_call_id": "call-1"},
                    },
                }

            return aclosing(events())

    class FakeAgent(BaseAgent):
        """最小 BaseAgent 子类，固定返回 FakeGraph 以驱动协议测试。"""
        async def get_graph(self, *, context=None):
            """忽略上下文并返回每次新建的 FakeGraph。"""
            del context
            return FakeGraph()

    events = [
        event
        async for event in FakeAgent().stream_messages_with_state(
            ["hello"],
            input_context={"thread_id": "thread-1", "uid": "user-1"},
        )
    ]

    mode, (_message, metadata) = events[0]
    assert events[-1] == ("checkpoint", {"checkpoint": {"thread_id": "thread-1", "uid": "user-1"}})
    assert mode == "messages"
    assert metadata["stream_event"] == {
        "method": "messages",
        "namespace": ["model:abc"],
        "seq": 7,
        "timestamp": 1_777_000_123_456,
    }
    assert events[1] == (
        "stream_event",
        {
            "method": "tools",
            "namespace": ["tools:abc"],
            "seq": 8,
            "timestamp": 1_777_000_123_789,
            "data": {"event": "tool-started", "tool_call_id": "call-1"},
        },
    )

@pytest.mark.asyncio
async def test_stream_values_passes_runtime_config_to_graph():
    """stream_values 必须传递 thread_id/uid、递归上限与可选 callbacks/metadata/tags。"""
    captured = {}

    class Graph:
        """记录 astream 参数的假图。"""

        async def astream(self, graph_input, **kwargs):
            """保存输入与参数并产出一条状态更新。"""
            captured["input"] = graph_input
            captured.update(kwargs)
            yield {"messages": ["m1"]}

    class Agent(BaseAgent):
        """返回固定假图的 Agent 替身。"""

        async def get_graph(self, **_kwargs):
            """忽略上下文并返回假图。"""
            return Graph()

    values = [
        value
        async for value in Agent().stream_values(
            ["hello"],
            {"uid": "user-1", "thread_id": "thread-1"},
            callbacks=["cb"],
            metadata={"k": "v"},
            tags=["tag"],
        )
    ]

    assert values == [["m1"]]
    assert captured["input"] == {"messages": ["hello"]}
    assert captured["stream_mode"] == "values"
    assert captured["config"]["configurable"] == {"thread_id": "thread-1", "uid": "user-1"}
    assert captured["config"]["recursion_limit"] > 0
    assert captured["config"]["callbacks"] == ["cb"]
    assert captured["config"]["metadata"] == {"k": "v"}
    assert captured["config"]["tags"] == ["tag"]
