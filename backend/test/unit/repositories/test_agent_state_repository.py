"""AgentStateRepository 单元测试：覆盖 canonical graph checkpoint 读写配置与 checkpointer 前置校验。"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from copiaclaw.repositories.agent_state_repository import AgentStateRepository


class _Graph:
    """记录 aget_state/aupdate_state 调用参数的假 CompiledStateGraph。"""
    def __init__(self):
        """初始化伪 checkpointer 对象与事件记录列表。"""
        self.checkpointer = object()
        self.events: list[tuple] = []

    async def aget_state(self, config):
        """记录读取配置并返回带 messages 的 state 对象。"""
        self.events.append(("read", config))
        return SimpleNamespace(values={"messages": ["hello"]})

    async def aupdate_state(self, config, values):
        """记录写入配置与 values。"""
        self.events.append(("write", config, values))


@pytest.mark.unit
@pytest.mark.asyncio
async def test_reads_and_updates_through_canonical_graph() -> None:
    """验证读取与更新均通过 graph 的 canonical checkpoint API，并使用 uid/thread_id 组成的 configurable 配置。"""
    graph = _Graph()
    repository = AgentStateRepository(graph, uid="user-1", thread_id="thread-1")

    values = await repository.get_values()

    await repository.update({"token_usage": {"summary_active": True}})

    config = {"configurable": {"uid": "user-1", "thread_id": "thread-1"}}
    assert values == {"messages": ["hello"]}
    assert graph.events == [
        ("read", config),
        ("write", config, {"token_usage": {"summary_active": True}}),
    ]


@pytest.mark.unit
def test_rejects_graph_without_checkpointer() -> None:
    """验证构造时缺少 checkpointer 的 graph 会被拒绝。"""
    graph = SimpleNamespace(checkpointer=None)

    with pytest.raises(ValueError, match="requires a graph with checkpointer"):
        AgentStateRepository(graph, uid="user-1", thread_id="thread-1")
