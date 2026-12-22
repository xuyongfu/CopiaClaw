"""定义智能体的状态结构。"""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain.agents import AgentState


def merge_artifacts(existing: list[str] | None, new: list[str] | None) -> list[str]:
    """合并 artifact 文件路径，同时保持顺序并去除重复项。"""
    if existing is None:
        return new or []
    if new is None:
        return existing
    return list(dict.fromkeys(existing + new))


class BaseState(AgentState):
    """CopiaClaw 智能体共享的状态字段。"""

    artifacts: Annotated[list[str], merge_artifacts]


class AgentStatePayload(TypedDict):
    """前端消费的序列化智能体状态负载。"""

    todos: list
    files: dict
    artifacts: list[str]
    subagent_runs: list[dict]
    token_usage: dict | None
