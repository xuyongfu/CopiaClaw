"""ChatBot Agent 的运行时上下文定义。"""

from dataclasses import dataclass, field

from copiaclaw.agents.context import BaseContext


@dataclass(kw_only=True)
class ChatBotContext(BaseContext):
    """ChatBot 运行上下文：在 BaseContext 上增加可配置的 `subagents` 列表。

    `subagents` 为 None 表示启用当前用户可见的全部子智能体；字段 metadata 用于前端
    配置项描述。
    """

    subagents: list[str] | None = field(
        default=None,
        metadata={
            "name": "子智能体",
            "options": [],
            "description": "可选子智能体列表，为空表示启用当前用户可见的全部子智能体。",
            "type": "list",
            "kind": "subagents",
        },
    )
