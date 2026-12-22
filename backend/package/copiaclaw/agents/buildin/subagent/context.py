"""内建子智能体的运行上下文定义。"""

from dataclasses import dataclass, field

from copiaclaw.agents.context import BaseContext


@dataclass(kw_only=True)
class SubAgentContext(BaseContext):
    """子智能体上下文：继承基础 Context，并携带父线程与子智能体运行态标记。"""

    parent_thread_id: str | None = field(
        default=None,
        metadata={"name": "父线程ID", "configurable": False, "hide": True},
    )
    is_subagent_runtime: bool = field(
        default=False,
        metadata={"name": "子智能体运行态", "configurable": False, "hide": True},
    )
