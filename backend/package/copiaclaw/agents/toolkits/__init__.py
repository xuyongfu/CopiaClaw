"""Agent 工具包聚合入口。

导入 buildin/debug 子包以触发 @tool 装饰器自动注册，并导出注册表与知识库工具获取接口。
"""
# toolkits 包

# 触发各模块的 @tool 装饰器执行，自动注册工具
from . import buildin, debug
from .kbs import get_common_kb_tools

# 工具获取函数
from .registry import (
    ToolExtraMetadata,
    get_all_extra_metadata,
    get_all_tool_instances,
    get_extra_metadata,
    tool,
)

__all__ = [
    "get_extra_metadata",
    "get_all_extra_metadata",
    "get_all_tool_instances",
    "ToolExtraMetadata",
    "tool",
    "get_common_kb_tools",
    # 触发各模块的 @tool 装饰器执行，自动注册工具
    "buildin",
    "debug",
]
