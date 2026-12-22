"""工具注册表 @tool 装饰器的单元测试。"""
from __future__ import annotations

from copiaclaw.agents.toolkits.registry import tool


def test_tool_decorator_sets_handle_tool_error():
    """测试通过 @tool 装饰器注册的工具是否自动设置了 handle_tool_error 为 True"""

    @tool(
        category="test",
        display_name="测试工具",
        description="这是一个单元测试工具",
    )
    def my_test_tool(arg: str) -> str:
        """示例注册工具，返回拼接后的问候语。"""
        return f"hello {arg}"

    assert my_test_tool.name == "my_test_tool"
    assert my_test_tool.handle_tool_error is True
