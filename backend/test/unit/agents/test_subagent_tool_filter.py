"""覆盖子智能体工具过滤契约：按审批模式过滤模型可见工具、隐藏配置选项、不向 ToolNode 注册禁用工具，并在工具执行边界拒绝禁用调用。"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from deepagents.backends import StateBackend
from copiaclaw.agents.backends import create_agent_filesystem_middleware
from copiaclaw.agents.buildin.subagent import graph as subagent_graph


class _Request:
    """模拟模型调用中间件的请求对象，提供可覆盖的工具列表。"""
    def __init__(self, tools):
        """保存请求携带的工具列表。"""
        self.tools = tools

    def override(self, **kwargs):
        """返回替换指定字段后的新请求，本实现只更新 tools。"""
        return _Request(kwargs.get("tools", self.tools))


def test_filter_disabled_tools_keeps_allowed_tools_order():
    """过滤后只保留未禁用工具，且维持原始工具顺序（兼容对象与 dict 工具）。"""
    tools = [
        SimpleNamespace(name="search"),
        SimpleNamespace(name="present_artifacts"),
        {"name": "ask_user_question"},
        SimpleNamespace(name="install_skill"),
        SimpleNamespace(name="calculator"),
    ]

    filtered = subagent_graph._filter_disabled_tools(tools, subagent_graph._disabled_tools_for("default"))

    assert [subagent_graph._tool_name(tool) for tool in filtered] == ["search", "calculator"]


def test_filter_disabled_tools_removes_sensitive_backend_tools_only_in_default_mode():
    """默认审批模式隐藏 write_file/edit_file/execute 等敏感 backend 工具；always_trust 模式只隐藏始终禁用项并保留这些工具。"""
    tools = [
        SimpleNamespace(name="read_file"),
        SimpleNamespace(name="write_file"),
        SimpleNamespace(name="edit_file"),
        SimpleNamespace(name="execute"),
    ]

    default_mode_filtered = subagent_graph._filter_disabled_tools(tools, subagent_graph._disabled_tools_for("default"))
    assert [subagent_graph._tool_name(tool) for tool in default_mode_filtered] == ["read_file"]

    always_trust_filtered = subagent_graph._filter_disabled_tools(
        tools, subagent_graph._disabled_tools_for("always_trust")
    )
    assert [subagent_graph._tool_name(tool) for tool in always_trust_filtered] == [
        "read_file",
        "write_file",
        "edit_file",
        "execute",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_subagent_tool_filter_middleware_filters_before_handler(use_async: bool):
    """同步与异步模型调用路径都在 handler 前替换 request.tools，过滤掉 present_artifacts/ask_user_question 等禁用项。"""
    middleware = subagent_graph._SubAgentToolFilterMiddleware()
    seen = {}

    async def async_handler(request):
        """记录异步路径实际交给 handler 的工具列表并返回固定结果。"""
        seen["tools"] = request.tools
        return "ok"

    def sync_handler(request):
        """记录同步路径实际交给 handler 的工具列表并返回固定结果。"""
        seen["tools"] = request.tools
        return "ok"

    request = _Request(
        [
            SimpleNamespace(name="present_artifacts"),
            {"name": "ask_user_question"},
            SimpleNamespace(name="allowed_tool"),
        ]
    )
    if use_async:
        result = await middleware.awrap_model_call(request, async_handler)
    else:
        result = middleware.wrap_model_call(request, sync_handler)

    assert result == "ok"
    assert [subagent_graph._tool_name(tool) for tool in seen["tools"]] == ["allowed_tool"]


@pytest.mark.asyncio
async def test_subagent_get_info_hides_disabled_tool_options(monkeypatch):
    """SubAgentBackend.get_info 从可配置工具选项中剔除始终禁用的子智能体工具，避免 UI 暴露不可选项。"""
    async def get_info(_self, **_kwargs):
        """返回包含混合启用与禁用工具选项的伪造基础后端信息，供 SubAgentBackend 过滤。"""
        return {
            "metadata": {},
            "configurable_items": {
                "tools": {
                    "options": [
                        {"key": "present_artifacts", "name": "展示交付物"},
                        {"key": "allowed_tool", "name": "Allowed"},
                        {"key": "ask_user_question", "name": "向用户提问"},
                        {"key": "install_skill", "name": "安装技能"},
                    ]
                }
            },
        }

    monkeypatch.setattr(subagent_graph.BaseAgent, "get_info", get_info)

    info = await subagent_graph.SubAgentBackend().get_info()

    assert [option["key"] for option in info["configurable_items"]["tools"]["options"]] == ["allowed_tool"]


class _ToolCallRequest:
    """模拟工具调用中间件的请求对象，携带工具名与调用 id。"""
    def __init__(self, name: str, call_id: str = "call_1"):
        """构造包含 tool_call 字典的请求。"""
        self.tool_call = {"name": name, "args": {}, "id": call_id}


def test_filesystem_middleware_does_not_register_disabled_tools_in_default_mode():
    """默认模式下敏感工具必须不进入 ToolNode，否则隐藏只是对模型不可见。"""
    backend = StateBackend()

    default_mode = create_agent_filesystem_middleware(
        backend=backend, disabled_tools=subagent_graph._disabled_tools_for("default")
    )
    default_mode_names = {tool.name for tool in default_mode.tools}
    assert {"write_file", "edit_file", "execute"}.isdisjoint(default_mode_names)
    assert "read_file" in default_mode_names

    always_trust = create_agent_filesystem_middleware(
        backend=backend, disabled_tools=subagent_graph._disabled_tools_for("always_trust")
    )
    assert {"write_file", "edit_file", "execute"} <= {tool.name for tool in always_trust.tools}


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_subagent_tool_filter_middleware_denies_disabled_tool_execution(use_async: bool):
    """隐藏的工具即使被再次调用（续跑历史、补全或幻觉）也必须在执行前拒绝。"""
    middleware = subagent_graph._SubAgentToolFilterMiddleware("default")
    executed = []

    async def async_handler(request):
        """记录异步执行到的工具名并返回固定结果。"""
        executed.append(request.tool_call["name"])
        return "executed"

    def sync_handler(request):
        """记录同步执行到的工具名并返回固定结果。"""
        executed.append(request.tool_call["name"])
        return "executed"

    request = _ToolCallRequest("write_file")
    if use_async:
        result = await middleware.awrap_tool_call(request, async_handler)
    else:
        result = middleware.wrap_tool_call(request, sync_handler)

    assert executed == []
    assert result.status == "error"
    assert result.tool_call_id == "call_1"
    assert "write_file" in result.content


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_subagent_tool_filter_middleware_allows_enabled_tool_execution(use_async: bool):
    """已启用工具在同步与异步执行路径都应透传给 handler 并原样返回结果。"""
    middleware = subagent_graph._SubAgentToolFilterMiddleware("default")
    executed = []

    async def async_handler(request):
        """记录异步执行到的工具名并返回固定结果。"""
        executed.append(request.tool_call["name"])
        return "executed"

    def sync_handler(request):
        """记录同步执行到的工具名并返回固定结果。"""
        executed.append(request.tool_call["name"])
        return "executed"

    request = _ToolCallRequest("read_file")
    if use_async:
        result = await middleware.awrap_tool_call(request, async_handler)
    else:
        result = middleware.wrap_tool_call(request, sync_handler)

    assert executed == ["read_file"]
    assert result == "executed"


@pytest.mark.asyncio
async def test_subagent_tool_filter_middleware_allows_sensitive_tools_in_always_trust():
    """always_trust 模式下敏感工具允许执行，不被默认模式禁用集合拦截。"""
    middleware = subagent_graph._SubAgentToolFilterMiddleware("always_trust")
    executed = []

    async def handler(request):
        """记录工具调用名并返回固定结果。"""
        executed.append(request.tool_call["name"])
        return "executed"

    result = await middleware.awrap_tool_call(_ToolCallRequest("write_file"), handler)

    assert executed == ["write_file"]
    assert result == "executed"
