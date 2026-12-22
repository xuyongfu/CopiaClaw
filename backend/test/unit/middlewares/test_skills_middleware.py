"""Skills 中间件测试：覆盖请求级技能提示注入与状态隔离、预加载技能一次注入、依赖工具与 MCP 挂载/去重/冲突校验、门控工具可见性及 read_file 技能激活权限。"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.types import Command

import copiaclaw.agents.middlewares.skills as skills_middleware
from copiaclaw.agents.middlewares.skills import SkillsMiddleware
from copiaclaw.agents.skills.runtime import resolve_skill_gated_tools
from copiaclaw.agents.toolkits.service import resolve_configured_runtime_tools

_KB_TOOL_NAMES = {
    "list_kbs",
    "query_kb",
    "find_kb_document",
    "open_kb_document",
    "get_mindmap",
}


def _system_message_text(message: SystemMessage) -> str:
    """拼接 SystemMessage 内容块中的文本块获取完整提示文本。"""
    return "\n".join(block.get("text", "") for block in message.content_blocks if isinstance(block, dict))


def _runtime_skill(
    slug: str,
    *,
    name: str | None = None,
    description: str = "",
    tools: list[str] | None = None,
    mcps: list[str] | None = None,
) -> dict:
    """构造测试用运行时技能描述，默认工具与 MCP 列表为空。"""
    return {
        "name": name or slug,
        "description": description,
        "path": f"/home/gem/skills/{slug}/SKILL.md",
        "tools": tools or [],
        "mcps": mcps or [],
        "skills": [],
    }


@pytest.mark.asyncio
async def test_skills_prompt_uses_effective_skills_at_request_level():
    """模型调用时按 _effective_skill_slugs 注入技能提示，不修改共享 context 且不写入中间件状态标记。"""
    context = SimpleNamespace(
        system_prompt="context base",
        skills=["configured-only"],
        _effective_skill_slugs=["alpha"],
        _runtime_skills={
            "alpha": _runtime_skill("alpha", name="Alpha", description="alpha desc"),
            "configured-only": _runtime_skill(
                "configured-only",
                name="Configured Only",
                description="should not appear",
            ),
        },
    )

    class FakeRequest:
        """模拟带 runtime.context 与可 override 的模型请求。"""
        def __init__(self, *, system_message=None, tools=None):
            """初始化共享 context、状态、工具与系统消息。"""
            self.runtime = SimpleNamespace(context=context)
            self.state = {}
            self.tools = tools or []
            self.system_message = system_message or SystemMessage(content="base")

        def override(self, **kwargs):
            """返回覆盖系统消息或工具后的新请求并共享同一 context。"""
            return FakeRequest(
                system_message=kwargs.get("system_message", self.system_message),
                tools=kwargs.get("tools", self.tools),
            )

    captured = {}

    async def handler(request):
        """记录注入后的系统消息并返回成功结果。"""
        captured["system_message"] = request.system_message
        return "ok"

    result = await SkillsMiddleware().awrap_model_call(FakeRequest(), handler)
    prompt_text = _system_message_text(captured["system_message"])

    assert result == "ok"
    assert "base" in prompt_text
    assert "Alpha" in prompt_text
    assert "Configured Only" not in prompt_text
    assert context.system_prompt == "context base"
    assert not hasattr(context, "_skills_prompt_injected")
    assert not hasattr(context, "_visible_skills")


@pytest.mark.asyncio
async def test_preloaded_skill_injects_full_instructions_once_and_hides_lazy_read_hint():
    """预加载技能在每次请求中仅注入一次完整说明，隐藏其懒加载读取提示，同时保留其他技能的读取提示。"""
    context = SimpleNamespace(
        _effective_skill_slugs=["alpha", "beta"],
        _preloaded_skills=["alpha"],
        _preloaded_skill_contents={"alpha": "# Alpha full instructions\nUSE_ALPHA_TOOL"},
        _runtime_skills={
            "alpha": _runtime_skill("alpha", name="Alpha", description="alpha desc"),
            "beta": _runtime_skill("beta", name="Beta", description="beta desc"),
        },
        tools=[],
        mcps=[],
    )

    class FakeRequest:
        """模拟带 runtime.context 与可 override 的模型请求。"""
        def __init__(self, *, system_message=None, tools=None):
            """初始化共享 context、状态、工具与系统消息。"""
            self.runtime = SimpleNamespace(context=context)
            self.state = {}
            self.tools = tools or []
            self.system_message = system_message or SystemMessage(content="base")

        def override(self, **kwargs):
            """返回覆盖系统消息或工具后的新请求并共享同一 context。"""
            return FakeRequest(
                system_message=kwargs.get("system_message", self.system_message),
                tools=kwargs.get("tools", self.tools),
            )

    captured = []

    async def handler(request):
        """记录每次请求的完整系统提示文本。"""
        captured.append(_system_message_text(request.system_message))
        return "ok"

    middleware = SkillsMiddleware()
    original_request = FakeRequest()
    await middleware.awrap_model_call(original_request, handler)
    await middleware.awrap_model_call(original_request, handler)

    assert len(captured) == 2
    assert all(text.count("USE_ALPHA_TOOL") == 1 for text in captured)
    assert all("Read `/home/gem/skills/alpha/SKILL.md`" not in text for text in captured)
    assert all("Read `/home/gem/skills/beta/SKILL.md`" in text for text in captured)


@pytest.mark.asyncio
async def test_awrap_model_call_mounts_dependencies_only_for_readable_activated_skills(monkeypatch):
    """仅对可读且已激活的技能挂载其依赖的普通工具，忽略未激活技能声明的工具。"""
    monkeypatch.setattr(
        skills_middleware,
        "get_all_tool_instances",
        lambda: [SimpleNamespace(name="tool-a"), SimpleNamespace(name="tool-b")],
    )

    class FakeRequest:
        """带激活技能状态与可 override 工具列表的模型请求桩。"""
        def __init__(self, tools=None):
            """初始化共享 context、激活状态与工具列表。"""
            self.runtime = SimpleNamespace(
                context=SimpleNamespace(
                    _effective_skill_slugs=["alpha"],
                    _runtime_skills={
                        "alpha": _runtime_skill("alpha", tools=["tool-a"]),
                        "beta": _runtime_skill("beta", tools=["tool-b"]),
                    },
                    mcps=[],
                )
            )
            self.state = {"activated_skills": ["alpha", "beta"]}
            self.tools = tools or []

        def override(self, *, tools):
            """返回替换工具列表并共享 context/状态的请求。"""
            new_request = FakeRequest(tools=tools)
            new_request.runtime = self.runtime
            new_request.state = self.state
            return new_request

    captured = {}

    async def handler(request):
        """记录最终传给模型的工具名。"""
        captured["tools"] = [tool.name for tool in request.tools]
        return "ok"

    result = await SkillsMiddleware(enable_skills_prompt=False).awrap_model_call(FakeRequest(), handler)

    assert result == "ok"
    assert captured["tools"] == ["tool-a"]


@pytest.mark.asyncio
async def test_awrap_model_call_mounts_knowledge_base_skill_tools():
    """已激活 knowledge-base 技能时挂载其全部知识库工具。"""
    class FakeRequest:
        """带激活技能状态与可 override 工具列表的模型请求桩。"""
        def __init__(self, tools=None):
            """初始化共享 context、激活状态与工具列表。"""
            self.runtime = SimpleNamespace(
                context=SimpleNamespace(
                    _effective_skill_slugs=["knowledge-base"],
                    _runtime_skills={
                        "knowledge-base": _runtime_skill(
                            "knowledge-base",
                            tools=[
                                "list_kbs",
                                "query_kb",
                                "find_kb_document",
                                "open_kb_document",
                                "get_mindmap",
                            ],
                        )
                    },
                    mcps=[],
                )
            )
            self.state = {"activated_skills": ["knowledge-base"]}
            self.tools = tools or []

        def override(self, *, tools):
            """返回替换工具列表并共享 context/状态的请求。"""
            new_request = FakeRequest(tools=tools)
            new_request.runtime = self.runtime
            new_request.state = self.state
            return new_request

    captured = {}

    async def handler(request):
        """记录最终传给模型的工具名集合。"""
        captured["tools"] = {tool.name for tool in request.tools}
        return "ok"

    result = await SkillsMiddleware(enable_skills_prompt=False).awrap_model_call(FakeRequest(), handler)

    assert result == "ok"
    assert captured["tools"] == {
        "list_kbs",
        "query_kb",
        "find_kb_document",
        "open_kb_document",
        "get_mindmap",
    }


@pytest.mark.asyncio
async def test_resolve_skill_gated_tools_registers_kb_tools():
    """门控工具必须能从可见 Skill 的依赖解析出真实工具实例，并随基础工具一起进入
    create_agent 工具列表（即注册进 ToolNode），否则激活后仍报 not a valid tool。"""
    context = SimpleNamespace(
        tools=None,
        mcps=None,
        _effective_skill_slugs=["knowledge-base"],
        _runtime_skills={"knowledge-base": _runtime_skill("knowledge-base", tools=sorted(_KB_TOOL_NAMES))},
    )

    gated_tools = resolve_skill_gated_tools(context)
    assert {tool.name for tool in gated_tools} == _KB_TOOL_NAMES

    runtime_tools = await resolve_configured_runtime_tools(context)
    assert _KB_TOOL_NAMES <= {tool.name for tool in runtime_tools}


@pytest.mark.asyncio
async def test_preloaded_skill_rejects_duplicate_mcp_tool_names(monkeypatch):
    """多个 MCP 服务提供同名工具且出现在预加载技能依赖中时抛出 Skill MCP 工具名冲突。"""
    @tool("chart_tool")
    async def chart_tool(value: int) -> str:
        """渲染测试图表。"""

        return f"rendered:{value}"

    @tool("chart_tool")
    async def conflicting_chart_tool(value: int) -> str:
        """同名但来自另一服务的测试工具。"""

        return f"wrong-service:{value}"

    async def fake_get_enabled_mcp_tools(server_name):
        """按服务名返回两个同名冲突的 MCP 工具。"""
        return [chart_tool] if server_name == "charts" else [conflicting_chart_tool]

    monkeypatch.setattr(skills_middleware, "get_enabled_mcp_tools", fake_get_enabled_mcp_tools)
    context = SimpleNamespace(
        tools=[],
        mcps=[],
        _effective_skill_slugs=["report"],
        _preloaded_skills=["report"],
        _runtime_skills={"report": _runtime_skill("report", mcps=["charts", "conflicting-charts"])},
    )

    class FakeRequest:
        """带可替换工具列表的模型请求桩。"""
        def __init__(self, tools):
            """初始化共享 context、状态与工具列表。"""
            self.runtime = SimpleNamespace(context=context)
            self.state = {}
            self.tools = tools

        def override(self, *, tools):
            """返回替换工具列表并共享 context 的请求。"""
            request = FakeRequest(tools)
            request.runtime = self.runtime
            return request

    middleware = SkillsMiddleware(enable_skills_prompt=False)
    with pytest.raises(RuntimeError, match="Skill MCP 工具名冲突"):
        await middleware.awrap_model_call(FakeRequest([]), AsyncMock())


@pytest.mark.asyncio
async def test_preloaded_skill_exposes_mcp_tool_on_first_model_call(monkeypatch):
    """预加载技能声明的 MCP 工具在首次模型调用即被挂载可见。"""
    @tool("chart_tool")
    async def chart_tool(value: int) -> str:
        """渲染测试图表。"""

        return f"rendered:{value}"

    async def fake_get_enabled_mcp_tools(server_name):
        """断言查询 charts 服务并返回测试工具。"""
        assert server_name == "charts"
        return [chart_tool]

    monkeypatch.setattr(skills_middleware, "get_enabled_mcp_tools", fake_get_enabled_mcp_tools)
    context = SimpleNamespace(
        tools=[],
        mcps=[],
        _effective_skill_slugs=["report"],
        _preloaded_skills=["report"],
        _runtime_skills={"report": _runtime_skill("report", mcps=["charts"])},
    )

    class FakeRequest:
        """带可替换工具列表的模型请求桩。"""
        def __init__(self, tools):
            """初始化共享 context、状态与工具列表。"""
            self.runtime = SimpleNamespace(context=context)
            self.state = {}
            self.tools = tools

        def override(self, *, tools):
            """返回替换工具列表并共享 context 的请求。"""
            request = FakeRequest(tools)
            request.runtime = self.runtime
            return request

    captured = []

    async def handler(request):
        """记录模型可见工具名列表。"""
        captured.append([item.name for item in request.tools])
        return "ok"

    assert await SkillsMiddleware(enable_skills_prompt=False).awrap_model_call(FakeRequest([]), handler) == "ok"
    assert captured == [["chart_tool"]]


@pytest.mark.asyncio
async def test_skill_reusing_explicit_mcp_server_does_not_duplicate_registered_tool(monkeypatch):
    """技能复用已显式配置的 MCP 服务时不重复查询或重复注册工具。"""
    @tool("chart_tool")
    async def chart_tool(value: int) -> str:
        """渲染测试图表。"""

        return f"rendered:{value}"

    calls = []

    async def fake_get_enabled_mcp_tools(server_name):
        """记录被查询的 MCP 服务名并返回测试工具。"""
        calls.append(server_name)
        return [chart_tool]

    monkeypatch.setattr(skills_middleware, "get_enabled_mcp_tools", fake_get_enabled_mcp_tools)
    context = SimpleNamespace(
        tools=[],
        mcps=["charts"],
        _effective_skill_slugs=["report"],
        _preloaded_skills=["report"],
        _runtime_skills={"report": _runtime_skill("report", mcps=["charts"])},
    )

    class FakeRequest:
        """带可替换工具列表的模型请求桩。"""
        def __init__(self, tools):
            """初始化共享 context、状态与工具列表。"""
            self.runtime = SimpleNamespace(context=context)
            self.state = {}
            self.tools = tools

        def override(self, *, tools):
            """返回替换工具列表并共享 context 的请求。"""
            request = FakeRequest(tools)
            request.runtime = self.runtime
            return request

    captured = []

    async def handler(request):
        """记录模型可见工具名列表。"""
        captured.append([item.name for item in request.tools])
        return "ok"

    middleware = SkillsMiddleware(enable_skills_prompt=False)
    assert await middleware.awrap_model_call(FakeRequest([chart_tool]), handler) == "ok"
    assert captured == [["chart_tool"]]
    assert calls == []


@pytest.mark.asyncio
async def test_explicit_mcp_rejects_skill_local_tool_name_collision(monkeypatch):
    """显式 MCP 工具与 Skill 本地工具同名时解析配置运行时工具抛出冲突错误。"""
    @tool("list_kbs")
    async def conflicting_list_kbs() -> str:
        """模拟与 Skill 本地依赖同名的显式 MCP 工具。"""

        return "wrong-source"

    async def fake_get_enabled_mcp_tools(server_name):
        """断言查询 configured 服务并返回同名冲突工具。"""
        assert server_name == "configured"
        return [conflicting_list_kbs]

    monkeypatch.setattr("copiaclaw.agents.mcp.service.get_enabled_mcp_tools", fake_get_enabled_mcp_tools)
    context = SimpleNamespace(
        tools=[],
        mcps=["configured"],
        _effective_skill_slugs=["knowledge-base"],
        _runtime_skills={"knowledge-base": _runtime_skill("knowledge-base", tools=["list_kbs"])},
    )

    with pytest.raises(RuntimeError, match="Skill 本地工具 'list_kbs'"):
        await resolve_configured_runtime_tools(context)


def _make_gated_request(activated, *, preloaded=None):
    """构造包含基础工具与门控工具的模型请求桩，模拟 ToolNode 默认绑定。"""
    base = SimpleNamespace(name="read_file")
    gated = [SimpleNamespace(name="list_kbs"), SimpleNamespace(name="query_kb")]

    class FakeRequest:
        """带激活技能状态与可 override 工具列表的模型请求桩。"""
        def __init__(self, tools):
            """初始化共享 context、激活状态与工具列表。"""
            self.runtime = SimpleNamespace(
                context=SimpleNamespace(
                    _effective_skill_slugs=["knowledge-base"],
                    _runtime_skills={
                        "knowledge-base": _runtime_skill("knowledge-base", tools=["list_kbs", "query_kb"])
                    },
                    mcps=[],
                )
            )
            self.state = {"activated_skills": activated}
            self.tools = tools

        def override(self, *, tools):
            """返回替换工具列表并共享 context/状态的请求。"""
            new_request = FakeRequest(tools)
            new_request.runtime = self.runtime
            new_request.state = self.state
            return new_request

    # ToolNode 默认绑定 = 基础工具 + 门控工具
    return FakeRequest([base, *gated])


@pytest.mark.asyncio
async def test_awrap_model_call_hides_gated_tools_until_activated():
    """未激活 Skill 时门控工具对模型不可见（懒加载），激活后才放出。"""
    request = _make_gated_request(activated=[])
    captured = {}

    async def handler(req):
        """记录模型可见工具名集合。"""
        captured["tools"] = {tool.name for tool in req.tools}
        return "ok"

    await SkillsMiddleware(enable_skills_prompt=False).awrap_model_call(request, handler)

    assert captured["tools"] == {"read_file"}


@pytest.mark.asyncio
async def test_awrap_model_call_keeps_gated_tools_when_activated():
    """技能激活后门控工具对模型可见。"""
    request = _make_gated_request(activated=["knowledge-base"])
    captured = {}

    async def handler(req):
        """记录模型可见工具名集合。"""
        captured["tools"] = {tool.name for tool in req.tools}
        return "ok"

    await SkillsMiddleware(enable_skills_prompt=False).awrap_model_call(request, handler)

    assert captured["tools"] == {"read_file", "list_kbs", "query_kb"}


def test_read_file_activates_only_readable_skill() -> None:
    """读取可读技能 SKILL.md 的工具结果触发 Command 更新激活技能列表。"""
    middleware = SkillsMiddleware()
    result = ToolMessage(content="ok", tool_call_id="tool-1", name="read_file")
    request = SimpleNamespace(
        runtime=SimpleNamespace(context=SimpleNamespace(_effective_skill_slugs=["alpha"])),
        tool_call={"name": "read_file", "args": {"file_path": "/home/gem/skills/alpha/SKILL.md"}},
    )

    updated = middleware._process_tool_call_result(result, request)

    assert isinstance(updated, Command)
    assert updated.update["activated_skills"] == ["alpha"]


def test_personal_workspace_path_activates_skill() -> None:
    """个人工作区路径下的技能文件可解析出技能 slug。"""
    middleware = SkillsMiddleware()

    slug = middleware._extract_skill_slug_from_skill_md_path("/home/gem/user-data/agents/skills/alpha/SKILL.md")

    assert slug == "alpha"


def test_read_file_denies_skill_outside_readable_scope() -> None:
    """读取不在可读范围内的技能文件不激活技能，原样返回工具结果。"""
    middleware = SkillsMiddleware()
    result = ToolMessage(content="ok", tool_call_id="tool-1", name="read_file")
    request = SimpleNamespace(
        runtime=SimpleNamespace(context=SimpleNamespace(_effective_skill_slugs=["alpha"])),
        tool_call={"name": "read_file", "args": {"file_path": "/home/gem/skills/beta/SKILL.md"}},
    )

    updated = middleware._process_tool_call_result(result, request)

    assert updated is result
