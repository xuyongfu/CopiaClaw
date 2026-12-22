"""覆盖 Agent Context 的权限过滤与资源规范化契约：按角色隐藏或剔除配置字段、计算资源选项，以及在运行时清洗资源并为缺失用户清空授权状态。"""
from __future__ import annotations

import importlib
import sys
import types
from dataclasses import dataclass, field

import pytest
from copiaclaw.knowledge.read_models import KnowledgeBaseSummary


def _knowledge_summary(kb_id: str) -> KnowledgeBaseSummary:
    """构造供资源选项与规范化测试使用的知识库摘要对象。"""
    return KnowledgeBaseSummary(
        kb_id=kb_id,
        name=kb_id,
        description=None,
        kb_type="milvus",
        embedding_model_spec=None,
        llm_model_spec=None,
        query_params={},
        additional_params={},
        share_config={"version": 2, "read_scope": None, "manage_scope": None},
        created_by=None,
        created_at=None,
    )


def _load_context_module():
    """导入被测 copiaclaw.agents.context 模块，供测试读取类与函数并通过 monkeypatch 注入依赖。"""
    return importlib.import_module("copiaclaw.agents.context")


context_module = _load_context_module()
BaseContext = context_module.BaseContext
filter_config_by_role = context_module.filter_config_by_role
normalize_agent_context_config = context_module.normalize_agent_context_config


@dataclass(kw_only=True)
class ChatBotContext(BaseContext):
    """声明 subagents 资源字段的测试聊天上下文 schema。"""
    subagents: list[str] | None = field(default=None, metadata={"kind": "subagents"})


@dataclass
class SuperAdminOnlyContext(BaseContext):
    """包含 superadmin 专属配置项的测试上下文 schema，用于验证角色可见性与字段过滤。"""
    secret_setting: str = field(default="hidden", metadata={"name": "Secret", "auth": "superadmin"})


def test_get_configurable_items_filters_admin_fields_for_user():
    """普通用户的可配置项只暴露普通字段（如 system_prompt 与 preload_skills 默认值/类型），管理员专属摘要与执行步数配置不可见。"""
    items = BaseContext.get_configurable_items(user_role="user")

    assert "system_prompt" in items
    assert items["preload_skills"]["default"] == []
    assert items["preload_skills"]["kind"] == "skills"
    assert "summary_threshold" not in items
    assert "summary_keep_messages" not in items
    assert "summary_prompt" not in items
    assert "summary_tool_result_token_limit" not in items
    assert "max_execution_steps" not in items


def test_get_configurable_items_allows_admin_and_superadmin_fields():
    """admin 可见 admin 级摘要与执行步数字段，superadmin 额外可见 superadmin 专属字段。"""
    admin_items = BaseContext.get_configurable_items(user_role="admin")
    superadmin_items = SuperAdminOnlyContext.get_configurable_items(user_role="superadmin")

    assert "summary_threshold" in admin_items
    assert "summary_keep_messages" in admin_items
    assert "summary_prompt" in admin_items
    assert "summary_tool_result_token_limit" in admin_items
    assert "max_execution_steps" in admin_items
    assert "secret_setting" in superadmin_items


def test_filter_config_by_role_removes_unauthorized_context_values():
    """普通用户过滤会剔除超出 schema 声明或无权限的 context 字段，同时保留其他配置且不修改原始输入。"""
    config_json = {
        "context": {
            "system_prompt": "visible",
            "summary_threshold": 10,
            "summary_keep_messages": 8,
            "summary_prompt": "custom summary",
            "summary_tool_result_token_limit": 500,
            "max_execution_steps": 50,
            "secret_setting": "nope",
        },
        "other": {"keep": True},
    }

    filtered = filter_config_by_role(config_json, "user", context_schema=SuperAdminOnlyContext)

    assert filtered == {"context": {"system_prompt": "visible"}, "other": {"keep": True}}
    assert config_json["context"]["summary_threshold"] == 10


def test_filter_config_by_role_keeps_admin_context_values_for_admin():
    """admin 角色保留 admin 级 context 字段，剔除 schema 未声明字段与 superadmin 专属字段。"""
    filtered = filter_config_by_role(
        {
            "context": {
                "summary_threshold": 10,
                "summary_keep_messages": 8,
                "summary_prompt": "custom summary",
                "summary_tool_result_token_limit": 500,
                "summary_l2_trigger_ratio": 0.4,
                "max_execution_steps": 50,
                "secret_setting": "nope",
            }
        },
        "admin",
        context_schema=SuperAdminOnlyContext,
    )

    assert filtered == {
        "context": {
            "summary_threshold": 10,
            "summary_keep_messages": 8,
            "summary_prompt": "custom summary",
            "summary_tool_result_token_limit": 500,
            "max_execution_steps": 50,
        }
    }


@pytest.mark.asyncio
async def test_resolve_agent_resource_options_empty_fields_loads_nothing(monkeypatch):
    """请求的资源字段为空集合时直接返回空字典，不得惰性导入或查询任何资源后端。"""
    async def fail_if_loaded(*_args, **_kwargs):
        """模拟被错误调用时的资源加载函数，调用即触发断言失败。"""
        raise AssertionError("empty resource_fields should not load resources")

    monkeypatch.setitem(
        sys.modules,
        "copiaclaw.knowledge.runtime",
        types.SimpleNamespace(knowledge_base=types.SimpleNamespace(get_databases_by_user=fail_if_loaded)),
    )

    assert await context_module.resolve_agent_resource_options(set(), db=object(), user=object()) == {}


@pytest.mark.asyncio
async def test_normalize_agent_context_config_expands_null_and_filters_explicit_lists(monkeypatch):
    """规范化 context：null 资源展开为全部可用项、显式列表去重并过滤不可用项、空 skills 保持为空、空 subagents 展开为全部可见项，按角色移除 admin 字段，且 preload_skills 仅保留已选 skills。"""
    async def fake_get_databases_by_user(_user):
        """返回两个可用知识库供资源展开与过滤断言。"""
        return [_knowledge_summary("kb-a"), _knowledge_summary("kb-b")]

    async def fake_get_all_mcp_servers(_db):
        """返回两个 MCP 服务定义供 MCP 选项测试。"""
        return [
            types.SimpleNamespace(slug="mcp-a", name="MCP A", description="", enabled=True),
            types.SimpleNamespace(slug="mcp-b", name="MCP B", description="", enabled=True),
        ]

    async def fake_get_enabled_mcp_server_slugs(*, db=None):
        """仅启用 mcp-a，用于断言展开结果只包含已启用 slug。"""
        del db
        return ["mcp-a"]

    async def fake_list_skills(_db, _user):
        """返回两个可访问 Skill 供 skill 过滤断言。"""
        return [
            types.SimpleNamespace(slug="skill-a", name="Skill A", description=""),
            types.SimpleNamespace(slug="skill-b", name="Skill B", description=""),
        ]

    class FakeAgentRepository:
        """向规范化测试提供固定可见子智能体列表的假仓库。"""
        def __init__(self, _db):
            """接受数据库会话但不使用。"""
            pass

        async def list_visible_subagents(self, *, user):
            """断言查询用户 uid，并返回两个可见子智能体。"""
            assert user.uid == "u1"
            return [
                types.SimpleNamespace(slug="research-agent", name="Research", description=""),
                types.SimpleNamespace(slug="critique-agent", name="Critique", description=""),
            ]

    monkeypatch.setitem(
        sys.modules,
        "copiaclaw.agents.toolkits.service",
        types.SimpleNamespace(
            get_tool_metadata=lambda category=None: [
                {"slug": "ask_user_question", "name": "Ask User", "description": ""},
                {"slug": "web_search", "name": "Web Search", "description": ""},
            ]
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "copiaclaw.knowledge.runtime",
        types.SimpleNamespace(knowledge_base=types.SimpleNamespace(get_databases_by_user=fake_get_databases_by_user)),
    )
    monkeypatch.setitem(
        sys.modules,
        "copiaclaw.agents.mcp.service",
        types.SimpleNamespace(
            get_all_mcp_servers=fake_get_all_mcp_servers,
            get_enabled_mcp_server_slugs=fake_get_enabled_mcp_server_slugs,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "copiaclaw.agents.skills.service",
        types.SimpleNamespace(list_accessible_skills=fake_list_skills),
    )
    monkeypatch.setitem(
        sys.modules,
        "copiaclaw.repositories.agent_repository",
        types.SimpleNamespace(AgentRepository=FakeAgentRepository),
    )

    normalized = await normalize_agent_context_config(
        {
            "tools": None,
            "knowledges": ["kb-b", "missing", "kb-b"],
            "mcps": None,
            "skills": [],
            "preload_skills": ["skill-a"],
            "subagents": ["research-agent", "missing"],
            "summary_threshold": 10,
            "summary_keep_messages": 8,
            "summary_prompt": "custom summary",
            "summary_tool_result_token_limit": 500,
            "summary_l2_trigger_ratio": 0.4,
            "max_execution_steps": 50,
        },
        db=object(),
        user=types.SimpleNamespace(role="user", uid="u1", department_id=None),
        context_schema=ChatBotContext,
    )

    assert normalized["tools"] == ["ask_user_question", "web_search"]
    assert normalized["knowledges"] == ["kb-b"]
    assert normalized["mcps"] == ["mcp-a"]
    assert normalized["skills"] == []
    assert normalized["preload_skills"] == []
    assert normalized["subagents"] == ["research-agent"]
    assert "summary_threshold" not in normalized
    assert "summary_keep_messages" not in normalized
    assert "summary_prompt" not in normalized
    assert "summary_tool_result_token_limit" not in normalized
    assert "summary_l2_trigger_ratio" not in normalized
    assert "max_execution_steps" not in normalized

    empty_subagents_normalized = await normalize_agent_context_config(
        {"tools": [], "knowledges": [], "mcps": [], "skills": [], "subagents": []},
        db=object(),
        user=types.SimpleNamespace(role="user", uid="u1", department_id=None),
        context_schema=ChatBotContext,
    )

    assert empty_subagents_normalized["subagents"] == ["research-agent", "critique-agent"]

    preloaded_normalized = await normalize_agent_context_config(
        {
            "tools": [],
            "knowledges": [],
            "mcps": [],
            "skills": ["skill-a"],
            "preload_skills": ["skill-b", "skill-a", "skill-a", "missing"],
            "subagents": ["research-agent"],
        },
        db=object(),
        user=types.SimpleNamespace(role="user", uid="u1", department_id=None),
        context_schema=ChatBotContext,
    )

    assert preloaded_normalized["skills"] == ["skill-a"]
    assert preloaded_normalized["preload_skills"] == ["skill-a"]


@pytest.mark.asyncio
async def test_prepare_agent_runtime_context_filters_resources_and_derives_runtime_scope(monkeypatch):
    """准备运行上下文时清洗配置资源、加载可见知识库与 Skill 运行时 scope，并将 effective 与预加载信息写回上下文字段。"""
    async def fake_get_databases_by_user(_user):
        """返回两个可用知识库供运行时上下文测试。"""
        return [_knowledge_summary("kb-a"), _knowledge_summary("kb-b")]

    async def fake_get_all_mcp_servers(_db):
        """返回单个已启用的 MCP 服务定义。"""
        return [types.SimpleNamespace(slug="mcp-a", name="MCP A", description="", enabled=True)]

    async def fake_get_enabled_mcp_server_slugs(*, db=None):
        """返回已启用 MCP slug 列表。"""
        del db
        return ["mcp-a"]

    async def fake_list_skills(_db, _user):
        """返回两个可访问 Skill 供运行时解析测试。"""
        return [
            types.SimpleNamespace(slug="skill-a", name="Skill A", description=""),
            types.SimpleNamespace(slug="skill-b", name="Skill B", description=""),
        ]

    async def fake_resolve_visible_knowledge_bases(context):
        """断言上下文知识库已先过滤为 kb-a，并写回可见知识库摘要。"""
        assert context.knowledges == ["kb-a"]
        context._visible_knowledge_bases = [{"slug": "kb-a", "name": "Docs A"}]
        return context._visible_knowledge_bases

    async def fake_resolve_runtime_skills_for_context(
        context,
        *,
        db=None,
        user=None,
    ):
        """断言上下文与用户已规范化，返回含 skill-a/skill-b 依赖闭包的运行时 scope。"""
        del db
        assert user.uid == "u1"
        assert context.skills == ["skill-a"]
        assert context.preload_skills == ["skill-a"]
        return {
            "context_skills": ["skill-a"],
            "context_preload_skills": ["skill-a"],
            "effective_skills": ["skill-a", "skill-b"],
            "runtime_skills": {
                "skill-a": {
                    "name": "Skill A",
                    "description": "",
                    "path": "/home/gem/skills/skill-a/SKILL.md",
                    "tools": [],
                    "mcps": [],
                    "skills": ["skill-b"],
                }
            },
            "preloaded_skills": ["skill-a", "skill-b"],
            "preloaded_skill_contents": {"skill-a": "# Skill A", "skill-b": "# Skill B"},
        }

    class FakeSessionContext:
        """提供空异步上下文管理器的假 PostgreSQL 会话，隔离真实数据库。"""
        async def __aenter__(self):
            """进入会话上下文并返回占位对象。"""
            return object()

        async def __aexit__(self, exc_type, exc, tb):
            """退出会话上下文且不抑制异常。"""
            return None

    class FakeSystemOptions:
        """返回固定默认模型的假系统选项服务。"""
        async def get(self, _db=None):
            """忽略可选数据库参数并返回默认模型配置。"""
            return {"default_model": "fake-model"}

    context_module = _load_context_module()
    monkeypatch.setattr(context_module, "system_options", FakeSystemOptions())

    class FakeUserRepository:
        """按 uid 返回固定用户资料的假用户仓库，用于验证查询参数。"""
        async def get_by_uid_with_db(self, _db, uid):
            """断言请求 uid 并返回普通用户对象。"""
            assert uid == "u1"
            return types.SimpleNamespace(role="user", uid="u1", department_id=None)

    class FakeAgentRepository:
        """返回固定子智能体列表的假 Agent 仓库。"""
        def __init__(self, _db):
            """接受数据库会话但不使用。"""
            pass

        async def list_visible_subagents(self, *, user):
            """断言查询用户 uid 并返回单个可见子智能体。"""
            assert user.uid == "u1"
            return [types.SimpleNamespace(slug="research-agent", name="Research", description="")]

    monkeypatch.setitem(
        sys.modules,
        "copiaclaw.agents.backends.knowledge_base_backend",
        types.SimpleNamespace(resolve_visible_knowledge_bases_for_context=fake_resolve_visible_knowledge_bases),
    )
    monkeypatch.setitem(
        sys.modules,
        "copiaclaw.agents.skills.runtime",
        types.SimpleNamespace(
            resolve_runtime_skills_for_context=fake_resolve_runtime_skills_for_context,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "copiaclaw.repositories.user_repository",
        types.SimpleNamespace(UserRepository=FakeUserRepository),
    )
    monkeypatch.setitem(
        sys.modules,
        "copiaclaw.storage.postgres.manager",
        types.SimpleNamespace(pg_manager=types.SimpleNamespace(get_async_session_context=lambda: FakeSessionContext())),
    )
    monkeypatch.setitem(
        sys.modules,
        "copiaclaw.agents.toolkits.service",
        types.SimpleNamespace(
            get_tool_metadata=lambda category=None: [
                {"slug": "ask_user_question", "name": "Ask User", "description": ""}
            ]
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "copiaclaw.knowledge.runtime",
        types.SimpleNamespace(knowledge_base=types.SimpleNamespace(get_databases_by_user=fake_get_databases_by_user)),
    )
    monkeypatch.setitem(
        sys.modules,
        "copiaclaw.agents.mcp.service",
        types.SimpleNamespace(
            get_all_mcp_servers=fake_get_all_mcp_servers,
            get_enabled_mcp_server_slugs=fake_get_enabled_mcp_server_slugs,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "copiaclaw.agents.skills.service",
        types.SimpleNamespace(list_accessible_skills=fake_list_skills),
    )
    monkeypatch.setitem(
        sys.modules,
        "copiaclaw.repositories.agent_repository",
        types.SimpleNamespace(AgentRepository=FakeAgentRepository),
    )
    context = ChatBotContext(
        uid="u1",
        tools=["ask_user_question", "missing"],
        knowledges=["kb-a", "missing"],
        mcps=None,
        skills=["skill-a", "missing"],
        preload_skills=["skill-a", "missing"],
        subagents=[],
    )

    prepared = await context_module.prepare_agent_runtime_context(context)

    assert prepared.tools == ["ask_user_question"]
    assert prepared.knowledges == ["kb-a"]
    assert prepared.mcps == ["mcp-a"]
    assert prepared.skills == ["skill-a"]
    assert prepared.preload_skills == ["skill-a"]
    assert prepared.subagents == ["research-agent"]
    assert prepared._visible_knowledge_bases == [{"slug": "kb-a", "name": "Docs A"}]
    assert prepared._effective_skill_slugs == ["skill-a", "skill-b"]
    assert prepared._runtime_skills["skill-a"]["name"] == "Skill A"
    assert prepared._runtime_skills["skill-a"]["skills"] == ["skill-b"]
    assert prepared._preloaded_skills == ["skill-a", "skill-b"]


@pytest.mark.asyncio
async def test_prepare_agent_runtime_context_clears_resources_for_missing_user(monkeypatch):
    """用户不存在时运行上下文必须清空资源字段及派生的知识库与 Skill 私有字段，避免沿用伪造授权。"""
    class FakeSessionContext:
        """提供空异步上下文管理器的假会话。"""
        async def __aenter__(self):
            """进入会话上下文并返回占位对象。"""
            return object()

        async def __aexit__(self, exc_type, exc, tb):
            """退出会话上下文且不抑制异常。"""
            return None

    class FakeSystemOptions:
        """返回固定默认模型的假系统选项服务。"""
        async def get(self, _db=None):
            """忽略数据库参数并返回默认模型配置。"""
            return {"default_model": "fake-model"}

    context_module = _load_context_module()
    monkeypatch.setattr(context_module, "system_options", FakeSystemOptions())

    class FakeUserRepository:
        """始终返回 None 的假用户仓库，模拟用户缺失。"""
        async def get_by_uid_with_db(self, _db, _uid):
            """忽略 uid 并返回 None。"""
            return None

    monkeypatch.setitem(
        sys.modules,
        "copiaclaw.agents.backends.knowledge_base_backend",
        types.SimpleNamespace(resolve_visible_knowledge_bases_for_context=lambda _context: None),
    )
    monkeypatch.setitem(
        sys.modules,
        "copiaclaw.agents.skills.runtime",
        types.SimpleNamespace(resolve_runtime_skills_for_context=lambda _context, db=None, user=None: None),
    )
    monkeypatch.setitem(
        sys.modules,
        "copiaclaw.repositories.user_repository",
        types.SimpleNamespace(UserRepository=FakeUserRepository),
    )
    monkeypatch.setitem(
        sys.modules,
        "copiaclaw.storage.postgres.manager",
        types.SimpleNamespace(pg_manager=types.SimpleNamespace(get_async_session_context=lambda: FakeSessionContext())),
    )

    context = ChatBotContext(
        uid="missing",
        tools=["tool"],
        knowledges=["kb"],
        mcps=["mcp"],
        skills=["skill"],
        preload_skills=["skill"],
        subagents=["agent"],
    )

    prepared = await context_module.prepare_agent_runtime_context(context)

    assert prepared.tools == []
    assert prepared.knowledges == []
    assert prepared.mcps == []
    assert prepared.skills == []
    assert prepared.preload_skills == []
    assert prepared.subagents == []
    assert prepared._visible_knowledge_bases == []
    assert prepared._effective_skill_slugs == []
    assert prepared._runtime_skills == {}
