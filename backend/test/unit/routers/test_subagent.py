"""覆盖 Agent 路由中 SubAgent 定义相关契约：列表默认隐藏、管理列表与详情可见、普通用户创建及后端与 is_subagent 一致性校验。"""
from __future__ import annotations

import importlib
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from server.utils.auth_middleware import get_admin_user, get_db, get_required_user

agent_router_module = importlib.import_module("server.routers.agent_router")


def _user(role: str = "admin"):
    """构造指定角色的当前用户桩对象。"""
    uid = "admin" if role in {"admin", "superadmin"} else "user"
    return SimpleNamespace(uid=uid, role=role, department_id=1)


def _agent(slug: str, *, backend_id: str = "ChatbotAgent", is_subagent: bool = False):
    """构造 Agent 序列化依赖对象，包含 slug、backend_id、is_subagent 与共享配置。"""
    return SimpleNamespace(
        id=slug,
        slug=slug,
        name=slug,
        backend_id=backend_id,
        description="",
        icon=None,
        pics=[],
        config_json={},
        share_config={"access_level": "user", "user_uids": ["admin"]},
        is_default=False,
        is_subagent=is_subagent,
        can_manage=True,
    )


class _FakeAgentManager:
    """模拟 agent_manager 的测试桩，仅为已知后端返回上下文 schema。"""
    def get_agent(self, backend_id: str):
        """测试桩：对已知后端返回空 context_schema，否则返回 None。"""
        if backend_id in {"ChatbotAgent", "SubAgentBackend"}:
            return SimpleNamespace(context_schema=None)
        return None


class _ListRepo:
    """模拟 AgentRepository 的列表查询桩，记录 include_subagent_definitions 与详情查询调用，并按 is_subagent 过滤可见项。"""
    items = [
        _agent("chatbot", backend_id="ChatbotAgent"),
        _agent("worker", backend_id="SubAgentBackend", is_subagent=True),
    ]
    include_subagent_definition_calls: list[bool] = []
    get_definition_calls: list[str] = []

    def __init__(self, _db):
        """忽略数据库参数初始化列表仓库桩。"""
        pass

    async def ensure_default_agent(self):
        """返回列表中的首个 Agent。"""
        return self.items[0]

    async def list_visible(self, *, user, include_subagent_definitions: bool = False):
        """记录是否包含 SubAgent 定义，并按该标志返回完整列表或过滤后的主 Agent 列表。"""
        del user
        self.include_subagent_definition_calls.append(include_subagent_definitions)
        if include_subagent_definitions:
            return self.items
        return [item for item in self.items if not item.is_subagent]

    async def get_visible_by_slug(self, *, slug, user, kind="main"):
        """按 kind 过滤返回指定 slug 的 Agent，kind=any 时记录定义查询调用。"""
        del user
        if kind == "any":
            self.get_definition_calls.append(slug)
            return next((item for item in self.items if item.slug == slug), None)
        if kind == "subagent":
            return next((item for item in self.items if item.slug == slug and item.is_subagent), None)
        return next((item for item in self.items if item.slug == slug and not item.is_subagent), None)

    async def serialize(self, item, **_kwargs):
        """把 Agent 桩对象转换为字典响应。"""
        return dict(item.__dict__)


class _CreateRepo(_ListRepo):
    """在列表仓库桩基础上记录创建请求并返回对应 Agent 的创建仓库桩。"""
    created_payload = None

    async def create(self, **kwargs):
        """记录创建参数并返回与 slug、backend_id、is_subagent 匹配的 Agent。"""
        type(self).created_payload = kwargs
        return _agent(kwargs["slug"], backend_id=kwargs["backend_id"], is_subagent=kwargs["is_subagent"])


class _RejectingCreateRepo(_ListRepo):
    """创建时按 SubAgentBackend 与 is_subagent 一致性校验失败抛出 ValueError 的仓库桩。"""
    async def create(self, **_kwargs):
        """模拟仓库校验失败并抛出 ValueError。"""
        raise ValueError("SubAgentBackend 与 is_subagent 必须保持一致")


def _build_app(monkeypatch, repo_cls, *, role: str = "admin") -> TestClient:
    """构建替换 agent_manager 与 AgentRepository 并用函数覆盖认证依赖的测试客户端。"""
    monkeypatch.setattr(agent_router_module, "agent_manager", _FakeAgentManager())
    monkeypatch.setattr(agent_router_module, "AgentRepository", repo_cls)

    app = FastAPI()
    app.include_router(agent_router_module.agent_router, prefix="/api")

    async def fake_db():
        """测试桩：返回空数据库依赖。"""
        return None

    async def fake_user():
        """测试桩：返回指定角色的用户对象。"""
        return _user(role)

    app.dependency_overrides[get_db] = fake_db
    app.dependency_overrides[get_required_user] = fake_user
    app.dependency_overrides[get_admin_user] = fake_user
    return TestClient(app)


def test_agent_list_excludes_subagents_by_default(monkeypatch):
    """验证默认 Agent 列表不请求 SubAgent 定义且只返回主 Agent。"""
    _ListRepo.include_subagent_definition_calls = []
    client = _build_app(monkeypatch, _ListRepo)

    response = client.get("/api/agent")

    assert response.status_code == 200, response.text
    payload = response.json()
    assert [agent["slug"] for agent in payload["agents"]] == ["chatbot"]
    assert _ListRepo.include_subagent_definition_calls == [False]


def test_agent_management_list_can_include_subagents(monkeypatch):
    """验证带 include_subagents=true 的管理列表会请求并返回 SubAgent 定义。"""
    _ListRepo.include_subagent_definition_calls = []
    client = _build_app(monkeypatch, _ListRepo)

    response = client.get("/api/agent?include_subagents=true")

    assert response.status_code == 200, response.text
    payload = response.json()
    assert [agent["slug"] for agent in payload["agents"]] == ["chatbot", "worker"]
    assert payload["agents"][1]["is_subagent"] is True
    assert _ListRepo.include_subagent_definition_calls == [True]


def test_agent_detail_can_load_subagent_definition(monkeypatch):
    """验证 Agent 详情查询可按任意类型找到 SubAgent 定义并返回其标记。"""
    _ListRepo.get_definition_calls = []
    client = _build_app(monkeypatch, _ListRepo)

    response = client.get("/api/agent/worker")

    assert response.status_code == 200, response.text
    assert response.json()["agent"]["slug"] == "worker"
    assert response.json()["agent"]["is_subagent"] is True
    assert _ListRepo.get_definition_calls == ["worker"]


def test_normal_user_can_create_agent(monkeypatch):
    """验证普通用户可创建 Agent，创建人记为当前用户且共享配置按请求保存。"""
    _CreateRepo.created_payload = None
    client = _build_app(monkeypatch, _CreateRepo, role="user")

    response = client.post(
        "/api/agent",
        json={
            "name": "Personal Bot",
            "slug": "personal-bot",
            "backend_id": "ChatbotAgent",
            "share_config": {
                "version": 2,
                "read_scope": {"access_level": "global"},
                "manage_scope": None,
            },
        },
    )

    assert response.status_code == 200, response.text
    assert _CreateRepo.created_payload["created_by"] == "user"
    assert _CreateRepo.created_payload["share_config"] == {
        "version": 2,
        "read_scope": {"access_level": "global"},
        "manage_scope": None,
    }


def test_create_subagent_backend_agent_sets_subagent_flag(monkeypatch):
    """验证使用 SubAgentBackend 创建 Agent 时 is_subagent 标志会写入创建负载并返回。"""
    _CreateRepo.created_payload = None
    client = _build_app(monkeypatch, _CreateRepo)

    response = client.post(
        "/api/agent",
        json={
            "name": "Worker",
            "slug": "worker",
            "backend_id": "SubAgentBackend",
            "is_subagent": True,
        },
    )

    assert response.status_code == 200, response.text
    assert _CreateRepo.created_payload["backend_id"] == "SubAgentBackend"
    assert _CreateRepo.created_payload["is_subagent"] is True
    assert response.json()["agent"]["is_subagent"] is True


def test_create_subagent_backend_rejects_mismatched_flag(monkeypatch):
    """验证 SubAgentBackend 与 is_subagent 不一致时仓库 ValueError 映射为 422 且错误包含 is_subagent。"""
    client = _build_app(monkeypatch, _RejectingCreateRepo)

    response = client.post(
        "/api/agent",
        json={
            "name": "Worker",
            "slug": "worker",
            "backend_id": "SubAgentBackend",
            "is_subagent": False,
        },
    )

    assert response.status_code == 422
    assert "is_subagent" in response.json()["detail"]
