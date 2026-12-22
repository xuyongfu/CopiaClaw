"""AgentRepository 深度研究内置 Agent 初始化单元测试：覆盖编排器与子智能体创建内容及幂等性。"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from copiaclaw.repositories.agent_repository import (
    AgentRepository,
    DEEP_RESEARCH_AGENT_SLUG,
    DEFAULT_AGENT_BACKEND_ID,
    FACT_VERIFIER_AGENT_SLUG,
    RESEARCH_EXPLORER_AGENT_SLUG,
    SUB_AGENT_BACKEND_ID,
)


class CollectingDb:
    """记录 add 对象并提供 commit/refresh 异步桩的假数据库会话。"""
    def __init__(self):
        """初始化捕获列表与异步方法桩。"""
        self.added: list = []
        self.commit = AsyncMock()
        self.refresh = AsyncMock()

    def add(self, item):
        """收集被添加的 Agent 对象。"""
        self.added.append(item)


@pytest.mark.asyncio
async def test_ensure_deep_research_agents_creates_orchestrator_and_subagents(monkeypatch):
    """验证深度研究初始化创建研究、核查子智能体与主编排器，并配置子智能体引用、Skill 与系统提示词。"""
    db = CollectingDb()
    repo = AgentRepository(db)

    async def get_by_slug(_slug):
        """模拟所有内置 slug 尚未创建。"""
        return None

    monkeypatch.setattr(repo, "get_by_slug", get_by_slug)

    await repo.ensure_deep_research_agents()

    created = {agent.slug: agent for agent in db.added}
    assert set(created) == {
        DEEP_RESEARCH_AGENT_SLUG,
        RESEARCH_EXPLORER_AGENT_SLUG,
        FACT_VERIFIER_AGENT_SLUG,
    }

    explorer = created[RESEARCH_EXPLORER_AGENT_SLUG]
    verifier = created[FACT_VERIFIER_AGENT_SLUG]
    assert explorer.backend_id == SUB_AGENT_BACKEND_ID and explorer.is_subagent is True
    assert verifier.backend_id == SUB_AGENT_BACKEND_ID and verifier.is_subagent is True

    orchestrator = created[DEEP_RESEARCH_AGENT_SLUG]
    assert orchestrator.backend_id == DEFAULT_AGENT_BACKEND_ID
    assert orchestrator.is_subagent is False
    assert orchestrator.is_default is False
    context = orchestrator.config_json["context"]
    assert context["subagents"] == [RESEARCH_EXPLORER_AGENT_SLUG, FACT_VERIFIER_AGENT_SLUG]
    assert context["skills"] == [DEEP_RESEARCH_AGENT_SLUG]
    assert context["system_prompt"].strip()


@pytest.mark.asyncio
async def test_ensure_deep_research_agents_is_idempotent(monkeypatch):
    """验证内置 Agent 均存在时不新增记录也不提交事务。"""
    db = CollectingDb()
    repo = AgentRepository(db)

    async def get_by_slug(slug):
        """返回任意已存在 slug 的轻量对象。"""
        return SimpleNamespace(slug=slug)

    monkeypatch.setattr(repo, "get_by_slug", get_by_slug)

    await repo.ensure_deep_research_agents()

    assert db.added == []
    db.commit.assert_not_awaited()
