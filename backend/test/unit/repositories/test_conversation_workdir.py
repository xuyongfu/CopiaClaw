"""Conversation 项目绑定单元测试：覆盖 add/create 的项目参数约束、移除 workdir_path 接口、失败回滚与项目绑定持久化。"""
from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from copiaclaw.repositories.conversation_repository import ConversationRepository
from copiaclaw.storage.postgres.models_business import Base, Conversation

pytestmark = [pytest.mark.asyncio, pytest.mark.unit]


@pytest_asyncio.fixture()
async def session():
    """创建内存 SQLite 异步会话并初始化全部业务表，测试结束后释放引擎。"""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as db:
        yield db
    await engine.dispose()


async def test_new_conversation_persists_only_project_binding(session):
    """验证新会话只持久化 project_id 绑定，不再暴露 workdir_path 字段。"""
    conversation = await ConversationRepository(session).add_conversation(
        uid="oidc:user@example.com",
        agent_id="main",
        thread_id="thread-1",
        project_id="11111111-1111-4111-8111-111111111111",
    )

    assert conversation.project_id == "11111111-1111-4111-8111-111111111111"
    assert not hasattr(conversation, "workdir_path")


async def test_conversation_repository_rejects_removed_workdir_argument(session):
    """验证 add_conversation 不再接受已移除的 workdir_path 参数。"""
    with pytest.raises(TypeError, match="workdir_path"):
        await ConversationRepository(session).add_conversation(
            uid="user-1",
            agent_id="main",
            thread_id="thread-legacy-path",
            project_id="22222222-2222-4222-8222-222222222222",
            workdir_path="projects/22222222-2222-4222-8222-222222222222",
        )


async def test_conversation_requires_project_binding(session):
    """验证缺少 project_id 时创建会话抛出 TypeError。"""
    with pytest.raises(TypeError, match="project_id"):
        await ConversationRepository(session).add_conversation(
            uid="user-1",
            agent_id="main",
            thread_id="thread-missing-binding",
        )


async def test_failed_conversation_flush_does_not_create_unbound_workdir(session, monkeypatch):
    """验证会话 flush 失败时异常向上传播，不会静默留下无项目绑定的记录。"""
    monkeypatch.setattr(session, "flush", AsyncMock(side_effect=RuntimeError("db failure")))

    with pytest.raises(RuntimeError, match="db failure"):
        await ConversationRepository(session).add_conversation(
            uid="user-1",
            agent_id="main",
            thread_id="thread-failed",
            project_id="33333333-3333-4333-8333-333333333333",
        )
    await session.rollback()
    assert await session.scalar(select(func.count(Conversation.id)).where(Conversation.thread_id == "thread-failed")) == 0


async def test_failed_commit_does_not_change_project_binding(session, monkeypatch):
    """验证 create_conversation 在 commit 失败时传播异常而不吞掉失败。"""
    monkeypatch.setattr(session, "commit", AsyncMock(side_effect=RuntimeError("commit failure")))

    with pytest.raises(RuntimeError, match="commit failure"):
        await ConversationRepository(session).create_conversation(
            uid="user-1",
            agent_id="main",
            thread_id="thread-commit-failed",
            project_id="44444444-4444-4444-8444-444444444444",
        )
    await session.rollback()
    assert await session.scalar(select(func.count(Conversation.id)).where(Conversation.thread_id == "thread-commit-failed")) == 0


async def test_outer_transaction_rollback_removes_new_conversation(session):
    """验证 add_conversation 仅 flush 的记录在外层事务回滚后被撤销，查询不到该线程。"""
    await ConversationRepository(session).add_conversation(
        uid="user-1",
        agent_id="main",
        thread_id="thread-outer-rollback",
        project_id="55555555-5555-4555-8555-555555555555",
    )
    await session.rollback()

    assert await ConversationRepository(session).get_conversation_by_thread_id("thread-outer-rollback") is None
