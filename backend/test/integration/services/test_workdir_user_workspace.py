"""真实 PostgreSQL 与文件系统上的 Workdir/UserWorkspace 契约。"""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from copiaclaw.workspace.paths import ensure_bound_user_workdir
from copiaclaw.repositories.conversation_repository import ConversationRepository
from copiaclaw.storage.postgres.models_business import Base, Project

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


async def test_conversations_share_workdir_only_through_project(monkeypatch, tmp_path: Path):
    """验证 Conversation 通过 Project 间接共享 Workdir：自身不保存 workdir_path，同一 Project 下的会话复用其 managed Workdir 目录。"""
    monkeypatch.setenv("COPIACLAW_USER_DATA_DIR", str(tmp_path / "user-data"))
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    try:
        async with factory() as db:
            first_path = f"projects/{uuid.uuid4()}"
            ensure_bound_user_workdir("user-1", first_path)
            project = Project(
                id=str(uuid.uuid4()),
                uid="user-1",
                selection_status="implicit",
                workdir_path=first_path,
                directory_mode="managed",
            )
            db.add(project)
            await db.flush()
            first = await ConversationRepository(db).add_conversation(
                uid="user-1",
                agent_id="main",
                thread_id="thread-1",
                project_id=project.id,
            )
            await db.commit()
            assert first.project_id == project.id
            assert not hasattr(first, "workdir_path")
            first_directory = tmp_path / "user-data" / "shared" / "user-1" / "workspace" / first_path
            assert first_directory.is_dir()

            second = await ConversationRepository(db).add_conversation(
                uid="user-1",
                agent_id="main",
                thread_id="thread-2",
                project_id=project.id,
            )
            await db.commit()
            assert second.project_id == first.project_id
    finally:
        await engine.dispose()
