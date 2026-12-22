"""SkillRepository 事务边界单元测试：验证 create 仅 add/flush/refresh 而不提交事务。"""
from unittest.mock import AsyncMock, Mock

import pytest

from copiaclaw.agents.skills.repository import SkillRepository


@pytest.mark.asyncio
async def test_skill_repository_flushes_without_committing() -> None:
    """验证 SkillRepository.create 通过会话 add、flush、refresh 写入完整字段且不调用 commit。"""
    db = Mock()
    db.flush = AsyncMock()
    db.refresh = AsyncMock()
    db.commit = AsyncMock()

    item = await SkillRepository(db).create(
        slug="demo",
        name="Demo",
        description="demo",
        source_type="upload",
        tool_dependencies=[],
        mcp_dependencies=[],
        skill_dependencies=[],
        dir_path="shared/demo",
        share_config={"version": 2, "read_scope": None, "manage_scope": None},
        created_by="user-1",
    )

    db.add.assert_called_once_with(item)
    db.flush.assert_awaited_once()
    db.refresh.assert_awaited_once_with(item)
    db.commit.assert_not_awaited()
