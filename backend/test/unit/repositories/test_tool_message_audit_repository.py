"""ToolMessageAuditRepository 审计归属单元测试：验证 resume 来源链沿同会话祖先回溯并拒绝跨会话父级。"""
from types import SimpleNamespace

import pytest

from copiaclaw.repositories.tool_message_audit_repository import ToolMessageAuditRepository
from copiaclaw.storage.postgres.models_business import AgentRun


class _FakeDb:
    """通过 get 按 AgentRun 主键返回预置 Run 的假数据库会话。"""
    def __init__(self, runs):
        """保存 run_id 到 Run 的映射。"""
        self.runs = runs

    async def get(self, model, run_id):
        """断言查询模型为 AgentRun 并返回对应 Run。"""
        assert model is AgentRun
        return self.runs.get(run_id)


@pytest.mark.asyncio
async def test_resume_source_run_ids_follow_full_same_conversation_ancestry():
    """验证 resume Run 的 _source_run_ids 从当前沿 created_by_run_id 追溯到最顶层且包含自身。"""
    ancestor = SimpleNamespace(
        id="ancestor",
        run_type="chat",
        created_by_run_id=None,
        conversation_id=7,
    )
    parent = SimpleNamespace(
        id="parent",
        run_type="resume",
        created_by_run_id="ancestor",
        conversation_id=7,
    )
    current = SimpleNamespace(
        id="current",
        run_type="resume",
        created_by_run_id="parent",
        conversation_id=7,
    )
    repository = ToolMessageAuditRepository(_FakeDb({"parent": parent, "ancestor": ancestor}))

    assert await repository._source_run_ids(current) == ["current", "parent", "ancestor"]


@pytest.mark.asyncio
async def test_resume_source_run_ids_reject_cross_conversation_parent():
    """验证父 Run 属于其他 conversation 时来源链构建抛出 ValueError。"""
    parent = SimpleNamespace(
        id="parent",
        run_type="chat",
        created_by_run_id=None,
        conversation_id=8,
    )
    current = SimpleNamespace(
        id="current",
        run_type="resume",
        created_by_run_id="parent",
        conversation_id=7,
    )
    repository = ToolMessageAuditRepository(_FakeDb({"parent": parent}))

    with pytest.raises(ValueError, match="conversation"):
        await repository._source_run_ids(current)
