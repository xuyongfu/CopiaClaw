"""覆盖评估数据集路由的资源权限校验：数据集所属知识库的 manage 权限检查与管理员角色依赖。"""
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from server.routers import knowledge_eval_router
from server.utils.auth_middleware import get_required_user
from server.utils import knowledge_permissions
from copiaclaw.permissions import ResourcePermission


@pytest.mark.asyncio
async def test_dataset_only_manage_route_checks_the_dataset_knowledge_base(monkeypatch):
    """验证仅按数据集 id 管理的路由会先解析数据集所属知识库，再用 MANAGE 权限检查该知识库并返回当前用户。"""
    calls = []

    async def fake_get_dataset(_repository, _dataset_id):
        """测试桩：按数据集 id 返回所指知识库 id。"""
        return SimpleNamespace(kb_id="kb-1")

    async def fake_ensure_permission(kb_id, current_user, required):
        """测试桩：记录知识库权限检查参数并放行。"""
        calls.append((kb_id, current_user, required))
        return {}

    monkeypatch.setattr(knowledge_eval_router.EvaluationRepository, "get_dataset", fake_get_dataset)
    monkeypatch.setattr(knowledge_eval_router, "ensure_knowledge_base_permission", fake_ensure_permission)
    admin = SimpleNamespace(uid="admin-1", role="admin", department_id=1)

    result = await knowledge_eval_router.require_evaluation_dataset_manage("dataset-1", admin)

    assert result is admin
    assert calls == [("kb-1", admin, ResourcePermission.MANAGE)]


@pytest.mark.asyncio
async def test_dataset_manage_route_rejects_admin_without_manage_permission(monkeypatch):
    """验证管理员对未授予 manage 权限的知识库数据集执行管理操作时返回 403。"""
    async def fake_get_dataset(_repository, _dataset_id):
        """测试桩：按数据集 id 返回所指知识库 id。"""
        return SimpleNamespace(kb_id="kb-1")

    async def fake_get_database_info(_kb_id):
        """测试桩：返回仅全局可读、无管理授权范围的知识库配置。"""
        return {
            "created_by": "owner",
            "share_config": {
                "version": 2,
                "read_scope": {"access_level": "global"},
                "manage_scope": None,
            },
        }

    monkeypatch.setattr(knowledge_eval_router.EvaluationRepository, "get_dataset", fake_get_dataset)
    monkeypatch.setattr(knowledge_permissions.knowledge_base, "get_database_info", fake_get_database_info)
    admin = SimpleNamespace(uid="other-admin", role="admin", department_id=1)

    with pytest.raises(HTTPException) as exc_info:
        await knowledge_eval_router.require_evaluation_dataset_manage("dataset-1", admin)

    assert exc_info.value.status_code == 403


def test_evaluation_routes_require_admin_role():
    """验证普通用户访问评估数据集路由时被管理员依赖拒绝并返回 403。"""
    app = FastAPI()
    app.include_router(knowledge_eval_router.evaluation)

    async def fake_required_user():
        """测试桩：返回普通用户作为当前登录用户。"""
        return SimpleNamespace(uid="user-1", role="user", department_id=1)

    app.dependency_overrides[get_required_user] = fake_required_user

    response = TestClient(app).get("/evaluation/databases/kb-1/datasets")

    assert response.status_code == 403
    assert response.json()["detail"] == "需要管理员权限"
