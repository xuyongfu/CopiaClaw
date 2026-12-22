"""覆盖定时任务路由：提案式 API 路径与字段校验、立即执行与删除的用户归属透传以及 enabled 空值拒绝。"""
from __future__ import annotations

import importlib
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from server.utils.auth_middleware import get_db, get_required_user

router_module = importlib.import_module("server.routers.scheduled_agent_router")


def _client() -> TestClient:
    """构建注入伪数据库和普通用户依赖的 FastAPI 测试客户端，用于定时任务路由测试。"""
    app = FastAPI()
    app.include_router(router_module.scheduled_agents, prefix="/api")

    async def fake_db():
        """测试桩：返回占位数据库依赖。"""
        return object()

    async def fake_user():
        """测试桩：返回固定普通用户。"""
        return SimpleNamespace(uid="user-1", role="user")

    app.dependency_overrides[get_db] = fake_db
    app.dependency_overrides[get_required_user] = fake_user
    return TestClient(app)


def test_scheduled_task_api_uses_proposal_paths_and_forbids_unknown_fields(monkeypatch):
    """验证定时任务创建路由使用 /api/scheduled-tasks 路径、默认 tool_approval_mode 并拒绝未知字段，同时旧 /api/scheduled-agents 路径已不存在。"""
    async def fake_create_scheduled_job(*, data, **_kwargs):
        """测试桩：原样返回传入的任务数据。"""
        return data

    monkeypatch.setattr(router_module, "create_scheduled_job", fake_create_scheduled_job)
    response = _client().post(
        "/api/scheduled-tasks",
        json={
            "request_id": "create-request-1",
            "name": "Daily",
            "project_id": "project-1",
            "agent_slug": "chatbot",
            "prompt": "hello",
            "cron_expression": "0 9 * * *",
            "timezone": "Asia/Shanghai",
            "model_spec": "provider:model",
        },
    )

    assert response.status_code == 200, response.text
    assert response.json()["project_id"] == "project-1"
    assert response.json()["tool_approval_mode"] == "default"
    assert _client().get("/api/scheduled-agents").status_code == 404

    invalid = _client().post(
        "/api/scheduled-tasks",
        json={
            "request_id": "create-request-2",
            "name": "Daily",
            "project_id": "project-1",
            "agent_slug": "chatbot",
            "prompt": "hello",
            "cron_expression": "0 9 * * *",
            "timezone": "UTC",
            "unknown": True,
        },
    )
    assert invalid.status_code == 422


def test_run_now_and_delete_keep_owner_scope(monkeypatch):
    """验证立即执行与删除路由把任务 id 和当前用户 uid 传递给 service，并返回执行线程与删除结果。"""
    calls = []

    async def fake_run_now(*, job_id, request_id, user, **_kwargs):
        """测试桩：记录立即执行参数并返回执行信息。"""
        calls.append(("run-now", job_id, request_id, user.uid))
        return {"id": "execution-1", "thread_id": "thread-1"}

    async def fake_delete(*, job_id, user, **_kwargs):
        """测试桩：记录删除参数并返回 True。"""
        calls.append(("delete", job_id, user.uid))
        return True

    monkeypatch.setattr(router_module, "run_scheduled_job_now", fake_run_now)
    monkeypatch.setattr(router_module, "delete_scheduled_job", fake_delete)
    client = _client()

    assert (
        client.post(
            "/api/scheduled-tasks/job-1/run-now",
            json={"request_id": "manual-request-1"},
        ).json()["thread_id"]
        == "thread-1"
    )
    assert client.delete("/api/scheduled-tasks/job-1").json()["deleted"] is True
    assert calls == [
        ("run-now", "job-1", "manual-request-1", "user-1"),
        ("delete", "job-1", "user-1"),
    ]


def test_update_rejects_explicit_null_enabled(monkeypatch):
    """验证更新定时任务时显式传入 enabled=None 在路由校验层返回 422，不进入 service。"""
    async def forbidden_update(**_kwargs):
        """测试桩：若被调用即失败，断言无效 enabled 不会进入 service。"""
        raise AssertionError("无效 enabled 不应进入 service")

    monkeypatch.setattr(router_module, "update_scheduled_job", forbidden_update)

    response = _client().patch("/api/scheduled-tasks/job-1", json={"enabled": None})

    assert response.status_code == 422
