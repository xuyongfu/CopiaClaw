"""Agent Invocation 路由拆分测试：覆盖认证要求、公共路径保留/旧路径移除及 Call/Eval 请求适配。"""
from __future__ import annotations

import importlib
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from server.utils.auth_middleware import get_db, get_required_user

call_module = importlib.import_module("server.routers.agent_invocation_call_router")
eval_module = importlib.import_module("server.routers.agent_invocation_eval_router")


def _build_app(*, authenticated: bool = True) -> TestClient:
    """构造仅挂载 Call/Eval 子路由并覆盖认证依赖的 FastAPI TestClient。"""
    app = FastAPI()
    app.include_router(call_module.agent_invocation_call_router, prefix="/api")
    app.include_router(eval_module.agent_invocation_eval_router, prefix="/api")

    async def fake_db():
        """返回占位数据库对象以绕过真实依赖注入。"""
        return object()

    app.dependency_overrides[get_db] = fake_db
    if authenticated:

        async def fake_user():
            """返回普通用户对象作为已认证依赖。"""
            return SimpleNamespace(uid="user-1", role="user", department_id=1)

        app.dependency_overrides[get_required_user] = fake_user
    return TestClient(app)


def test_invocation_call_requires_authentication():
    """验证未认证调用 agent-call 创建运行返回 401。"""
    response = _build_app(authenticated=False).post(
        "/api/agent-invocation/agent-call/runs",
        json={"agent_slug": "translator", "messages": [{"role": "user", "content": "Hello"}]},
    )
    assert response.status_code == 401


def test_split_routers_keep_public_paths_and_remove_legacy_paths():
    """验证拆分后旧 /api/agent/eval 与 /api/agent-call 路径返回 404。"""
    client = _build_app()
    assert client.post("/api/agent/eval/runs", json={}).status_code == 404
    assert client.post("/api/agent-call/runs", json={}).status_code == 404


def test_agent_call_router_adapts_payload(monkeypatch):
    """验证 agent-call 路由清理 slash、适配 OpenAI 文本消息并提交 agent_call 来源命令后返回输出。"""
    calls: dict[str, object] = {}

    async def fake_submit_run_command(*, command, **_kwargs):
        """记录提交命令并返回 dispatched 运行信息。"""
        calls["command"] = command
        return {"run_id": "run-1", "thread_id": command.thread_id, "status": "dispatched", "request_id": "req-1"}

    async def fake_wait(**_kwargs):
        """返回已完成运行结果用于响应装配。"""
        return {
            "status": "completed",
            "agent_run_id": "run-1",
            "request_id": "req-1",
            "agent_slug": "translator",
            "thread_id": "thread-1",
            "output": "done",
        }

    monkeypatch.setattr(call_module, "submit_run_command", fake_submit_run_command)
    monkeypatch.setattr(call_module, "await_agent_run_result", fake_wait)
    response = _build_app().post(
        "/api/agent-invocation/agent-call/runs",
        json={
            "agent_slug": " translator ",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}],
            "request_id": "req-1",
        },
    )
    assert response.status_code == 200, response.text
    assert response.json()["output"] == "done"
    assert calls["command"].origin.source == "agent_call"


def test_agent_eval_router_adapts_payload(monkeypatch):
    """验证 eval 路由透传 thread_id、仅保留评估上下文字段并返回等待后的结果。"""
    calls: dict[str, object] = {}

    async def fake_submit_run_command(*, command, **_kwargs):
        """记录提交命令并返回 dispatched 运行信息。"""
        calls["command"] = command
        return {"run_id": "run-1", "thread_id": command.thread_id, "status": "dispatched", "request_id": "eval-1"}

    async def fake_wait(**_kwargs):
        """返回已完成运行结果用于响应装配。"""
        return {"status": "completed", "agent_run_id": "run-1", "request_id": "eval-1", "output": "ok"}

    monkeypatch.setattr(eval_module, "submit_run_command", fake_submit_run_command)
    monkeypatch.setattr(eval_module, "await_agent_run_result", fake_wait)
    response = _build_app().post(
        "/api/agent-invocation/eval/runs",
        json={
            "query": "2+2=?",
            "agent_slug": "default-chatbot",
            "thread_id": "COPIACLAW_TEST_eval-thread",
            "evaluation": {"dataset_name": "dataset-1", "ignored": "drop"},
            "meta": {"request_id": "eval-1"},
        },
    )
    assert response.status_code == 200, response.text
    assert response.json()["output"] == "ok"
    assert calls["command"].thread_id == "COPIACLAW_TEST_eval-thread"
    assert calls["command"].origin.metadata == {"agent_invocation_meta": {"evaluation": {"dataset_name": "dataset-1"}}}


def test_agent_eval_router_rejects_thread_id_longer_than_database_limit():
    """验证 eval 请求 thread_id 超过 64 字符在 schema 校验阶段返回 422。"""
    response = _build_app().post(
        "/api/agent-invocation/eval/runs",
        json={
            "query": "2+2=?",
            "agent_slug": "default-chatbot",
            "thread_id": "t" * 65,
        },
    )

    assert response.status_code == 422
