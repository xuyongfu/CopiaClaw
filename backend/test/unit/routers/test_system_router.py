"""覆盖系统路由：公开能力发现、未就绪时的结构化 503 响应以及系统配置字段元数据序列化。"""
from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import server.routers.system_router as system_router
from server.routers.system_router import system

pytestmark = pytest.mark.unit


def test_discovery_endpoint_is_public(monkeypatch):
    """验证能力发现接口无需认证即可返回产品信息、知识库能力、CLI 能力开关及关键端点地址。"""
    monkeypatch.setattr("server.routers.system_router.get_version", lambda: "1.0.0.dev0")

    app = FastAPI()
    app.include_router(system, prefix="/api")
    response = TestClient(app).get("/api/system/discovery")

    assert response.status_code == 200
    payload = response.json()
    assert payload["name"] == "CopiaClaw"
    assert payload["version"] == "1.0.0.dev0"
    assert payload["api_prefix"] == "/api"
    assert payload["capabilities"]["features"]["knowledge"] is True
    assert payload["capabilities"]["cli"]["browser_login"] is True
    assert payload["capabilities"]["cli"]["api_key_auth"] is True
    assert payload["capabilities"]["cli"]["agent_list"] is True
    assert payload["capabilities"]["cli"]["agent_show"] is True
    assert payload["capabilities"]["cli"]["kb_upload"] is True
    assert payload["endpoints"]["cli_auth_sessions"] == "/api/auth/cli/sessions"
    assert payload["endpoints"]["readiness"] == "/api/system/ready"


def test_readiness_endpoint_returns_structured_503(monkeypatch):
    """验证启动未完成时就绪检查返回 503 及结构化检查项和版本信息。"""
    async def fake_readiness(*, startup_complete: bool, startup_components):
        """测试桩：断言启动状态参数并返回未就绪检查结果。"""
        assert startup_complete is False
        assert startup_components is None
        return {
            "status": "not_ready",
            "checks": {
                "startup": {"status": "error", "code": "not_complete"},
                "postgres": {"status": "ok"},
                "redis": {"status": "ok"},
            },
        }

    monkeypatch.setattr(system_router, "get_readiness", fake_readiness)
    monkeypatch.setattr(system_router, "get_version", lambda: "1.0.0.dev0")
    app = FastAPI()
    app.include_router(system, prefix="/api")

    response = TestClient(app).get("/api/system/ready")

    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"
    assert response.json()["version"] == "1.0.0.dev0"


def test_serialize_system_config_includes_field_metadata():
    """验证系统配置序列化保留原值并提供 _config_items 字段元数据。"""
    result = system_router._serialize_system_config({"default_model": "test-provider:latest"})

    assert result["default_model"] == "test-provider:latest"
    assert result["_config_items"]["default_model"]["type"] == "model"
