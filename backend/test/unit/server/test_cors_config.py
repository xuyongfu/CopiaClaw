"""覆盖 CORS 配置解析与中间件行为：开发与生产默认来源、已配置来源凭据预检、未配置来源拒绝及通配符禁用凭据。"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient

from server.main import _build_cors_options, _parse_cors_origins


def _client_for_origins(origins: list[str]) -> TestClient:
    """按给定允许来源构建带 CORSMiddleware 和 /ping 路由的测试客户端。"""
    app = FastAPI()
    app.add_middleware(CORSMiddleware, **_build_cors_options(origins))

    @app.get("/ping")
    async def ping():
        """返回固定成功响应的测试路由。"""
        return {"ok": True}

    return TestClient(app)


def _preflight(client: TestClient, origin: str):
    """向测试客户端发送指定 Origin 的 CORS 预检请求。"""
    return client.options(
        "/ping",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,last-event-id",
        },
    )


def test_default_development_cors_origins(monkeypatch):
    """验证开发环境未配置环境变量时默认允许本地前端两个 origin。"""
    monkeypatch.delenv("COPIACLAW_CORS_ORIGINS", raising=False)
    monkeypatch.setenv("COPIACLAW_ENV", "development")

    assert _parse_cors_origins() == ["http://localhost:5173", "http://127.0.0.1:5173"]


def test_production_does_not_default_to_wildcard(monkeypatch):
    """验证生产环境未配置来源时返回空允许列表，不回退到通配符。"""
    monkeypatch.delenv("COPIACLAW_CORS_ORIGINS", raising=False)
    monkeypatch.setenv("COPIACLAW_ENV", "production")

    assert _parse_cors_origins() == []


def test_cors_allows_configured_origin_with_credentials():
    """验证已配置来源的预检请求被允许并返回对应 Origin 与 credentials 头。"""
    client = _client_for_origins(["http://localhost:5173"])

    response = _preflight(client, "http://localhost:5173")

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert response.headers["access-control-allow-credentials"] == "true"


def test_cors_rejects_unconfigured_origin():
    """验证未配置来源的预检请求被拒绝且不返回允许 Origin 头。"""
    client = _client_for_origins(["http://localhost:5173"])

    response = _preflight(client, "https://evil.example")

    assert response.status_code == 400
    assert "access-control-allow-origin" not in response.headers


def test_wildcard_cors_disables_credentials():
    """验证通配符来源允许任意 Origin 但不返回 credentials 头。"""
    client = _client_for_origins(["*"])

    response = _preflight(client, "https://any.example")

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "*"
    assert "access-control-allow-credentials" not in response.headers
