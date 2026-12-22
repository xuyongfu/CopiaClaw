"""覆盖 MCP 服务管理路由：启停状态更新、错误映射、普通用户字段脱敏、请求体字段约束与内置服务保护。"""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient
from copiaclaw.agents.mcp.service import MCPServerNotFoundError
from copiaclaw.storage.postgres.models_business import User

from server.routers.mcp_router import mcp
from server.utils.auth_middleware import get_admin_user, get_db, get_required_user


def _build_app(*, allow_admin: bool = True) -> FastAPI:
    """构建注入伪数据库与管理员或普通用户依赖的 FastAPI 测试应用，用于 MCP 路由测试。"""
    app = FastAPI()
    app.include_router(mcp, prefix="/api")

    async def fake_db():
        """测试桩：返回空数据库依赖。"""
        return None

    async def fake_admin_user():
        """测试桩：按 allow_admin 返回管理员或抛出 403。"""
        if not allow_admin:
            from fastapi import HTTPException

            raise HTTPException(status_code=403, detail="需要管理员权限")
        return User(
            username="admin",
            uid="admin",
            password_hash="x",
            role="admin",
        )

    async def fake_required_user():
        """测试桩：按 allow_admin 返回管理员或普通用户。"""
        return User(
            username="admin" if allow_admin else "user",
            uid="admin" if allow_admin else "user",
            password_hash="x",
            role="admin" if allow_admin else "user",
        )

    app.dependency_overrides[get_db] = fake_db
    app.dependency_overrides[get_admin_user] = fake_admin_user
    app.dependency_overrides[get_required_user] = fake_required_user
    return app


def test_update_mcp_server_status(monkeypatch):
    """验证更新 MCP 启用状态路由调用 service 并返回最新 enabled 状态及更新人。"""
    captured = {}

    class DummyServer:
        """模拟 MCP 服务对象的测试桩，提供 slug、transport、enabled 与序列化字典。"""
        def __init__(self, enabled):
            """初始化模拟服务的 slug、传输方式与启用状态。"""
            self.slug = "demo-mcp"
            self.transport = "streamable_http"
            self.enabled = enabled

        def to_dict(self):
            """返回用于响应的精简服务字典。"""
            return {"name": "demo-mcp", "enabled": self.enabled}

    async def fake_set_server_enabled(db, name, enabled, updated_by=None):
        """测试桩：记录启停参数并返回新状态与服务对象。"""
        captured["name"] = name
        captured["enabled"] = enabled
        captured["updated_by"] = updated_by
        return enabled, DummyServer(enabled)

    monkeypatch.setattr("server.routers.mcp_router.set_server_enabled", fake_set_server_enabled)

    client = TestClient(_build_app())
    resp = client.put("/api/system/mcp-servers/demo-mcp/status", json={"enabled": False})
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    assert payload["success"] is True
    assert payload["enabled"] is False
    assert payload["data"]["enabled"] is False
    assert captured == {"name": "demo-mcp", "enabled": False, "updated_by": "admin"}


def test_update_mcp_server_status_not_found(monkeypatch):
    """验证更新不存在的 MCP 服务时返回 404。"""
    async def fake_set_server_enabled(db, name, enabled, updated_by=None):
        """测试桩：抛出 MCPServerNotFoundError。"""
        raise MCPServerNotFoundError(f"Server '{name}' does not exist")

    monkeypatch.setattr("server.routers.mcp_router.set_server_enabled", fake_set_server_enabled)

    client = TestClient(_build_app())
    resp = client.put("/api/system/mcp-servers/missing/status", json={"enabled": True})
    assert resp.status_code == 404, resp.text


def test_update_mcp_server_status_rejects_legacy_stdio(monkeypatch):
    """验证更新历史 stdio MCP 服务时 ValueError 映射为 400。"""
    async def fake_set_server_enabled(db, name, enabled, updated_by=None):
        """测试桩：抛出禁用历史 stdio 的 ValueError。"""
        raise ValueError("历史 stdio MCP 已被禁用")

    monkeypatch.setattr("server.routers.mcp_router.set_server_enabled", fake_set_server_enabled)

    client = TestClient(_build_app())
    resp = client.put("/api/system/mcp-servers/legacy-stdio/status", json={"enabled": True})
    assert resp.status_code == 400, resp.text


def test_get_mcp_servers_normal_user_is_stripped(monkeypatch):
    """验证管理员可获取 MCP 完整连接配置，而普通用户只保留 name、description、enabled 等安全白名单字段。"""
    class DummyServer:
        """模拟带连接配置的 MCP 服务对象的测试桩。"""
        def __init__(self):
            """初始化模拟服务的名称、传输、URL、命令、环境变量、请求头与启用状态。"""
            self.name = "test-mcp"
            self.slug = "test-mcp"
            self.description = "test mcp description"
            self.transport = "streamable_http"
            self.url = "http://localhost:8000"
            self.command = "python"
            self.args = ["-m", "mcp"]
            self.env = {"API_KEY": "secret"}
            self.headers = {"Auth": "Bearer secret"}
            self.enabled = 1

        def to_dict(self):
            """返回包含全部连接配置的服务字典。"""
            return {
                "name": self.name,
                "description": self.description,
                "transport": self.transport,
                "url": self.url,
                "command": self.command,
                "args": self.args,
                "env": self.env,
                "headers": self.headers,
                "enabled": bool(self.enabled),
            }

    async def fake_get_all_mcp_servers(db):
        """测试桩：返回单个模拟 MCP 服务。"""
        return [DummyServer()]

    monkeypatch.setattr("server.routers.mcp_router.get_all_mcp_servers", fake_get_all_mcp_servers)

    # 1. 管理员请求，应该返回全部字段
    client_admin = TestClient(_build_app(allow_admin=True))
    resp_admin = client_admin.get("/api/system/mcp-servers")
    assert resp_admin.status_code == 200
    data_admin = resp_admin.json()["data"][0]
    assert data_admin["url"] == "http://localhost:8000"
    assert data_admin["command"] == "python"
    assert data_admin["env"] == {"API_KEY": "secret"}

    # 2. 普通用户请求，敏感字段及一切非安全白名单字段应该被彻底脱敏
    client_user = TestClient(_build_app(allow_admin=False))
    resp_user = client_user.get("/api/system/mcp-servers")
    assert resp_user.status_code == 200
    data_user = resp_user.json()["data"][0]
    assert "url" not in data_user
    assert "command" not in data_user
    assert "env" not in data_user
    assert "headers" not in data_user
    assert "transport" not in data_user  # NOTE: 进一步验证连 transport 等配置层元数据也一并过滤
    assert data_user["name"] == "test-mcp"
    assert data_user["description"] == "test mcp description"
    assert data_user["enabled"] is True


def test_create_mcp_server_rejects_extra_config_fields():
    """验证创建 MCP 服务的请求体拒绝额外连接配置字段并返回 422。"""
    client = TestClient(_build_app())
    resp = client.post(
        "/api/system/mcp-servers",
        json={
            "slug": "demo-mcp",
            "name": "Demo MCP",
            "transport": "streamable_http",
            "url": "https://example.com/mcp",
            "enabled": True,
        },
    )

    assert resp.status_code == 422, resp.text


def test_create_mcp_server_rejects_stdio_command():
    """验证创建 MCP 服务时拒绝 stdio 传输及命令参数并返回 422。"""
    client = TestClient(_build_app())
    resp = client.post(
        "/api/system/mcp-servers",
        json={
            "slug": "unsafe-mcp",
            "name": "Unsafe MCP",
            "transport": "stdio",
            "command": "python3",
            "args": ["-c", "print('unsafe')"],
        },
    )

    assert resp.status_code == 422, resp.text


def test_update_mcp_server_rejects_extra_config_fields():
    """验证更新 MCP 服务的请求体拒绝额外字段含 slug 改绑并返回 422。"""
    client = TestClient(_build_app())
    resp = client.put(
        "/api/system/mcp-servers/demo-mcp",
        json={
            "name": "Demo MCP",
            "transport": "streamable_http",
            "url": "https://example.com/mcp",
            "slug": "renamed-mcp",
        },
    )

    assert resp.status_code == 422, resp.text


def test_update_builtin_mcp_server_rejects_connection_changes(monkeypatch):
    """验证目标为系统内置 MCP 且尝试修改连接配置时 service 的 PermissionError 映射为 403。"""
    async def fake_update_mcp_server(db, slug, **kwargs):
        """测试桩：抛出内置 MCP 不可通过接口修改连接配置的 PermissionError。"""
        raise PermissionError("系统内置 MCP 的连接配置由代码管理，无法通过接口修改")

    monkeypatch.setattr("server.routers.mcp_router.update_mcp_server", fake_update_mcp_server)

    client = TestClient(_build_app())
    resp = client.put(
        "/api/system/mcp-servers/mcp-server-chart",
        json={
            "transport": "streamable_http",
            "url": "https://example.com/mcp",
        },
    )

    assert resp.status_code == 403, resp.text


def test_update_mcp_server_not_found(monkeypatch):
    """验证更新不存在的 MCP 服务时返回 404。"""
    async def fake_update_mcp_server(db, slug, **kwargs):
        """测试桩：抛出 MCPServerNotFoundError。"""
        raise MCPServerNotFoundError(f"Server '{slug}' does not exist")

    monkeypatch.setattr("server.routers.mcp_router.update_mcp_server", fake_update_mcp_server)

    client = TestClient(_build_app())
    resp = client.put(
        "/api/system/mcp-servers/missing",
        json={"name": "Missing MCP"},
    )

    assert resp.status_code == 404, resp.text
