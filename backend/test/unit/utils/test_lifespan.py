"""API startup/readiness 组件与补偿清理测试。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import FastAPI

from server.utils import lifespan as lifespan_module

pytestmark = [pytest.mark.asyncio, pytest.mark.unit]


async def test_required_startup_component_retries_until_dependency_ready(monkeypatch) -> None:
    """知识库等慢启动依赖短暂失败时，在重试窗口内恢复后应启动成功。"""
    app = FastAPI()
    app.state.startup_components = {}
    clock = [0.0]
    attempts = []

    async def fake_sleep(seconds: float) -> None:
        """推进假时钟而不实际等待。"""
        clock[0] += seconds

    async def flaky() -> None:
        """前两次模拟后端未就绪，第三次成功。"""
        attempts.append("attempt")
        if len(attempts) < 3:
            raise RuntimeError("milvus not ready")

    monkeypatch.setattr(lifespan_module, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(lifespan_module, "asyncio", SimpleNamespace(sleep=fake_sleep))

    await lifespan_module._initialize_startup_component(
        app,
        name="knowledge_base",
        required=True,
        operation=flaky,
        retry_timeout_seconds=10,
    )

    assert len(attempts) == 3
    assert clock[0] == 4.0
    assert app.state.startup_components == {"knowledge_base": {"status": "ok", "required": True}}


async def test_required_startup_component_retry_timeout_keeps_failure_contract(monkeypatch) -> None:
    """重试窗口耗尽后仍需记录结构化失败并阻止 API 启动，不泄漏原始异常消息。"""
    app = FastAPI()
    app.state.startup_components = {}
    clock = [0.0]
    attempts = []

    async def fake_sleep(seconds: float) -> None:
        """推进假时钟而不实际等待。"""
        clock[0] += seconds

    async def always_fail() -> None:
        """模拟依赖持续不可用且异常携带敏感信息。"""
        attempts.append("attempt")
        raise ConnectionError("milvus-secret-must-not-leak")

    monkeypatch.setattr(lifespan_module, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(lifespan_module, "asyncio", SimpleNamespace(sleep=fake_sleep))

    with pytest.raises(
        lifespan_module.RequiredStartupComponentError,
        match="component=knowledge_base, type=ConnectionError",
    ) as exc_info:
        await lifespan_module._initialize_startup_component(
            app,
            name="knowledge_base",
            required=True,
            operation=always_fail,
            retry_timeout_seconds=5,
        )

    assert len(attempts) == 4
    assert app.state.startup_components == {
        "knowledge_base": {"status": "error", "required": True, "code": "ConnectionError"}
    }
    assert "secret" not in str(exc_info.value)


async def test_optional_startup_component_failure_is_structured_without_raw_message() -> None:
    """可选启动组件失败时记录结构化错误状态，不泄漏原始异常消息，也不阻止启动。"""
    app = FastAPI()
    app.state.startup_components = {}

    async def fail() -> None:
        """模拟携带敏感信息的启动操作异常。"""
        raise RuntimeError("database-password-must-not-leak")

    await lifespan_module._initialize_startup_component(
        app,
        name="builtin_mcp_servers",
        required=False,
        operation=fail,
    )

    assert app.state.startup_components == {
        "builtin_mcp_servers": {"status": "error", "required": False, "code": "RuntimeError"}
    }
    assert "password" not in str(app.state.startup_components)


async def test_invalid_security_secrets_fail_before_database_startup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """安全密钥无效时在数据库初始化前失败，记录 required 错误状态并抛出 RequiredStartupComponentError，且不泄漏原始消息。"""
    monkeypatch.delenv("API_KEY_DERIVATION_SECRET", raising=False)

    def forbidden_initialize() -> None:
        """断言数据库启动不应被调用。"""
        raise AssertionError("database startup must not begin")

    monkeypatch.setattr(lifespan_module.pg_manager, "initialize", forbidden_initialize)
    app = FastAPI()

    with pytest.raises(
        lifespan_module.RequiredStartupComponentError,
        match="component=security_secrets, type=ValueError",
    ):
        await lifespan_module._startup(app)

    assert app.state.startup_components == {
        "security_secrets": {"status": "error", "required": True, "code": "ValueError"}
    }


async def test_api_startup_validates_full_schema_without_running_ddl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """API 启动先初始化连接再校验完整 Schema，不执行 DDL；Schema 校验后的异常直接向上传播。"""
    calls: list[object] = []
    monkeypatch.setenv("API_KEY_DERIVATION_SECRET", "schema-test-api-secret-at-least-thirty-two-characters")
    monkeypatch.setenv("JWT_SECRET_KEY", "schema-test-jwt-secret-at-least-thirty-two-characters")
    monkeypatch.setenv("SANDBOX_PROVISIONER_TOKEN", "schema-test-sandbox-token-at-least-thirty-two-characters")
    monkeypatch.setattr(lifespan_module.pg_manager, "initialize", lambda: calls.append("initialize"))

    async def require_current_schema() -> None:
        """记录 Schema 校验调用并抛出哨兵异常以中止后续启动步骤。"""
        calls.append("require_current_schema")
        raise RuntimeError("stop after schema assertion")

    monkeypatch.setattr(lifespan_module.pg_manager, "require_current_schema", require_current_schema)

    with pytest.raises(RuntimeError, match="stop after schema assertion"):
        await lifespan_module._startup(FastAPI())

    assert calls == ["initialize", "require_current_schema"]


async def test_required_startup_component_failure_still_releases_every_runtime_component(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """必选组件失败阻止 lifespan yield，并在清理阶段按固定顺序释放全部运行时组件，错误消息不泄漏敏感信息。"""
    released: list[str] = []

    async def fail_startup(app: FastAPI) -> None:
        """用必选组件失败模拟启动过程抛出 RequiredStartupComponentError。"""
        async def fail() -> None:
            """模拟携带敏感信息的启动操作异常。"""
            raise RuntimeError("database-password-must-not-leak")

        await lifespan_module._initialize_startup_component(
            app,
            name="default_agents",
            required=True,
            operation=fail,
        )

    async def record_shutdown(name: str, operation) -> None:
        """记录被清理的组件名而不执行实际释放操作。"""
        del operation
        released.append(name)

    monkeypatch.setattr(lifespan_module, "_startup", fail_startup)
    monkeypatch.setattr(lifespan_module, "_shutdown_component", record_shutdown)

    app = FastAPI()
    with pytest.raises(
        lifespan_module.RequiredStartupComponentError,
        match="component=default_agents, type=RuntimeError",
    ) as exc_info:
        async with lifespan_module.lifespan(app):
            raise AssertionError("startup failure must prevent yield")

    assert app.state.startup_components == {
        "default_agents": {"status": "error", "required": True, "code": "RuntimeError"}
    }
    assert "password" not in str(exc_info.value)
    assert released == ["sandbox_provider", "queue_clients", "neo4j", "postgres"]
