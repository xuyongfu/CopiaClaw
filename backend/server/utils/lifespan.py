"""FastAPI 服务端启动/关闭生命周期管理与 readiness 状态发布。

启动时校验数据库 Schema 兼容性（不执行迁移）、初始化业务配置与内置资源，
必选组件失败会阻止进程接流量；关闭阶段对已取得资源进行尽力清理。
"""
import asyncio
import inspect
import time
from collections.abc import Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI
from copiaclaw.agents.mcp.service import ensure_builtin_mcp_servers_in_db
from copiaclaw.models.providers.service import ensure_builtin_model_providers_in_db
from copiaclaw.services.run_queue_service import close_queue_clients, get_redis_client
from copiaclaw.storage.postgres.manager import pg_manager
from copiaclaw.utils import logger
from copiaclaw.agents.backends.sandbox import init_sandbox_provider, shutdown_sandbox_provider
from copiaclaw import get_version
from copiaclaw.utils.auth_utils import AuthUtils


class RequiredStartupComponentError(RuntimeError):
    """核心启动组件失败且当前进程不得继续接流量。"""

    def __init__(self, component: str, code: str):
        """记录失败组件名与异常类型码，并构造可读错误消息。"""
        self.component = component
        self.code = code
        super().__init__(f"Required startup component failed: component={component}, type={code}")


_STARTUP_RETRY_INTERVAL_SECONDS = 2.0
_KNOWLEDGE_BASE_STARTUP_RETRY_SECONDS = 180.0


async def _initialize_startup_component(
    app: FastAPI,
    *,
    name: str,
    required: bool,
    operation: Callable[[], object],
    retry_timeout_seconds: float = 0.0,
) -> None:
    """执行启动组件并保存非敏感、可供 readiness 使用的能力状态。

    `retry_timeout_seconds` 仅用于慢启动依赖的有限重试窗口；超时后仍按原有规则记录失败。
    """
    deadline = time.monotonic() + max(0.0, retry_timeout_seconds)
    while True:
        try:
            result = operation()
            if inspect.isawaitable(result):
                await result
        except Exception as exc:
            remaining = deadline - time.monotonic()
            if remaining > 0:
                logger.warning(
                    f"Startup component not ready, retrying: component={name}, type={type(exc).__name__}"
                )
                await asyncio.sleep(min(_STARTUP_RETRY_INTERVAL_SECONDS, remaining))
                continue
            code = type(exc).__name__
            app.state.startup_components[name] = {
                "status": "error",
                "required": required,
                "code": code,
            }
            logger.error(f"Startup component failed: component={name}, required={required}, type={code}")
            if required:
                raise RequiredStartupComponentError(name, code) from None
        else:
            app.state.startup_components[name] = {"status": "ok", "required": required}
        return


async def _startup(app: FastAPI) -> None:
    """取得 API 运行资源并发布结构化启动状态。"""

    app.state.startup_complete = False
    app.state.startup_components = {}

    await _initialize_startup_component(
        app,
        name="security_secrets",
        required=True,
        operation=AuthUtils.require_security_secrets,
    )

    # Schema 只由 Compose 中的 storage-migrator 修改；运行进程仅校验兼容版本。
    pg_manager.initialize()
    await pg_manager.require_current_schema()

    from copiaclaw.config.options import (
        ensure_options_in_db,
        invalidate_option_cache,
        system_options,
    )

    async with pg_manager.get_async_session_context() as session:
        await ensure_options_in_db(session)
        await session.commit()
    await invalidate_option_cache(system_options.key)

    await _initialize_startup_component(
        app,
        name="builtin_mcp_servers",
        required=False,
        operation=ensure_builtin_mcp_servers_in_db,
    )

    async def initialize_builtin_skills() -> None:
        """在独立事务中安装内置 Skills。"""

        from copiaclaw.agents.skills.service import init_builtin_skills

        async with pg_manager.get_async_session_context() as session:
            await init_builtin_skills(session)

    await _initialize_startup_component(
        app,
        name="builtin_skills",
        required=True,
        operation=initialize_builtin_skills,
    )

    async def initialize_default_agents() -> None:
        """确保平台至少具有可用的默认 Agent 定义。"""

        from copiaclaw.repositories.agent_repository import AgentRepository

        async with pg_manager.get_async_session_context() as session:
            repository = AgentRepository(session)
            await repository.ensure_default_agent()
            await repository.ensure_general_purpose_subagent()
            await repository.ensure_web_search_subagent()
            await repository.ensure_deep_research_agents()

    await _initialize_startup_component(
        app,
        name="default_agents",
        required=True,
        operation=initialize_default_agents,
    )

    # 初始化内置模型供应商配置
    async def initialize_model_providers() -> None:
        """确保内置模型供应商定义可以从数据库读取。"""

        async with pg_manager.get_async_session_context() as session:
            await ensure_builtin_model_providers_in_db(session)

    await _initialize_startup_component(
        app,
        name="model_providers",
        required=True,
        operation=initialize_model_providers,
    )

    # 初始化模型缓存（v2 模型选择使用）
    async def initialize_model_cache() -> None:
        """用 PostgreSQL 当前供应商事实重建进程内模型缓存。"""

        from copiaclaw.models.providers.cache import model_cache
        from copiaclaw.models.providers.service import get_all_model_providers

        async with pg_manager.get_async_session_context() as session:
            providers = await get_all_model_providers(session)
            model_cache.rebuild(providers)

    await _initialize_startup_component(
        app,
        name="model_cache",
        required=True,
        operation=initialize_model_cache,
    )

    # 初始化知识库管理器
    from copiaclaw.knowledge.runtime import knowledge_base

    await _initialize_startup_component(
        app,
        name="knowledge_base",
        required=True,
        operation=knowledge_base.initialize,
        retry_timeout_seconds=_KNOWLEDGE_BASE_STARTUP_RETRY_SECONDS,
    )

    # 预热 Redis（run 队列）
    try:
        redis = await get_redis_client()
        await redis.ping()
    except Exception as e:
        logger.warning(f"Run queue redis unavailable on startup: {e}")

    await _initialize_startup_component(
        app,
        name="sandbox_provider",
        required=True,
        operation=init_sandbox_provider,
    )

    app.state.startup_complete = True
    logger.info(f"""

░██     ░██                       ░██
 ░██   ░██
  ░██ ░██   ░██    ░██ ░██    ░██ ░██
   ░████    ░██    ░██  ░██  ░██  ░██
    ░██     ░██    ░██   ░█████   ░██
    ░██     ░██   ░███  ░██  ░██  ░██
    ░██      ░█████░██ ░██    ░██ ░██  v{get_version()}

    """)
    logger.info("CopiaClaw backend startup complete")


async def _shutdown_component(name: str, operation: Callable[[], object]) -> None:
    """尽力释放一个已取得或部分取得的资源，并继续执行后续清理。"""

    try:
        result = operation()
        if inspect.isawaitable(result):
            await result
    except Exception as exc:
        logger.error(f"Shutdown component failed: component={name}, type={type(exc).__name__}")


def _close_neo4j_connection() -> object:
    """关闭共享图数据库连接。"""

    from copiaclaw.storage.neo4j import close_shared_neo4j_connection

    return close_shared_neo4j_connection()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """确保 startup 任意阶段失败时仍执行已取得资源的补偿清理。"""

    app.state.startup_complete = False
    app.state.startup_components = {}
    try:
        await _startup(app)
        yield
    finally:
        app.state.startup_complete = False
        await _shutdown_component("sandbox_provider", shutdown_sandbox_provider)
        await _shutdown_component("queue_clients", close_queue_clients)
        await _shutdown_component("neo4j", _close_neo4j_connection)
        await _shutdown_component("postgres", pg_manager.close)
