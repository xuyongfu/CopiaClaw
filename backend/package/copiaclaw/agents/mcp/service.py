"""MCP 服务：MCP 的统一业务逻辑与状态管理。

职责：
- 服务器配置的 CRUD 操作
- 内置配置同步（Code <-> Database）
- Agent 工具检索的统一入口（自动过滤 disabled_tools）
- MCP Client 与 Tools 管理（原位于 agents/common/mcp.py）
"""

import asyncio
import hashlib
import json
import re
from collections.abc import Callable
from typing import Any, cast

from langchain_mcp_adapters.client import MultiServerMCPClient
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from copiaclaw.storage.postgres.models_business import MCPServer
from copiaclaw.utils import logger

# =============================================================================
# === 全局缓存与状态 ===
# =============================================================================

# 保护 MCP 状态的全局锁
_mcp_lock = asyncio.Lock()

# 本地仅缓存工具对象。配置始终以数据库为准，每次按 server_slug 现查。
# cache key 使用 server_slug:config_hash，当配置变化时会自然失效。
_mcp_tools_cache: dict[str, list[Callable[..., Any]]] = {}

# MCP 工具统计信息（用于汇报启用/禁用数量）
_mcp_tools_stats: dict[str, dict[str, int]] = {}
_USER_CONFIGURABLE_TRANSPORTS = ("sse", "streamable_http")

# 默认 MCP 服务器配置（首次运行时导入到数据库）
_DEFAULT_MCP_SERVERS = {
    "mcp-server-chart": {
        "command": "npx",
        "args": ["-y", "@antv/mcp-server-chart"],
        "transport": "stdio",
        "description": "图表生成工具，支持生成各类图表（柱状图、折线图、饼图等）",
        "icon": "📊",
        "tags": ["内置", "图表"],
    },
}
_BUILTIN_MCP_SERVER_SLUGS = tuple(_DEFAULT_MCP_SERVERS)

_RETIRED_BUILTIN_MCP_SERVER_SLUGS = ("sequentialthinking",)

_SYNCED_MCP_FIELDS = (
    "description",
    "transport",
    "url",
    "command",
    "args",
    "env",
    "headers",
    "timeout",
    "sse_read_timeout",
    "tags",
    "icon",
)


class MCPServerNotFoundError(ValueError):
    """表示指定的 MCP 服务器不存在。"""


def is_builtin_mcp_server(server: MCPServer) -> bool:
    """判断 MCP 是否由代码中的内置定义管理。"""
    return server.slug in _BUILTIN_MCP_SERVER_SLUGS


def requires_mcp_stdio_migration(server: MCPServer) -> bool:
    """判断 MCP 是否为升级后需要迁移的用户 stdio 配置。"""
    return server.transport == "stdio" and not is_builtin_mcp_server(server)


def _to_runtime_mcp_config(server: MCPServer) -> dict[str, Any]:
    """生成运行时 MCP 配置，内置连接字段始终以代码定义为准。"""
    if not is_builtin_mcp_server(server):
        return server.to_mcp_config()

    builtin = _DEFAULT_MCP_SERVERS[server.slug]
    config = {
        key: builtin[key]
        for key in ("transport", "url", "command", "args", "env", "headers", "timeout", "sse_read_timeout")
        if builtin.get(key) is not None
    }
    if server.disabled_tools:
        config["disabled_tools"] = server.disabled_tools
    return config


# =============================================================================
# === 核心逻辑（从 agents/common/mcp.py 移入） ===
# =============================================================================


async def ensure_builtin_mcp_servers_in_db() -> None:
    """确保内置 MCP 服务器定义存在于数据库中。"""
    from copiaclaw.storage.postgres.manager import pg_manager

    async with pg_manager.get_async_session_context() as session:
        any_changed = False

        result = await session.execute(
            select(MCPServer).where(
                MCPServer.transport == "stdio",
                ~MCPServer.slug.in_(_BUILTIN_MCP_SERVER_SLUGS),
                MCPServer.enabled == 1,
            )
        )
        for server in result.scalars().all():
            server.enabled = 0
            server.updated_by = "system"
            clear_mcp_server_tools_cache(server.slug)
            any_changed = True
            logger.warning(f"Disabled legacy user stdio MCP server '{server.slug}'")

        for slug in _RETIRED_BUILTIN_MCP_SERVER_SLUGS:
            result = await session.execute(
                select(MCPServer).filter(MCPServer.slug == slug, MCPServer.created_by == "system")
            )
            retired = result.scalar_one_or_none()
            if retired:
                await session.delete(retired)
                clear_mcp_server_tools_cache(slug)
                any_changed = True
                logger.info(f"Removed retired built-in MCP server '{slug}' from database")

        for slug, config in _DEFAULT_MCP_SERVERS.items():
            result = await session.execute(select(MCPServer).filter(MCPServer.slug == slug))
            existing = result.scalar_one_or_none()
            if not existing:
                session.add(
                    MCPServer(
                        slug=slug,
                        name=config.get("name", slug),
                        description=config.get("description"),
                        transport=config["transport"],
                        url=config.get("url"),
                        command=config.get("command"),
                        args=config.get("args"),
                        env=config.get("env"),
                        headers=config.get("headers"),
                        timeout=config.get("timeout"),
                        sse_read_timeout=config.get("sse_read_timeout"),
                        tags=config.get("tags"),
                        icon=config.get("icon"),
                        enabled=0,
                        created_by="system",
                        updated_by="system",
                    )
                )
                any_changed = True
                logger.info(f"Added built-in MCP server '{slug}' to database")
                continue

            server_changed = False
            for field in _SYNCED_MCP_FIELDS:
                next_value = config.get(field)
                if getattr(existing, field) != next_value:
                    setattr(existing, field, next_value)
                    server_changed = True
            if existing.created_by != "system":
                existing.created_by = "system"
                server_changed = True
            if server_changed:
                existing.updated_by = "system"
                any_changed = True

        if any_changed:
            await session.commit()


async def get_mcp_client(
    server_configs: dict[str, Any] | None = None,
) -> MultiServerMCPClient | None:
    """使用给定的服务器配置初始化 MCP 客户端。"""
    try:
        client = MultiServerMCPClient(server_configs)  # pyright: ignore[reportArgumentType]
        logger.info(f"Initialized MCP client with servers: {list(server_configs.keys())}")
        return client
    except Exception as e:
        logger.error("Failed to initialize MCP client: {}", e)
        return None


def to_camel_case(s: str) -> str:
    """将字符串转换为 lowerCamelCase。"""

    # 处理 - 和 _
    s = re.sub(r"[-_]+(.)", lambda m: m.group(1).upper(), s)
    # 首字母小写
    if len(s) > 0:
        s = s[0].lower() + s[1:]
    return s


async def _load_enabled_mcp_server_configs(
    *,
    names: list[str] | None = None,
    db: AsyncSession | None = None,
) -> dict[str, dict[str, Any]]:
    """直接从数据库加载已启用的 MCP 服务器配置。"""
    if db is not None:
        stmt = select(MCPServer).where(
            MCPServer.enabled == 1,
            or_(MCPServer.transport != "stdio", MCPServer.slug.in_(_BUILTIN_MCP_SERVER_SLUGS)),
        )
        if names:
            stmt = stmt.where(MCPServer.slug.in_(names))
        result = await db.execute(stmt)
        servers = result.scalars().all()
        return {server.slug: _to_runtime_mcp_config(server) for server in servers}

    from copiaclaw.storage.postgres.manager import pg_manager

    async with pg_manager.get_async_session_context() as session:
        return await _load_enabled_mcp_server_configs(names=names, db=session)


async def get_enabled_mcp_server_config(server_slug: str, *, db: AsyncSession | None = None) -> dict[str, Any] | None:
    """从数据库获取最新的已启用 MCP 服务器配置。"""
    configs = await _load_enabled_mcp_server_configs(names=[server_slug], db=db)
    return configs.get(server_slug)


async def get_enabled_mcp_server_slugs(*, db: AsyncSession | None = None) -> list[str]:
    """从数据库获取已启用的 MCP 服务器 slug。"""
    if db is not None:
        result = await db.execute(
            select(MCPServer.slug).where(
                MCPServer.enabled == 1,
                or_(MCPServer.transport != "stdio", MCPServer.slug.in_(_BUILTIN_MCP_SERVER_SLUGS)),
            )
        )
        return [name for name in result.scalars().all() if isinstance(name, str)]

    from copiaclaw.storage.postgres.manager import pg_manager

    async with pg_manager.get_async_session_context() as session:
        return await get_enabled_mcp_server_slugs(db=session)


async def get_mcp_tools(
    server_slug: str,
    additional_servers: dict[str, dict[str, Any]] | None = None,
    disabled_tools: list[str] = None,
    cache: bool = True,
    force_refresh: bool = False,
) -> list[Callable[..., Any]]:
    """获取指定服务器的 MCP 工具。

    架构：
    1. 拉取：连接 MCP 服务器获取全部工具。
    2. 缓存：将完整、未过滤的工具列表存入 `_mcp_tools_cache`。
    3. 过滤：根据 `disabled_tools` 参数过滤返回值。

    参数：
        server_slug: 服务器 slug
        additional_servers: 额外的服务器配置
        disabled_tools: 要从返回值中过滤掉的工具名列表（不影响缓存）
        cache: 是否使用/更新缓存（默认：True）
        force_refresh: 是否强制从服务器刷新（默认：False）
    """
    if additional_servers and server_slug in additional_servers:
        server_config = additional_servers[server_slug]
    else:
        server_config = await get_enabled_mcp_server_config(server_slug)

    if server_config is None:
        logger.warning(f"MCP server '{server_slug}' not found in database or disabled")
        return []

    # 配置 hash 直接基于完整配置生成。只要数据库中的配置发生变化，
    # 本地工具缓存 key 就会变化，从而自然触发重建。
    config_payload = json.dumps(server_config, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    config_hash = hashlib.sha256(config_payload.encode("utf-8")).hexdigest()[:16]
    cache_key = f"{server_slug}:{config_hash}"

    all_processed_tools: list[Callable[..., Any]] = []

    async with _mcp_lock:
        if not force_refresh and cache and cache_key in _mcp_tools_cache:
            all_processed_tools = _mcp_tools_cache[cache_key]

    if not all_processed_tools:
        try:
            # disabled_tools 只影响返回值过滤，不参与 MCP client 建连参数。
            client_config = {k: v for k, v in server_config.items() if k not in ("disabled_tools",)}

            client = await get_mcp_client({server_slug: client_config})
            if client is None:
                return []

            raw_tools = cast(list[Any], await client.get_tools())

            server_cc = to_camel_case(server_slug)
            for tool in raw_tools:
                original_name = tool.name
                tool_cc = to_camel_case(original_name)
                unique_id = f"mcp__{server_cc}__{tool_cc}"

                if tool.metadata is None:
                    tool.metadata = {}
                tool.metadata["id"] = unique_id
                # 开启错误处理，防止工具调用抛出 ToolException 时击穿服务
                tool.handle_tool_error = True
                all_processed_tools.append(tool)

            if cache:
                async with _mcp_lock:
                    stale_keys = [
                        key for key in _mcp_tools_cache if key.startswith(f"{server_slug}:") and key != cache_key
                    ]
                    for stale_key in stale_keys:
                        _mcp_tools_cache.pop(stale_key, None)
                    _mcp_tools_cache[cache_key] = all_processed_tools

                global_config_disabled = server_config.get("disabled_tools") or []
                enabled_count = len([t for t in all_processed_tools if t.name not in global_config_disabled])
                _mcp_tools_stats[server_slug] = {
                    "total": len(all_processed_tools),
                    "enabled": enabled_count,
                    "disabled": len(all_processed_tools) - enabled_count,
                }

                logger.info(
                    f"Refreshed MCP tools cache for '{server_slug}' with key '{cache_key}': "
                    f"{len(all_processed_tools)} tools loaded."
                )

        except ExceptionGroup as e:
            logger.warning(f"MCP server '{server_slug}' failed with group error: {e}")
            return []
        except Exception as e:
            logger.exception(f"Failed to load tools from MCP server '{server_slug}': {e}")
            return []

    # 3. 过滤（仅作用于返回值）
    if disabled_tools:
        filtered_tools = [t for t in all_processed_tools if t.name not in disabled_tools]
        logger.debug(
            f"Returning {len(filtered_tools)}/{len(all_processed_tools)} tools for '{server_slug}' "
            f"(filtered {len(disabled_tools)} by argument)"
        )
        return filtered_tools

    return all_processed_tools


async def get_tools_from_all_servers() -> list[Callable[..., Any]]:
    """获取所有已配置 MCP 服务器的全部工具。"""
    server_configs = await _load_enabled_mcp_server_configs()
    all_tools = []
    for server_slug in server_configs:
        tools = await get_mcp_tools(server_slug, additional_servers=server_configs)
        all_tools.extend(tools)
    return all_tools


def clear_mcp_cache() -> None:
    """清空 MCP 工具缓存（便于测试）。"""
    global _mcp_tools_cache, _mcp_tools_stats
    _mcp_tools_cache = {}
    _mcp_tools_stats = {}


def clear_mcp_server_tools_cache(server_slug: str) -> None:
    """清空指定 MCP 服务器的工具缓存。"""
    global _mcp_tools_cache, _mcp_tools_stats
    server_prefix = f"{server_slug}:"
    stale_keys = [key for key in _mcp_tools_cache if key.startswith(server_prefix)]
    for stale_key in stale_keys:
        _mcp_tools_cache.pop(stale_key, None)
    _mcp_tools_stats.pop(server_slug, None)
    logger.info(f"Cleared tools cache for MCP server '{server_slug}'")


def get_mcp_tools_stats(server_slug: str) -> dict[str, int] | None:
    """获取某个 MCP 服务器的工具统计信息。

    返回：
        包含 'total'、'enabled'、'disabled' 计数的字典；不可用时返回 None
    """
    return _mcp_tools_stats.get(server_slug)


# =============================================================================
# === 服务器配置 CRUD ===
# =============================================================================


async def get_mcp_server(db: AsyncSession, slug: str) -> MCPServer | None:
    """按 slug 获取单个服务器配置。"""
    result = await db.execute(select(MCPServer).filter(MCPServer.slug == slug))
    return result.scalar_one_or_none()


async def get_all_mcp_servers(db: AsyncSession) -> list[MCPServer]:
    """获取全部服务器配置。"""
    result = await db.execute(select(MCPServer))
    return list(result.scalars().all())


async def create_mcp_server(
    db: AsyncSession,
    slug: str,
    name: str,
    transport: str,
    url: str = None,
    description: str = None,
    headers: dict = None,
    timeout: int = None,
    sse_read_timeout: int = None,
    tags: list = None,
    icon: str = None,
    created_by: str = None,
) -> MCPServer:
    """创建服务器。"""
    if slug in _BUILTIN_MCP_SERVER_SLUGS:
        raise ValueError("系统内置 MCP 的 slug 由代码保留，无法通过接口创建")
    if transport not in _USER_CONFIGURABLE_TRANSPORTS:
        raise ValueError("用户创建的 MCP 仅支持 sse 或 streamable_http，不允许启动 stdio 本地进程")

    existing = await get_mcp_server(db, slug)
    if existing:
        raise ValueError(f"Server slug '{slug}' already exists")

    server = MCPServer(
        slug=slug,
        name=name,
        description=description,
        transport=transport,
        url=url,
        headers=headers,
        timeout=timeout,
        sse_read_timeout=sse_read_timeout,
        tags=tags,
        icon=icon,
        enabled=1,
        created_by=created_by,
        updated_by=created_by,
    )
    db.add(server)
    await db.commit()
    await db.refresh(server)

    clear_mcp_server_tools_cache(slug)

    logger.info(f"Created MCP server '{slug}'")
    return server


async def update_mcp_server(
    db: AsyncSession,
    slug: str,
    name: str = None,
    description: str = None,
    transport: str = None,
    url: str = None,
    headers: dict = None,
    timeout: int = None,
    sse_read_timeout: int = None,
    tags: list = None,
    icon: str = None,
    updated_by: str = None,
) -> MCPServer:
    """更新服务器配置。"""
    server = await get_mcp_server(db, slug)
    if not server:
        raise MCPServerNotFoundError(f"Server '{slug}' does not exist")
    if is_builtin_mcp_server(server):
        raise PermissionError("系统内置 MCP 的连接配置由代码管理，无法通过接口修改")

    next_transport = transport or server.transport
    if next_transport not in _USER_CONFIGURABLE_TRANSPORTS:
        raise ValueError("用户创建的 MCP 仅支持 sse 或 streamable_http，不允许启动 stdio 本地进程")

    next_url = url if url is not None else server.url
    if not next_url or not next_url.strip():
        raise ValueError(f"传输类型为 {next_transport} 时，url 必填")

    if name is not None:
        server.name = name
    if description is not None:
        server.description = description
    if transport is not None:
        server.transport = transport
    if url is not None:
        server.url = url
    server.command = None
    server.args = None
    server.env = None
    if headers is not None:
        server.headers = headers
    if timeout is not None:
        server.timeout = timeout
    if sse_read_timeout is not None:
        server.sse_read_timeout = sse_read_timeout
    if tags is not None:
        server.tags = tags
    if icon is not None:
        server.icon = icon
    if updated_by is not None:
        server.updated_by = updated_by

    await db.commit()
    await db.refresh(server)

    clear_mcp_server_tools_cache(slug)

    logger.info(f"Updated MCP server '{slug}'")
    return server


async def delete_mcp_server(db: AsyncSession, slug: str) -> bool:
    """删除服务器。"""
    server = await get_mcp_server(db, slug)
    if not server:
        return False

    await db.delete(server)
    await db.commit()

    clear_mcp_server_tools_cache(slug)

    logger.info(f"Deleted MCP server '{slug}'")
    return True


# =============================================================================
# === 工具管理 ===
# =============================================================================


async def set_server_enabled(
    db: AsyncSession, slug: str, enabled: bool, updated_by: str = None
) -> tuple[bool, MCPServer]:
    """设置服务器的启用状态。"""
    server = await get_mcp_server(db, slug)
    if not server:
        raise MCPServerNotFoundError(f"Server '{slug}' does not exist")
    if enabled and requires_mcp_stdio_migration(server):
        raise ValueError("历史 stdio MCP 已被禁用，请改为 sse 或 streamable_http 后再启用")

    server.enabled = 1 if enabled else 0
    if updated_by is not None:
        server.updated_by = updated_by
    await db.commit()

    is_enabled = bool(server.enabled)
    clear_mcp_server_tools_cache(slug)

    logger.info(f"Set MCP server '{slug}' enabled={is_enabled}")
    return is_enabled, server


async def toggle_tool_enabled(
    db: AsyncSession,
    server_slug: str,
    tool_name: str,
    updated_by: str = None,
) -> tuple[bool, MCPServer]:
    """切换单个工具的启用状态。

    参数：
        db: 数据库会话
        server_slug: 服务器 slug
        tool_name: 工具名称
        updated_by: 更新者

    返回：
        (enabled, server): 工具启用状态与更新后的服务器对象
    """
    server = await get_mcp_server(db, server_slug)
    if not server:
        raise MCPServerNotFoundError(f"Server '{server_slug}' does not exist")

    disabled_tools = list(server.disabled_tools or [])

    if tool_name in disabled_tools:
        disabled_tools.remove(tool_name)
        enabled = True
    else:
        disabled_tools.append(tool_name)
        enabled = False

    server.disabled_tools = disabled_tools
    if updated_by is not None:
        server.updated_by = updated_by
    await db.commit()

    # 清空工具缓存（下次获取时重新过滤）
    clear_mcp_server_tools_cache(server_slug)

    logger.info(f"Toggled tool '{tool_name}' for server '{server_slug}' enabled={enabled}")
    return enabled, server


# =============================================================================
# === 统一入口（包装函数） ===
# =============================================================================


async def get_enabled_mcp_tools(server_slug: str) -> list:
    """获取 MCP 服务器工具（自动过滤 disabled_tools）。

    供 Agent 使用的统一入口，自动完成：
    1. 从数据库获取最新的服务器配置
    2. 获取全部工具
    3. 过滤掉 disabled_tools

    参数：
        server_slug: 服务器 slug

    返回：
        已启用工具列表
    """
    config = await get_enabled_mcp_server_config(server_slug)
    if config is None:
        logger.warning(f"MCP server '{server_slug}' not found in database or disabled")
        return []

    disabled_tools = config.get("disabled_tools") or []
    return await get_mcp_tools(server_slug, additional_servers={server_slug: config}, disabled_tools=disabled_tools)


async def get_servers_config(names: list[str]) -> dict[str, dict[str, Any]]:
    """批量获取服务器配置。

    参数：
        names: 服务器名称列表

    返回：
        {name: config} 字典，仅包含找到的服务器
    """
    return await _load_enabled_mcp_server_configs(names=names)


async def get_all_mcp_tools(server_slug: str) -> list:
    """获取某个 MCP 服务器的全部工具（不过滤）。

    供管理界面展示工具列表，支持查看全部工具及其启用状态。
    不会更新全局工具缓存，以免污染 Agent 的过滤视图。

    参数：
        server_slug: 服务器 slug

    返回：
        全部工具列表（未过滤）
    """
    config = await get_enabled_mcp_server_config(server_slug)
    if config is None:
        logger.warning(f"MCP server '{server_slug}' not found in database or disabled")
        return []

    # 获取全部工具（不过滤、强制刷新、不更新缓存）
    return await get_mcp_tools(
        server_slug,
        additional_servers={server_slug: config},
        disabled_tools=[],
        cache=False,
        force_refresh=True,
    )
