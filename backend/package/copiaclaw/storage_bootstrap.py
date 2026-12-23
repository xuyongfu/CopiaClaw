"""在 API、worker 与 Sandbox 启动前初始化当前版本 Schema 与运行存储根目录。"""

from __future__ import annotations

import errno
import os
import stat
from pathlib import Path

from copiaclaw.config import get_skill_data_dir, get_skill_projection_dir, get_user_data_dir
from copiaclaw.config.options import ensure_options_in_db
from copiaclaw.storage.postgres.manager import (
    BUSINESS_SCHEMA_VERSION,
    KNOWLEDGE_SCHEMA_VERSION,
    pg_manager,
)

_RUNTIME_UID = 1000
_RUNTIME_GID = 1000
_RUNTIME_ROOT_MODE = 0o700
_DIRECTORY_OPEN_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


def _runtime_storage_roots() -> tuple[Path, Path, Path]:
    """按固定顺序返回由 migrator 初始化的用户与 Skill 运行根目录。"""
    return (get_user_data_dir(), get_skill_data_dir(), get_skill_projection_dir())


def ensure_runtime_storage_roots() -> None:
    """确保运行根目录存在且属于 1000:1000；只处理根目录本身，不遍历业务文件。"""
    for root in _runtime_storage_roots():
        root.mkdir(parents=True, exist_ok=True)
        try:
            root_fd = os.open(root, _DIRECTORY_OPEN_FLAGS)
        except OSError as exc:
            if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
                raise RuntimeError(f"运行存储根目录非法: {root}") from exc
            raise
        try:
            root_stat = os.fstat(root_fd)
            if root_stat.st_uid != _RUNTIME_UID or root_stat.st_gid != _RUNTIME_GID:
                if os.geteuid() != 0:
                    raise PermissionError(f"初始化运行存储根目录所有权需要 root: {root}")
                os.fchown(root_fd, _RUNTIME_UID, _RUNTIME_GID)
            if stat.S_IMODE(root_stat.st_mode) != _RUNTIME_ROOT_MODE:
                os.fchmod(root_fd, _RUNTIME_ROOT_MODE)
        finally:
            os.close(root_fd)


def _require_supported_version(
    domain: str,
    actual: int | None,
    expected: int,
) -> None:
    """只能从未初始化或当前版本继续；旧版本与未知版本一律拒绝。"""
    if actual not in (None, expected):
        raise RuntimeError(f"Unsupported {domain} schema version: {actual}; expected {expected}")


async def _initialize_schema() -> None:
    """创建缺失的当前版本业务/知识 Schema，并记录对应域版本。"""
    if not await pg_manager.schema_version_table_exists() and await pg_manager.has_application_tables():
        raise RuntimeError("检测到未版本化的已有 CopiaClaw Schema；拒绝自动升级旧布局")
    await pg_manager.create_schema_version_table()
    versions = await pg_manager.get_schema_versions()
    business_version = versions.get("business")
    knowledge_version = versions.get("knowledge")
    _require_supported_version("business", business_version, BUSINESS_SCHEMA_VERSION)
    _require_supported_version("knowledge", knowledge_version, KNOWLEDGE_SCHEMA_VERSION)

    if business_version is None:
        await pg_manager.create_business_tables()
        await pg_manager.ensure_business_schema()
        await pg_manager.setup_langgraph_checkpointer()
        await pg_manager.record_schema_version("business", BUSINESS_SCHEMA_VERSION)
    if knowledge_version is None:
        await pg_manager.create_knowledge_tables()
        await pg_manager.ensure_knowledge_schema()
        await pg_manager.record_schema_version("knowledge", KNOWLEDGE_SCHEMA_VERSION)


async def _initialize_system_options() -> None:
    """幂等同步系统配置定义，已有管理员配置值保持不变。"""
    async with pg_manager.get_async_session_context() as session:
        await ensure_options_in_db(session)


async def main() -> None:
    """独占初始化当前数据库 Schema、系统配置定义与运行存储根目录。"""
    pg_manager.initialize()
    try:
        async with pg_manager.schema_migration_lock():
            await _initialize_schema()
            ensure_runtime_storage_roots()
            await _initialize_system_options()
    finally:
        await pg_manager.close()


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
