"""API Key 当前版本 Schema 约束与幂等初始化在真实 PostgreSQL 上的集成测试。"""

from __future__ import annotations

import os
import uuid

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import create_async_engine

from copiaclaw.storage.postgres.manager import PostgresManager

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


def _scoped_manager(engine) -> PostgresManager:
    """创建不触碰进程单例的隔离 schema manager。"""

    manager = object.__new__(PostgresManager)
    PostgresManager.__init__(manager)
    manager.async_engine = engine
    manager._initialized = True
    return manager


async def test_api_key_schema_constraints_are_idempotent_on_current_schema() -> None:
    """当前版本 API Key 约束由初始化幂等创建，缺失用户与重复 request_id 均被拒绝。"""
    schema = f"pytest_api_key_schema_{uuid.uuid4().hex[:16]}"
    admin_engine = create_async_engine(os.environ["POSTGRES_URL"], pool_pre_ping=True)
    scoped_engine = None

    try:
        async with admin_engine.begin() as connection:
            await connection.execute(text(f'CREATE SCHEMA "{schema}"'))

        scoped_engine = create_async_engine(
            os.environ["POSTGRES_URL"],
            pool_pre_ping=True,
            connect_args={"server_settings": {"search_path": schema}},
        )
        manager = _scoped_manager(scoped_engine)
        await manager.create_business_tables()
        await manager.ensure_business_schema()
        await manager.ensure_business_schema()

        async with scoped_engine.begin() as connection:
            columns = {
                row.column_name: row.is_nullable
                for row in (
                    await connection.execute(
                        text(
                            """
                            SELECT column_name, is_nullable
                            FROM information_schema.columns
                            WHERE table_schema = :schema AND table_name = 'api_keys'
                            """
                        ),
                        {"schema": schema},
                    )
                )
            }
            indexes = {
                row.indexname: row.indexdef
                for row in (
                    await connection.execute(
                        text(
                            """
                            SELECT indexname, indexdef
                            FROM pg_indexes
                            WHERE schemaname = :schema AND tablename = 'api_keys'
                            """
                        ),
                        {"schema": schema},
                    )
                )
            }
            active_user_id = await connection.scalar(
                text(
                    """
                    INSERT INTO users (
                        username, uid, password_hash, role, login_failed_count, is_deleted
                    ) VALUES (
                        'schema active', 'schema_active', '$argon2id$placeholder', 'user', 0, 0
                    ) RETURNING id
                    """
                )
            )
            await connection.execute(
                text(
                    """
                    INSERT INTO api_keys (
                        key_hash, key_prefix, request_id, name, user_id, is_enabled, created_by
                    ) VALUES (
                        'active-hash', 'active-prefix', 'request-1', 'active key', :user_id, TRUE, 'schema'
                    )
                    """
                ),
                {"user_id": active_user_id},
            )

        assert {"request_id", "intent_hash", "revoked_at"} <= columns.keys()
        assert columns["user_id"] == "NO"
        assert columns["request_id"] == "YES"
        assert "UNIQUE" in indexes["ix_api_keys_request_id"]
        assert "ix_api_keys_revoked_at" in indexes

        with pytest.raises(IntegrityError):
            async with scoped_engine.begin() as connection:
                await connection.execute(
                    text(
                        """
                        INSERT INTO api_keys (
                            key_hash, key_prefix, request_id, name, user_id, is_enabled, created_by
                        ) VALUES (
                            'duplicate-request-hash', 'duplicate-pref', 'request-1', 'duplicate request',
                            :user_id, TRUE, 'schema'
                        )
                        """
                    ),
                    {"user_id": active_user_id},
                )

        with pytest.raises(IntegrityError):
            async with scoped_engine.begin() as connection:
                await connection.execute(
                    text(
                        """
                        INSERT INTO api_keys (
                            key_hash, key_prefix, name, user_id, is_enabled, created_by
                        ) VALUES (
                            'missing-user-hash', 'missing-user', 'missing user', NULL, TRUE, 'schema'
                        )
                        """
                    )
                )
    finally:
        if scoped_engine is not None:
            await scoped_engine.dispose()
        async with admin_engine.begin() as connection:
            await connection.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        await admin_engine.dispose()
