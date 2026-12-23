"""覆盖 PostgreSQL 当前版本 Schema 契约：业务/知识元数据隔离、版本校验与 fresh schema 必需 DDL。"""
from __future__ import annotations

from contextlib import asynccontextmanager

import pytest

from copiaclaw.storage.postgres.manager import (
    BUSINESS_SCHEMA_VERSION,
    KNOWLEDGE_SCHEMA_VERSION,
    BusinessBase,
    KnowledgeBase,
    PostgresManager,
)
from copiaclaw.storage.postgres.models_business import AgentRun


def test_business_and_knowledge_metadata_are_disjoint():
    """业务与知识域 metadata 保持独立，迁移器分别创建两个域。"""

    assert BusinessBase is not KnowledgeBase
    assert "users" in BusinessBase.metadata.tables
    assert "knowledge_bases" not in BusinessBase.metadata.tables
    assert "evaluation_runs" not in BusinessBase.metadata.tables
    assert "knowledge_bases" in KnowledgeBase.metadata.tables
    assert "evaluation_runs" in KnowledgeBase.metadata.tables
    assert "users" not in KnowledgeBase.metadata.tables


@pytest.mark.asyncio
async def test_require_current_schema_rejects_missing_or_incompatible_domains(monkeypatch):
    """验证缺少任一 Schema 域或版本不匹配时失败，版本匹配时通过。"""
    manager = PostgresManager()

    monkeypatch.setattr(manager, "get_schema_versions", lambda: _async_value({}))
    with pytest.raises(RuntimeError, match=r"business=missing .*knowledge=missing"):
        await manager.require_current_schema()

    monkeypatch.setattr(manager, "get_schema_versions", lambda: _async_value({"business": 99}))
    with pytest.raises(RuntimeError, match=r"business=99"):
        await manager.require_current_schema()

    monkeypatch.setattr(
        manager,
        "get_schema_versions",
        lambda: _async_value({"business": BUSINESS_SCHEMA_VERSION, "knowledge": KNOWLEDGE_SCHEMA_VERSION}),
    )
    await manager.require_current_schema()


async def _async_value(value):
    """把常量包装为 awaitable，供替换异步版本查询。"""
    return value


def test_project_uid_foreign_key_has_schema_convergence_name():
    """ORM fresh schema 必须与后续收敛 SQL 使用同一 FK 名称。"""
    projects = BusinessBase.metadata.tables["projects"]

    assert [constraint.name for constraint in projects.foreign_key_constraints] == ["fk_projects_uid_users"]


def test_project_lifecycle_columns_and_constraint_are_in_fresh_schema():
    """Fresh schema 与升级收敛必须共享 Project 软删除契约。"""
    projects = BusinessBase.metadata.tables["projects"]

    assert projects.c.status.nullable is False
    assert "deleted_at" in projects.c
    assert "ck_projects_status" in {constraint.name for constraint in projects.constraints}


def test_agent_run_serialization_does_not_project_removed_redis_cursor():
    """AgentRun 序列化不再暴露已删除的 Redis 游标字段。"""
    run = AgentRun(
        id="run-1",
        conversation_thread_id="thread-1",
        runtime_scope_id="thread-1",
        agent_slug="main",
        uid="user-1",
        request_id="request-1",
        input_payload={},
    )

    assert "last_event_id" not in AgentRun.__table__.c
    assert "last_event_id" not in run.to_dict()


class _RecordingConnection:
    """记录执行语句文本的假连接。"""
    def __init__(self):
        """初始化语句记录列表。"""
        self.statements: list[str] = []

    async def execute(self, statement, params=None):
        """追加语句文本并忽略参数。"""
        self.statements.append(str(statement))


class _RecordingBegin:
    """为假引擎提供返回记录连接的异步事务上下文。"""
    def __init__(self, connection: _RecordingConnection):
        """保存底层记录连接。"""
        self.connection = connection

    async def __aenter__(self):
        """返回记录连接本身。"""
        return self.connection

    async def __aexit__(self, exc_type, exc, tb):
        """不压制异常并结束事务上下文。"""
        return False


class _RecordingEngine:
    """提供 begin() 返回记录事务上下文的假引擎。"""
    def __init__(self, connection: _RecordingConnection):
        """保存记录连接。"""
        self.connection = connection

    def begin(self):
        """返回包装该连接的记录事务上下文。"""
        return _RecordingBegin(self.connection)


@asynccontextmanager
async def _recording_manager():
    """用记录引擎临时替换 PostgresManager 引擎的异步上下文，退出时恢复原状态。"""
    manager = PostgresManager()
    original_initialized = manager._initialized
    original_engine = manager.async_engine
    connection = _RecordingConnection()

    manager._initialized = True
    manager.async_engine = _RecordingEngine(connection)
    try:
        yield manager, connection
    finally:
        manager._initialized = original_initialized
        manager.async_engine = original_engine


@pytest.mark.asyncio
async def test_ensure_business_schema_creates_project_and_current_run_columns_without_legacy_repairs():
    """当前 Schema 收敛只创建当前对象，不再回填或删除旧版本列。"""
    async with _recording_manager() as (manager, connection):
        await manager.ensure_business_schema()

    statements = "\n".join(connection.statements)

    assert "SET agent_slug = agent_id" not in statements
    assert "SET conversation_thread_id = thread_id" not in statements
    assert "DROP COLUMN IF EXISTS agent_id" not in statements
    assert "DROP COLUMN IF EXISTS thread_id" not in statements
    assert "ALTER TABLE IF EXISTS agent_runs DROP COLUMN IF EXISTS last_event_id" not in statements
    assert "ALTER TABLE IF EXISTS conversations DROP COLUMN IF EXISTS workdir_path" not in statements
    assert "ALTER TABLE IF EXISTS conversations DROP CONSTRAINT IF EXISTS ck_conversations_workdir_binding" not in statements
    assert "ADD COLUMN IF NOT EXISTS status VARCHAR(20) NOT NULL DEFAULT 'active'" in statements
    assert "ADD COLUMN IF NOT EXISTS deleted_at" in statements
    assert "ADD CONSTRAINT ck_projects_status" in statements


@pytest.mark.asyncio
async def test_ensure_business_schema_adds_current_run_timing_and_fact_columns():
    """当前 Schema 收敛补充 Run 时间、Manifest、租约与审计字段，而不删除旧游标。"""
    async with _recording_manager() as (manager, connection):
        await manager.ensure_business_schema()

    for column in ("prepared_at", "first_output_at", "first_model_request_at"):
        assert (
            f"ALTER TABLE IF EXISTS agent_runs ADD COLUMN IF NOT EXISTS {column} TIMESTAMP WITHOUT TIME ZONE"
            in connection.statements
        )
    statements = "\n".join(connection.statements)
    assert "agent_runs ADD COLUMN IF NOT EXISTS manifest JSONB" in statements
    assert "CREATE TABLE IF NOT EXISTS agent_run_attempts" in statements
    assert "CREATE UNIQUE INDEX IF NOT EXISTS uq_agent_runs_one_active_per_thread" in statements
    assert "WITH duplicated_active_runs AS" not in statements
    assert "active_run_migration_conflict" not in statements


@pytest.mark.asyncio
async def test_ensure_business_schema_adds_unviewed_column_without_legacy_backfill():
    """当前 Schema 只补充 last_viewed_run_id 列，不再回填历史会话。"""
    async with _recording_manager() as (manager, connection):
        await manager.ensure_business_schema()

    statements = "\n".join(connection.statements)
    assert "ALTER TABLE IF EXISTS conversations ADD COLUMN IF NOT EXISTS last_viewed_run_id VARCHAR(64)" in statements
    assert "SET last_viewed_run_id = r.run_id" not in statements
    assert "SELECT EXISTS (SELECT 1 FROM conversations WHERE last_viewed_run_id IS NULL)" not in statements


@pytest.mark.asyncio
async def test_ensure_business_schema_creates_user_config_table():
    """验证业务 Schema 收敛创建 user_config 表及默认字段。"""
    async with _recording_manager() as (manager, connection):
        await manager.ensure_business_schema()

    statements = "\n".join(connection.statements)

    assert "CREATE TABLE IF NOT EXISTS user_config" in statements
    assert "enable_memory BOOLEAN NOT NULL DEFAULT FALSE" in statements


@pytest.mark.asyncio
async def test_ensure_business_schema_creates_generic_config_options_table():
    """验证创建 config_options 表结构及唯一键索引。"""
    async with _recording_manager() as (manager, connection):
        await manager.ensure_business_schema()

    statements = "\n".join(connection.statements)

    assert "CREATE TABLE IF NOT EXISTS config_options" in statements
    assert "params JSONB NOT NULL" in statements
    assert "value JSONB NOT NULL" in statements
    assert "CREATE UNIQUE INDEX IF NOT EXISTS ix_config_options_key" in statements


@pytest.mark.asyncio
async def test_ensure_business_schema_adds_run_origin_snapshot_columns():
    """验证为 Run 与 Request 补充来源渠道、外部 ID 与来源元数据列。"""
    async with _recording_manager() as (manager, connection):
        await manager.ensure_business_schema()

    statements = "\n".join(connection.statements)
    assert "agent_runs ADD COLUMN IF NOT EXISTS source VARCHAR(32)" in statements
    assert "agent_runs ADD COLUMN IF NOT EXISTS channel VARCHAR(32)" in statements
    assert "agent_runs ADD COLUMN IF NOT EXISTS external_id VARCHAR(128)" in statements
    assert "agent_runs ADD COLUMN IF NOT EXISTS origin_metadata JSONB" in statements
    assert "agent_run_requests ADD COLUMN IF NOT EXISTS channel VARCHAR(32)" in statements
    assert "agent_run_requests ADD COLUMN IF NOT EXISTS external_id VARCHAR(128)" in statements
    assert "agent_run_requests ADD COLUMN IF NOT EXISTS origin_metadata JSONB" in statements


@pytest.mark.asyncio
async def test_ensure_business_schema_adds_idempotent_agent_run_lease_columns_and_index():
    """验证幂等添加 Run 执行所有权（worker/heartbeat/lease）列并建立过期扫描索引。"""
    async with _recording_manager() as (manager, connection):
        await manager.ensure_business_schema()

    statements = "\n".join(connection.statements)
    assert "agent_runs ADD COLUMN IF NOT EXISTS worker_id VARCHAR(128)" in statements
    assert "agent_runs ADD COLUMN IF NOT EXISTS heartbeat_at TIMESTAMP WITHOUT TIME ZONE" in statements
    assert "agent_runs ADD COLUMN IF NOT EXISTS lease_expires_at TIMESTAMP WITHOUT TIME ZONE" in statements
    assert "CREATE INDEX IF NOT EXISTS ix_agent_runs_status_lease_expires" in statements


@pytest.mark.asyncio
async def test_ensure_business_schema_adds_nonterminal_run_shape_constraint_without_scanning_history():
    """验证非终态 Run 形状约束以 NOT VALID 幂等添加，避免扫描历史数据。"""
    async with _recording_manager() as (manager, connection):
        await manager.ensure_business_schema()

    statements = "\n".join(connection.statements)
    assert "ck_agent_runs_nonterminal_shape" in statements
    assert "run_type = 'resume'" in statements
    assert "run_type = 'subagent'" in statements
    assert "NOT VALID" in statements
    assert "EXCEPTION WHEN duplicate_object" in statements


@pytest.mark.asyncio
async def test_ensure_business_schema_creates_api_key_columns_without_legacy_data_cleanup():
    """当前 Schema 收敛只补充 API Key 约束与列，不再清理旧版本数据。"""
    async with _recording_manager() as (manager, connection):
        await manager.ensure_business_schema()

    statements = "\n".join(connection.statements)

    assert "UPDATE cli_auth_sessions" not in statements
    assert "DELETE FROM api_keys WHERE user_id IS NULL" not in statements
    assert "users.is_deleted <> 0" not in statements
    assert "ALTER TABLE IF EXISTS api_keys ALTER COLUMN user_id SET NOT NULL" in statements
    assert "ALTER TABLE IF EXISTS api_keys ADD COLUMN IF NOT EXISTS request_id VARCHAR(64)" in statements
    assert "ALTER TABLE IF EXISTS api_keys ADD COLUMN IF NOT EXISTS intent_hash VARCHAR(64)" in statements
    assert (
        "ALTER TABLE IF EXISTS api_keys ADD COLUMN IF NOT EXISTS revoked_at TIMESTAMP WITHOUT TIME ZONE" in statements
    )
    assert "CREATE UNIQUE INDEX IF NOT EXISTS ix_api_keys_request_id" in statements
    assert "CREATE INDEX IF NOT EXISTS ix_api_keys_revoked_at" in statements


@pytest.mark.asyncio
async def test_share_config_schema_keeps_current_columns_without_legacy_rewrites():
    """Agent/skill/knowledge share_config 只保留当前列定义，不再重写旧版本数据。"""
    async with _recording_manager() as (manager, connection):
        await manager.ensure_business_schema()
        await manager.ensure_knowledge_schema()

    statements = "\n".join(connection.statements)
    assert "UPDATE agents SET share_config = jsonb_build_object" not in statements
    assert "UPDATE skills SET share_config = jsonb_build_object" not in statements
    assert "UPDATE knowledge_bases SET share_config = jsonb_build_object" not in statements
    assert "ALTER TABLE IF EXISTS agents ALTER COLUMN share_config TYPE JSONB USING share_config::jsonb" in statements
    assert "ALTER TABLE IF EXISTS skills ALTER COLUMN share_config TYPE JSONB USING share_config::jsonb" in statements
    assert "ALTER TABLE IF EXISTS agents ALTER COLUMN share_config DROP DEFAULT" in statements
    assert "ALTER TABLE IF EXISTS skills ALTER COLUMN share_config DROP DEFAULT" in statements


@pytest.mark.asyncio
async def test_ensure_knowledge_schema_creates_graph_objects_without_legacy_data_backfills():
    """知识 Schema 收敛创建图谱表、索引与字段，不再回填旧 chunk/entity/triple 数据。"""
    async with _recording_manager() as (manager, connection):
        await manager.ensure_knowledge_schema()

    statements = "\n".join(connection.statements)

    assert "UPDATE knowledge_chunks" not in statements
    assert "UPDATE knowledge_graph_entities AS entity" not in statements
    assert "UPDATE knowledge_graph_triples AS triple" not in statements
    assert "CREATE TABLE IF NOT EXISTS knowledge_graph_entities" in statements
    assert "CREATE TABLE IF NOT EXISTS knowledge_graph_triples" in statements
    assert "ix_knowledge_chunks_graph_extraction_status" in statements
    assert "CREATE INDEX IF NOT EXISTS ix_knowledge_graph_entities_vector_pending" in statements
