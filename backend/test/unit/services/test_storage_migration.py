"""存储迁移编排单元测试：校验停机证明、Schema 版本升级顺序、初始化与非破坏性收敛边界。"""
from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from copiaclaw import storage_migration
from copiaclaw.storage_migrations.v071_workdirs import (
    V071ConversationBinding,
    V071WorkdirBinding,
    V071WorkdirMigrationPlan,
)


class _Session:
    """记录迁移语句执行与提交的异步会话桩。"""
    def __init__(self, calls: list[object] | None = None):
        """保存可选的调用记录列表，None 表示无需观测语句。"""
        self.calls = calls

    async def execute(self, statement):
        """在提供记录列表时追加 execute 事件与 SQL 字符串。"""
        if self.calls is not None:
            self.calls.append(("execute", str(statement)))

    async def commit(self):
        """事务提交桩，行为为空操作。"""
        return None


@pytest.mark.asyncio
async def test_storage_migration_reads_legacy_schema_before_cutover(monkeypatch):
    """旧 v1.0.0 布局必须在 business schema DDL 前读取 workdir 计划，并在停机证明后导入绑定，验证完成后才清理线程来源，最后关闭连接。"""
    calls: list[object] = []
    sessions = [_Session(), _Session(), _Session(calls), _Session()]

    @asynccontextmanager
    async def session_context():
        """按顺序弹出预置的 _Session 供迁移阶段使用。"""
        yield sessions.pop(0)

    manager = SimpleNamespace(
        initialize=lambda: calls.append("initialize"),
        schema_migration_lock=lambda: _async_context(calls, "schema_lock"),
        create_schema_version_table=lambda: _record(calls, "create_schema_version_table"),
        get_schema_versions=lambda: _async_value({}),
        record_schema_version=lambda domain, version: _record(calls, f"version:{domain}:{version}"),
        create_business_tables=lambda: _record(calls, "create_business_tables"),
        create_knowledge_tables=lambda: _record(calls, "create_knowledge_tables"),
        ensure_business_schema=lambda: _record(calls, "ensure_business_schema"),
        ensure_knowledge_schema=lambda: _record(calls, "ensure_knowledge_schema"),
        setup_langgraph_checkpointer=lambda: _record(calls, "setup_langgraph_checkpointer"),
        get_async_session_context=session_context,
        close=lambda: _record(calls, "close"),
    )
    workdirs = (V071WorkdirBinding("workdir-1", "user-1"),)
    conversations = (V071ConversationBinding("thread-1", "user-1", "workdir-1"),)

    async def read_bindings(_db):
        """记录计划读取动作并返回预置的 v1.0.0 workdir 迁移计划。"""
        calls.append("read_v071_workdir_plan")
        return V071WorkdirMigrationPlan(True, workdirs, conversations)

    monkeypatch.setattr(storage_migration, "pg_manager", manager)
    monkeypatch.setattr(storage_migration, "read_v071_workdir_plan", read_bindings)
    monkeypatch.setattr(storage_migration, "_require_quiescence_proof", lambda: calls.append("proof"))
    monkeypatch.setattr(
        storage_migration,
        "_converge_database_state",
        lambda *, fail_nonterminal_runs: _record(calls, f"converge:{fail_nonterminal_runs}"),
    )
    monkeypatch.setattr(
        storage_migration,
        "import_v071_workdirs",
        lambda actual_workdirs, actual_conversations: calls.append(("import", actual_workdirs, actual_conversations)),
    )
    monkeypatch.setattr(storage_migration, "rewrite_v071_workdir_paths", lambda _db: _record(calls, "rewrite"))
    monkeypatch.setattr(storage_migration, "verify_workdir_bindings", lambda _db: _record(calls, "verify"))
    monkeypatch.setattr(
        storage_migration,
        "cleanup_v071_thread_sources",
        lambda actual_conversations: calls.append(("cleanup", actual_conversations)),
    )
    monkeypatch.setattr(storage_migration, "migrate_shared_skills", lambda _db: _record(calls, "skills"))
    monkeypatch.setattr(storage_migration, "mark_v071_skills_migrated", lambda: calls.append("mark_skills"))
    monkeypatch.setattr(
        storage_migration,
        "migrate_runtime_storage_identity",
        lambda: calls.append("runtime_identity"),
    )
    monkeypatch.setattr(storage_migration, "_legacy_skill_roots_exist", lambda: False)
    monkeypatch.setattr(storage_migration, "_legacy_system_config_exists", lambda: False)
    monkeypatch.setattr(storage_migration, "runtime_storage_requires_quiescence", lambda: True)

    await storage_migration.main()

    assert calls.index("read_v071_workdir_plan") < calls.index("ensure_business_schema")
    assert calls.index("proof") < calls.index(("import", workdirs, conversations))
    assert calls.index(("import", workdirs, conversations)) < calls.index("ensure_business_schema")
    assert calls.index("verify") < calls.index(("cleanup", conversations))
    assert calls.index("mark_skills") < calls.index("runtime_identity")
    assert calls[-1] == "close"


@pytest.mark.asyncio
async def test_storage_migration_rejects_v071_schema_without_quiescence_proof(monkeypatch, tmp_path):
    """检测到需迁移 v1.0.0 布局但缺少停机证明时必须报错，且锁内不执行后续迁移步骤。"""
    calls: list[str] = []

    @asynccontextmanager
    async def session_context():
        """返回单次迁移会话桩。"""
        yield _Session()

    manager = SimpleNamespace(
        initialize=lambda: None,
        schema_migration_lock=lambda: _async_context(calls, "schema_lock"),
        create_schema_version_table=lambda: _record(calls, "create_schema_version_table"),
        get_schema_versions=lambda: _async_value({}),
        record_schema_version=lambda domain, version: _record(calls, f"version:{domain}:{version}"),
        create_business_tables=lambda: _record(calls, "create"),
        create_knowledge_tables=lambda: _record(calls, "create_knowledge"),
        ensure_business_schema=lambda: _record(calls, "schema"),
        ensure_knowledge_schema=lambda: _record(calls, "knowledge_schema"),
        setup_langgraph_checkpointer=lambda: _record(calls, "checkpoint"),
        get_async_session_context=session_context,
        close=lambda: _record(calls, "close"),
    )
    monkeypatch.setattr(storage_migration, "pg_manager", manager)
    monkeypatch.setattr(
        storage_migration,
        "read_v071_workdir_plan",
        lambda _db: _async_value(V071WorkdirMigrationPlan(True, (), ())),
    )
    monkeypatch.setattr(storage_migration, "_legacy_skill_roots_exist", lambda: False)
    monkeypatch.setattr(storage_migration, "_legacy_system_config_exists", lambda: False)
    monkeypatch.setattr(storage_migration, "runtime_storage_requires_quiescence", lambda: False)
    monkeypatch.setenv("COPIACLAW_STORAGE_MIGRATION_QUIESCENCE_FILE", str(tmp_path / "missing"))
    monkeypatch.delenv("COPIACLAW_STORAGE_MIGRATION_QUIESCENCE_TOKEN", raising=False)

    with pytest.raises(RuntimeError, match="migrate-storage.sh"):
        await storage_migration.main()

    assert calls == ["schema_lock", "close"]


@pytest.mark.asyncio
async def test_current_schema_skips_schema_ddl(monkeypatch):
    """Schema 版本已是最新时跳过业务/知识表 DDL 与 checkpointer 初始化，但执行非破坏性收敛。"""
    calls: list[str] = []
    sessions = [_Session(), _Session(), _Session()]

    @asynccontextmanager
    async def session_context():
        """按顺序弹出预置的 _Session 供迁移阶段使用。"""
        yield sessions.pop(0)

    manager = SimpleNamespace(
        initialize=lambda: calls.append("initialize"),
        schema_migration_lock=lambda: _async_context(calls, "schema_lock"),
        create_schema_version_table=lambda: _record(calls, "create_schema_version_table"),
        get_schema_versions=lambda: _async_value(
            {
                "business": storage_migration.BUSINESS_SCHEMA_VERSION,
                "knowledge": storage_migration.KNOWLEDGE_SCHEMA_VERSION,
            }
        ),
        record_schema_version=lambda domain, version: _record(calls, f"version:{domain}:{version}"),
        create_business_tables=lambda: _record(calls, "create_business"),
        create_knowledge_tables=lambda: _record(calls, "create_knowledge"),
        ensure_business_schema=lambda: _record(calls, "business_schema"),
        ensure_knowledge_schema=lambda: _record(calls, "knowledge_schema"),
        setup_langgraph_checkpointer=lambda: _record(calls, "checkpoint"),
        get_async_session_context=session_context,
        close=lambda: _record(calls, "close"),
    )
    monkeypatch.setattr(storage_migration, "pg_manager", manager)
    monkeypatch.setattr(
        storage_migration,
        "read_v071_workdir_plan",
        lambda _db: _async_value(V071WorkdirMigrationPlan(False, (), ())),
    )
    monkeypatch.setattr(storage_migration, "_legacy_skill_roots_exist", lambda: False)
    monkeypatch.setattr(storage_migration, "_legacy_system_config_exists", lambda: False)
    monkeypatch.setattr(storage_migration, "runtime_storage_requires_quiescence", lambda: False)
    monkeypatch.setattr(
        storage_migration,
        "_converge_database_state",
        lambda *, fail_nonterminal_runs: _record(calls, f"converge:{fail_nonterminal_runs}"),
    )
    monkeypatch.setattr(storage_migration, "migrate_shared_skills", lambda _db: _record(calls, "skills"))
    monkeypatch.setattr(storage_migration, "mark_v071_skills_migrated", lambda: calls.append("mark_skills"))
    monkeypatch.setattr(storage_migration, "migrate_runtime_storage_identity", lambda: calls.append("runtime_identity"))

    await storage_migration.main()

    assert {
        "create_business",
        "create_knowledge",
        "business_schema",
        "knowledge_schema",
        "checkpoint",
        f"version:business:{storage_migration.BUSINESS_SCHEMA_VERSION}",
        f"version:knowledge:{storage_migration.KNOWLEDGE_SCHEMA_VERSION}",
    }.isdisjoint(calls)
    assert "converge:False" in calls


@pytest.mark.asyncio
@pytest.mark.parametrize("unsupported_version", [1, 3, 4, 5, 6, storage_migration.BUSINESS_SCHEMA_VERSION + 1])
async def test_main_rejects_unsupported_business_schema_before_ddl(monkeypatch, unsupported_version: int):
    """不被支持的 business schema 版本必须在任何 DDL 前显式拒绝，并释放锁与关闭连接。"""
    calls: list[str] = []

    @asynccontextmanager
    async def session_context():
        """返回单次迁移会话桩。"""
        yield _Session()

    manager = SimpleNamespace(
        initialize=lambda: calls.append("initialize"),
        schema_migration_lock=lambda: _async_context(calls, "schema_lock"),
        create_schema_version_table=lambda: _record(calls, "create_schema_version_table"),
        get_schema_versions=lambda: _async_value(
            {"business": unsupported_version, "knowledge": storage_migration.KNOWLEDGE_SCHEMA_VERSION}
        ),
        get_async_session_context=session_context,
        close=lambda: _record(calls, "close"),
    )
    monkeypatch.setattr(storage_migration, "pg_manager", manager)
    monkeypatch.setattr(
        storage_migration,
        "read_v071_workdir_plan",
        lambda _db: _async_value(V071WorkdirMigrationPlan(False, (), ())),
    )
    monkeypatch.setattr(storage_migration, "_legacy_skill_roots_exist", lambda: False)
    monkeypatch.setattr(storage_migration, "_legacy_system_config_exists", lambda: False)
    monkeypatch.setattr(storage_migration, "runtime_storage_requires_quiescence", lambda: False)

    with pytest.raises(RuntimeError, match=f"Unsupported business schema version: {unsupported_version}"):
        await storage_migration.main()

    assert calls == ["initialize", "schema_lock", "create_schema_version_table", "close"]


@pytest.mark.asyncio
async def test_main_v2_business_schema_is_converged_and_versioned_as_current(monkeypatch):
    """已落地但未版本化的 v2 business schema 必须收敛并记录为当前版本，同时跳过无关 DDL。"""
    calls: list[str] = []
    sessions = [_Session(), _Session(), _Session()]

    @asynccontextmanager
    async def session_context():
        """按顺序弹出预置的 _Session 供迁移阶段使用。"""
        yield sessions.pop(0)

    manager = SimpleNamespace(
        initialize=lambda: calls.append("initialize"),
        schema_migration_lock=lambda: _async_context(calls, "schema_lock"),
        create_schema_version_table=lambda: _record(calls, "create_schema_version_table"),
        get_schema_versions=lambda: _async_value(
            {"business": 2, "knowledge": storage_migration.KNOWLEDGE_SCHEMA_VERSION}
        ),
        record_schema_version=lambda domain, version: _record(calls, f"version:{domain}:{version}"),
        create_business_tables=lambda: _record(calls, "create_business"),
        create_knowledge_tables=lambda: _record(calls, "create_knowledge"),
        ensure_business_schema=lambda: _record(calls, "business_schema"),
        ensure_knowledge_schema=lambda: _record(calls, "knowledge_schema"),
        setup_langgraph_checkpointer=lambda: _record(calls, "checkpoint"),
        get_async_session_context=session_context,
        close=lambda: _record(calls, "close"),
    )
    monkeypatch.setattr(storage_migration, "pg_manager", manager)
    monkeypatch.setattr(
        storage_migration,
        "read_v071_workdir_plan",
        lambda _db: _async_value(V071WorkdirMigrationPlan(False, (), ())),
    )
    monkeypatch.setattr(storage_migration, "_legacy_skill_roots_exist", lambda: False)
    monkeypatch.setattr(storage_migration, "_legacy_system_config_exists", lambda: False)
    monkeypatch.setattr(storage_migration, "runtime_storage_requires_quiescence", lambda: False)
    monkeypatch.setattr(
        storage_migration,
        "_converge_database_state",
        lambda *, fail_nonterminal_runs: _record(calls, f"converge:{fail_nonterminal_runs}"),
    )
    monkeypatch.setattr(storage_migration, "migrate_shared_skills", lambda _db: _record(calls, "skills"))
    monkeypatch.setattr(storage_migration, "mark_v071_skills_migrated", lambda: calls.append("mark_skills"))
    monkeypatch.setattr(storage_migration, "migrate_runtime_storage_identity", lambda: calls.append("runtime_identity"))

    await storage_migration.main()

    assert "business_schema" in calls
    assert f"version:business:{storage_migration.BUSINESS_SCHEMA_VERSION}" in calls
    assert {"create_business", "checkpoint", "knowledge_schema"}.isdisjoint(calls)


@pytest.mark.asyncio
async def test_failed_business_migration_does_not_record_version(monkeypatch):
    """business 迁移中途失败时不得记录目标版本，也不得继续后续知识库 DDL，并需关闭连接。"""
    calls: list[str] = []

    @asynccontextmanager
    async def session_context():
        """返回单次迁移会话桩。"""
        yield _Session()

    async def fail_checkpoint_setup():
        """模拟 checkpointer 初始化失败并记录该阶段。"""
        calls.append("checkpoint")
        raise RuntimeError("broken checkpoint migration")

    manager = SimpleNamespace(
        initialize=lambda: calls.append("initialize"),
        schema_migration_lock=lambda: _async_context(calls, "schema_lock"),
        create_schema_version_table=lambda: _record(calls, "create_schema_version_table"),
        get_schema_versions=lambda: _async_value({}),
        record_schema_version=lambda domain, version: _record(calls, f"version:{domain}:{version}"),
        create_business_tables=lambda: _record(calls, "create_business"),
        create_knowledge_tables=lambda: _record(calls, "create_knowledge"),
        ensure_business_schema=lambda: _record(calls, "business_schema"),
        ensure_knowledge_schema=lambda: _record(calls, "knowledge_schema"),
        setup_langgraph_checkpointer=fail_checkpoint_setup,
        get_async_session_context=session_context,
        close=lambda: _record(calls, "close"),
    )
    monkeypatch.setattr(storage_migration, "pg_manager", manager)
    monkeypatch.setattr(
        storage_migration,
        "read_v071_workdir_plan",
        lambda _db: _async_value(V071WorkdirMigrationPlan(False, (), ())),
    )
    monkeypatch.setattr(storage_migration, "_legacy_skill_roots_exist", lambda: False)
    monkeypatch.setattr(storage_migration, "_legacy_system_config_exists", lambda: False)
    monkeypatch.setattr(storage_migration, "runtime_storage_requires_quiescence", lambda: False)

    with pytest.raises(RuntimeError, match="broken checkpoint migration"):
        await storage_migration.main()

    assert "business_schema" in calls
    assert f"version:business:{storage_migration.BUSINESS_SCHEMA_VERSION}" not in calls
    assert "create_knowledge" not in calls
    assert calls[-1] == "close"


@pytest.mark.asyncio
async def test_current_schema_does_not_rewrite_workdir_data(monkeypatch):
    """已有当前 schema 的启动只执行收敛与 Skill/运行标识迁移，不导入或改写 workdir 数据。"""
    calls: list[str] = []
    sessions = [_Session(), _Session(), _Session()]

    @asynccontextmanager
    async def session_context():
        """按顺序弹出预置的 _Session 供迁移阶段使用。"""
        yield sessions.pop(0)

    manager = SimpleNamespace(
        initialize=lambda: calls.append("initialize"),
        schema_migration_lock=lambda: _async_context(calls, "schema_lock"),
        create_schema_version_table=lambda: _record(calls, "create_schema_version_table"),
        get_schema_versions=lambda: _async_value({}),
        record_schema_version=lambda domain, version: _record(calls, f"version:{domain}:{version}"),
        create_business_tables=lambda: _record(calls, "create"),
        create_knowledge_tables=lambda: _record(calls, "create_knowledge"),
        ensure_business_schema=lambda: _record(calls, "schema"),
        ensure_knowledge_schema=lambda: _record(calls, "knowledge_schema"),
        setup_langgraph_checkpointer=lambda: _record(calls, "checkpoint"),
        get_async_session_context=session_context,
        close=lambda: _record(calls, "close"),
    )
    monkeypatch.setattr(storage_migration, "pg_manager", manager)
    monkeypatch.setattr(
        storage_migration,
        "read_v071_workdir_plan",
        lambda _db: _async_value(V071WorkdirMigrationPlan(False, (), ())),
    )
    monkeypatch.setattr(storage_migration, "_legacy_skill_roots_exist", lambda: False)
    monkeypatch.setattr(storage_migration, "_legacy_system_config_exists", lambda: False)
    monkeypatch.setattr(storage_migration, "runtime_storage_requires_quiescence", lambda: False)
    monkeypatch.setattr(
        storage_migration,
        "_converge_database_state",
        lambda *, fail_nonterminal_runs: _record(calls, f"converge:{fail_nonterminal_runs}"),
    )
    monkeypatch.setattr(storage_migration, "import_v071_workdirs", lambda *_args: calls.append("import"))
    monkeypatch.setattr(storage_migration, "rewrite_v071_workdir_paths", lambda _db: _record(calls, "rewrite"))
    monkeypatch.setattr(storage_migration, "verify_workdir_bindings", lambda _db: _record(calls, "verify"))
    monkeypatch.setattr(storage_migration, "cleanup_v071_thread_sources", lambda *_args: calls.append("cleanup"))
    monkeypatch.setattr(storage_migration, "migrate_shared_skills", lambda _db: _record(calls, "skills"))
    monkeypatch.setattr(storage_migration, "mark_v071_skills_migrated", lambda: calls.append("mark_skills"))
    monkeypatch.setattr(
        storage_migration,
        "migrate_runtime_storage_identity",
        lambda: calls.append("runtime_identity"),
    )

    await storage_migration.main()

    assert "converge:False" in calls
    assert "schema" in calls
    assert "skills" in calls
    assert "runtime_identity" in calls
    assert {"import", "rewrite", "verify", "cleanup"}.isdisjoint(calls)


def test_personal_workspace_skills_never_trigger_shared_skill_migration(monkeypatch, tmp_path):
    """用户 Workspace 下的个人 Skill 目录不得被识别为需要停机迁移的历史共享 Skill 根。"""
    personal_skill = tmp_path / "user-data/shared/user-1/workspace/agents/skills/notes"
    personal_skill.mkdir(parents=True)
    monkeypatch.setattr(storage_migration, "get_legacy_storage_dir", lambda: tmp_path / "legacy")
    monkeypatch.setattr(storage_migration, "v071_skill_migration_completed", lambda: False)

    assert storage_migration._legacy_skill_roots_exist() is False


@asynccontextmanager
async def _async_context(calls: list[object], value: str):
    """记录一个阶段名并作为异步上下文管理器让出。"""
    calls.append(value)
    yield


async def _record(calls: list[object], value: str) -> None:
    """异步记录阶段名并返回 None。"""
    calls.append(value)


async def _async_value(value):
    """返回预置值的异步函数包装。"""
    return value
