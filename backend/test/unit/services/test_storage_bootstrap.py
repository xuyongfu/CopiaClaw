"""存储初始化编排单元测试：覆盖当前 Schema 建库、幂等通过、旧版本拒绝与运行根目录安全初始化。"""
from __future__ import annotations

import os
import stat
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from copiaclaw import storage_bootstrap


class _Session:
    """供系统配置初始化使用的空会话桩。"""


def _manager(
    calls: list[object],
    versions: dict[str, int] | None,
    *,
    fail_checkpoint: bool = False,
    version_table_exists: bool | None = None,
    has_application_tables: bool = False,
):
    """构造记录调用顺序的 pg_manager 替身。"""
    version_map = {} if versions is None else versions
    table_exists = bool(version_map) if version_table_exists is None else version_table_exists

    async def record(name: str) -> None:
        """记录异步阶段名。"""
        calls.append(name)

    async def record_version(domain: str, version: int) -> None:
        """记录域版本写入。"""
        calls.append(f"version:{domain}:{version}")

    async def checkpoint() -> None:
        """记录或注入 checkpointer 初始化失败。"""
        calls.append("setup_langgraph_checkpointer")
        if fail_checkpoint:
            raise RuntimeError("broken checkpoint setup")

    async def get_versions():
        """返回预置 Schema 版本。"""
        return dict(version_map)

    async def returns(value: bool) -> bool:
        """把预置布尔值包装为异步返回值。"""
        return value

    @asynccontextmanager
    async def lock():
        """记录 advisory lock 并让出临界区。"""
        calls.append("schema_lock")
        yield

    @asynccontextmanager
    async def session_context():
        """提供系统配置初始化会话。"""
        calls.append("options_session")
        yield _Session()

    return SimpleNamespace(
        initialize=lambda: calls.append("initialize"),
        schema_migration_lock=lock,
        schema_version_table_exists=lambda: returns(table_exists),
        has_application_tables=lambda: returns(has_application_tables),
        create_schema_version_table=lambda: record("create_schema_version_table"),
        get_schema_versions=get_versions,
        record_schema_version=record_version,
        create_business_tables=lambda: record("create_business_tables"),
        create_knowledge_tables=lambda: record("create_knowledge_tables"),
        ensure_business_schema=lambda: record("ensure_business_schema"),
        ensure_knowledge_schema=lambda: record("ensure_knowledge_schema"),
        setup_langgraph_checkpointer=checkpoint,
        get_async_session_context=session_context,
        close=lambda: record("close"),
    )


@pytest.mark.asyncio
async def test_fresh_database_initializes_current_schema_and_options(monkeypatch):
    """空库依次创建 business/knowledge 当前 Schema、记录版本并同步系统配置。"""
    calls: list[object] = []
    manager = _manager(calls, {})
    monkeypatch.setattr(storage_bootstrap, "pg_manager", manager)
    monkeypatch.setattr(storage_bootstrap, "ensure_runtime_storage_roots", lambda: calls.append("roots"))

    async def ensure_options(_session) -> None:
        """记录系统配置同步。"""
        calls.append("ensure_options")

    monkeypatch.setattr(storage_bootstrap, "ensure_options_in_db", ensure_options)

    await storage_bootstrap.main()

    assert calls == [
        "initialize",
        "schema_lock",
        "create_schema_version_table",
        "create_business_tables",
        "ensure_business_schema",
        "setup_langgraph_checkpointer",
        f"version:business:{storage_bootstrap.BUSINESS_SCHEMA_VERSION}",
        "create_knowledge_tables",
        "ensure_knowledge_schema",
        f"version:knowledge:{storage_bootstrap.KNOWLEDGE_SCHEMA_VERSION}",
        "roots",
        "options_session",
        "ensure_options",
        "close",
    ]


@pytest.mark.asyncio
async def test_current_schema_skips_all_ddl_but_syncs_options(monkeypatch):
    """已是最新版本时只做运行根目录与系统配置收敛，不执行 Schema DDL。"""
    calls: list[object] = []
    manager = _manager(
        calls,
        {
            "business": storage_bootstrap.BUSINESS_SCHEMA_VERSION,
            "knowledge": storage_bootstrap.KNOWLEDGE_SCHEMA_VERSION,
        },
    )
    monkeypatch.setattr(storage_bootstrap, "pg_manager", manager)
    monkeypatch.setattr(storage_bootstrap, "ensure_runtime_storage_roots", lambda: calls.append("roots"))

    async def ensure_options(_session) -> None:
        """记录系统配置同步。"""
        calls.append("ensure_options")

    monkeypatch.setattr(storage_bootstrap, "ensure_options_in_db", ensure_options)

    await storage_bootstrap.main()

    assert {
        "create_business_tables",
        "create_knowledge_tables",
        "ensure_business_schema",
        "ensure_knowledge_schema",
        "setup_langgraph_checkpointer",
        f"version:business:{storage_bootstrap.BUSINESS_SCHEMA_VERSION}",
        f"version:knowledge:{storage_bootstrap.KNOWLEDGE_SCHEMA_VERSION}",
    }.isdisjoint(calls)
    assert "ensure_options" in calls
    assert calls[-1] == "close"


@pytest.mark.asyncio
async def test_partial_schema_initializes_only_missing_domain(monkeypatch):
    """只缺失 knowledge 域时不得重建或重写 business Schema。"""
    calls: list[object] = []
    manager = _manager(calls, {"business": storage_bootstrap.BUSINESS_SCHEMA_VERSION})
    monkeypatch.setattr(storage_bootstrap, "pg_manager", manager)
    monkeypatch.setattr(storage_bootstrap, "ensure_runtime_storage_roots", lambda: calls.append("roots"))

    async def ensure_options(_session) -> None:
        """记录系统配置同步。"""
        calls.append("ensure_options")

    monkeypatch.setattr(storage_bootstrap, "ensure_options_in_db", ensure_options)

    await storage_bootstrap.main()

    assert "create_knowledge_tables" in calls
    assert "ensure_knowledge_schema" in calls
    assert f"version:knowledge:{storage_bootstrap.KNOWLEDGE_SCHEMA_VERSION}" in calls
    assert {
        "create_business_tables",
        "ensure_business_schema",
        "setup_langgraph_checkpointer",
    }.isdisjoint(calls)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("domain", "version"),
    [
        ("business", 1),
        ("business", 2),
        ("business", 6),
        ("business", 8),
        ("knowledge", 1),
        ("knowledge", 3),
    ],
)
async def test_old_or_unknown_schema_version_fails_closed_before_ddl(
    monkeypatch,
    domain: str,
    version: int,
):
    """旧版本或未知版本必须在任何当前 DDL 之前显式拒绝。"""
    calls: list[object] = []
    versions = {
        "business": storage_bootstrap.BUSINESS_SCHEMA_VERSION,
        "knowledge": storage_bootstrap.KNOWLEDGE_SCHEMA_VERSION,
    }
    versions[domain] = version
    manager = _manager(calls, versions)
    monkeypatch.setattr(storage_bootstrap, "pg_manager", manager)
    monkeypatch.setattr(storage_bootstrap, "ensure_runtime_storage_roots", lambda: calls.append("roots"))

    async def ensure_options(_session) -> None:
        """若被调用则记录，预期不会发生。"""
        calls.append("ensure_options")

    monkeypatch.setattr(storage_bootstrap, "ensure_options_in_db", ensure_options)

    with pytest.raises(RuntimeError, match=f"Unsupported {domain} schema version: {version}"):
        await storage_bootstrap.main()

    assert "create_business_tables" not in calls
    assert "create_knowledge_tables" not in calls
    assert "roots" not in calls
    assert "ensure_options" not in calls
    assert calls[-1] == "close"


@pytest.mark.asyncio
async def test_unversioned_existing_schema_fails_closed_before_creating_version_table(monkeypatch):
    """缺少版本表但已存在应用表时必须拒绝，不能当作 fresh install 覆盖旧库。"""
    calls: list[object] = []
    manager = _manager(calls, {}, version_table_exists=False, has_application_tables=True)
    monkeypatch.setattr(storage_bootstrap, "pg_manager", manager)
    monkeypatch.setattr(storage_bootstrap, "ensure_runtime_storage_roots", lambda: calls.append("roots"))

    async def ensure_options(_session) -> None:
        """若被调用则记录，预期不会发生。"""
        calls.append("ensure_options")

    monkeypatch.setattr(storage_bootstrap, "ensure_options_in_db", ensure_options)

    with pytest.raises(RuntimeError, match="未版本化的已有 CopiaClaw Schema"):
        await storage_bootstrap.main()

    assert calls == ["initialize", "schema_lock", "close"]


@pytest.mark.asyncio
async def test_failed_business_initialization_does_not_record_version_or_create_knowledge(monkeypatch):
    """business 初始化失败不得记录目标版本，也不得继续知识库或选项初始化。"""
    calls: list[object] = []
    manager = _manager(calls, {}, fail_checkpoint=True)
    monkeypatch.setattr(storage_bootstrap, "pg_manager", manager)
    monkeypatch.setattr(storage_bootstrap, "ensure_runtime_storage_roots", lambda: calls.append("roots"))

    async def ensure_options(_session) -> None:
        """若被调用则记录，预期不会发生。"""
        calls.append("ensure_options")

    monkeypatch.setattr(storage_bootstrap, "ensure_options_in_db", ensure_options)

    with pytest.raises(RuntimeError, match="broken checkpoint setup"):
        await storage_bootstrap.main()

    assert f"version:business:{storage_bootstrap.BUSINESS_SCHEMA_VERSION}" not in calls
    assert "create_knowledge_tables" not in calls
    assert "roots" not in calls
    assert "ensure_options" not in calls
    assert calls[-1] == "close"


def test_ensure_runtime_storage_roots_creates_and_normalizes_root_directories(tmp_path, monkeypatch):
    """运行根目录缺失时创建、已有错误模式时收紧到 0700，且不递归改写子项或写入标记。"""
    roots = (tmp_path / "user-data", tmp_path / "skill-sources", tmp_path / "skill-projections")
    roots[1].mkdir()
    roots[1].chmod(0o755)
    child_file = roots[1] / "child.txt"
    child_file.write_text("keep", encoding="utf-8")
    child_file.chmod(0o666)
    nested = roots[1] / "nested"
    nested.mkdir()
    nested.chmod(0o755)
    outside = tmp_path / "outside"
    outside.mkdir()
    outside.chmod(0o755)
    (roots[1] / "linked").symlink_to(outside, target_is_directory=True)
    monkeypatch.setattr(storage_bootstrap, "_runtime_storage_roots", lambda: roots)
    monkeypatch.setattr(storage_bootstrap, "_RUNTIME_UID", os.getuid())
    monkeypatch.setattr(storage_bootstrap, "_RUNTIME_GID", os.getgid())

    storage_bootstrap.ensure_runtime_storage_roots()

    for root in roots:
        assert root.is_dir()
        assert stat.S_IMODE(root.stat().st_mode) == 0o700
        assert root.stat().st_uid == os.getuid()
        assert not (root / ".runtime-storage-init").exists()
        assert not (root / ".v072-runtime-identity").exists()
    assert child_file.stat().st_mode & 0o777 == 0o666
    assert nested.stat().st_mode & 0o777 == 0o755
    assert (roots[1] / "linked").is_symlink()
    assert outside.stat().st_mode & 0o777 == 0o755


def test_ensure_runtime_storage_roots_chowns_each_root_when_running_as_root(tmp_path, monkeypatch):
    """root 进程遇到所有权不匹配时必须对三个根目录调用 fchown 到目标身份。"""
    roots = (tmp_path / "user-data", tmp_path / "skill-sources", tmp_path / "skill-projections")
    for root in roots:
        root.mkdir()
    chown_calls: list[tuple[int, int]] = []
    monkeypatch.setattr(storage_bootstrap, "_runtime_storage_roots", lambda: roots)
    monkeypatch.setattr(storage_bootstrap, "_RUNTIME_UID", 4242)
    monkeypatch.setattr(storage_bootstrap, "_RUNTIME_GID", 4243)
    monkeypatch.setattr(storage_bootstrap.os, "geteuid", lambda: 0)
    monkeypatch.setattr(
        storage_bootstrap.os,
        "fchown",
        lambda _fd, uid, gid: chown_calls.append((uid, gid)),
    )

    storage_bootstrap.ensure_runtime_storage_roots()

    assert chown_calls == [(4242, 4243), (4242, 4243), (4242, 4243)]


def test_ensure_runtime_storage_roots_rejects_symlink_root(tmp_path, monkeypatch):
    """根目录是符号链接时必须拒绝，不得跟随修改外部目录。"""
    outside = tmp_path / "outside"
    outside.mkdir()
    outside.chmod(0o755)
    link = tmp_path / "user-data"
    link.symlink_to(outside, target_is_directory=True)
    monkeypatch.setattr(storage_bootstrap, "_runtime_storage_roots", lambda: (link,))
    monkeypatch.setattr(storage_bootstrap, "_RUNTIME_UID", os.getuid())
    monkeypatch.setattr(storage_bootstrap, "_RUNTIME_GID", os.getgid())

    with pytest.raises(RuntimeError, match="运行存储根目录非法"):
        storage_bootstrap.ensure_runtime_storage_roots()

    assert stat.S_IMODE(outside.stat().st_mode) == 0o755


def test_ensure_runtime_storage_roots_requires_root_for_wrong_owner(tmp_path, monkeypatch):
    """非 root 进程遇到所有权不匹配的根目录时必须显式失败。"""
    root = tmp_path / "user-data"
    root.mkdir()
    monkeypatch.setattr(storage_bootstrap, "_runtime_storage_roots", lambda: (root,))
    monkeypatch.setattr(storage_bootstrap, "_RUNTIME_UID", os.getuid() + 1)
    monkeypatch.setattr(storage_bootstrap, "_RUNTIME_GID", os.getgid())
    monkeypatch.setattr(storage_bootstrap.os, "geteuid", lambda: 1000)

    with pytest.raises(PermissionError, match="需要 root"):
        storage_bootstrap.ensure_runtime_storage_roots()
