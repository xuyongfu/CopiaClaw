"""覆盖 v1.0.0 共享 Skill 迁移：历史根目录边界校验、未登记 Skill 保留为孤儿、不触碰个人 Skill，以及完成标记的持久原子性。"""
from types import SimpleNamespace

import pytest

from copiaclaw.storage_migrations import v071_skills as migration


class _Db:
    """最小异步数据库会话桩，暴露 sqlite dialect 与空 commit。"""
    @staticmethod
    def get_bind():
        """返回 sqlite dialect 的假 bind。"""
        return SimpleNamespace(dialect=SimpleNamespace(name="sqlite"))

    async def commit(self):
        """空提交。"""
        return None


class _EmptyRepo:
    """空 SkillRepository 桩，返回空列表。"""
    def __init__(self, _db):
        """忽略数据库会话参数。"""
        pass

    async def list_all(self):
        """返回空 Skill 列表。"""
        return []


@pytest.mark.asyncio
async def test_v071_skill_migration_rejects_symlinked_shared_root_before_copy(tmp_path, monkeypatch):
    """验证共享 Skill 历史根为符号链接时在复制前拒绝且不触碰目标。"""
    outside = tmp_path / "outside"
    outside.mkdir()
    legacy_root = tmp_path / "legacy"
    legacy_root.mkdir()
    (legacy_root / "skills").symlink_to(outside, target_is_directory=True)
    monkeypatch.setattr(migration, "get_legacy_storage_dir", lambda: legacy_root)

    with pytest.raises(ValueError, match="共享 Skill 历史根目录非法"):
        await migration.migrate_shared_skills(_Db())

    assert outside.is_dir()


@pytest.mark.asyncio
async def test_unregistered_v071_skill_is_preserved_as_non_executable_orphan(tmp_path, monkeypatch):
    """验证未登记 Skill 目录被移入 legacy-orphans 保留字节但不注册为可执行 Skill。"""
    legacy_root = tmp_path / "legacy"
    orphan = legacy_root / "skills" / "forgotten"
    orphan.mkdir(parents=True)
    (orphan / "notes.txt").write_text("preserved", encoding="utf-8")
    skill_data = tmp_path / "skill-data"
    monkeypatch.setattr(migration, "get_legacy_storage_dir", lambda: legacy_root)
    monkeypatch.setattr(migration, "get_skill_data_dir", lambda: skill_data)
    monkeypatch.setattr(migration, "SkillRepository", _EmptyRepo)

    await migration.migrate_shared_skills(_Db())

    assert not orphan.exists()
    assert (skill_data / "legacy-orphans/shared/forgotten/notes.txt").read_text(encoding="utf-8") == "preserved"


@pytest.mark.asyncio
async def test_v071_skill_migration_leaves_personal_workspace_skills_untouched(tmp_path, monkeypatch):
    """验证迁移不处理个人工作区内的 Skill 目录。"""
    legacy_root = tmp_path / "user-data/shared/removed-user/workspace/agents/skills"
    personal_skill = legacy_root / "private-notes"
    personal_skill.mkdir(parents=True)
    (personal_skill / "notes.txt").write_text("preserved", encoding="utf-8")
    monkeypatch.setattr(migration, "get_legacy_storage_dir", lambda: tmp_path / "legacy")
    monkeypatch.setattr(migration, "SkillRepository", _EmptyRepo)

    await migration.migrate_shared_skills(_Db())

    assert (personal_skill / "notes.txt").read_text(encoding="utf-8") == "preserved"


def test_v071_skill_migration_marker_is_persistent_and_atomic(tmp_path, monkeypatch):
    """验证迁移完成标记初始为假，写入后为真且不残留临时文件。"""
    monkeypatch.setattr(migration, "get_skill_data_dir", lambda: tmp_path)

    assert migration.migration_completed() is False
    migration.mark_migrated()
    assert migration.migration_completed() is True
    assert not list(tmp_path.glob(".*.tmp"))
