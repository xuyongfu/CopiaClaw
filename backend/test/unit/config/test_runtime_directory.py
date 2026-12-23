"""覆盖运行目录、Skill 存储域与用户数据目录的环境变量覆盖及默认隔离契约。"""
from pathlib import Path

from copiaclaw.config import (
    get_runtime_dir,
    get_skill_data_dir,
    get_skill_projection_dir,
    get_user_data_dir,
)


def test_runtime_directory_uses_explicit_environment(monkeypatch, tmp_path: Path):
    """显式运行目录应由当前进程环境拥有。"""
    runtime_dir = tmp_path / "runtime" / "api"
    monkeypatch.setenv("COPIACLAW_RUNTIME_DIR", str(runtime_dir))

    assert get_runtime_dir() == runtime_dir


def test_runtime_directory_default_uses_process_specific_temp_dir(monkeypatch):
    """缺少配置时使用带进程号的可丢弃临时运行目录。"""
    monkeypatch.delenv("COPIACLAW_RUNTIME_DIR", raising=False)

    runtime_dir = get_runtime_dir()

    assert runtime_dir.name.startswith("copiaclaw-runtime-")


def test_skill_storage_directories_support_explicit_domain_mounts(monkeypatch, tmp_path: Path):
    """Skill 持久源与授权投影必须能作为独立存储域挂载。"""
    data_dir = tmp_path / "skill-data"
    projection_dir = tmp_path / "skill-projections"
    monkeypatch.setenv("COPIACLAW_SKILL_DATA_DIR", str(data_dir))
    monkeypatch.setenv("COPIACLAW_SKILL_PROJECTION_DIR", str(projection_dir))

    assert get_skill_data_dir() == data_dir
    assert get_skill_projection_dir() == projection_dir


def test_storage_defaults_use_relative_runtime_domains(monkeypatch):
    """用户数据、Skill 源与投影目录默认使用各自独立的相对存储域。"""
    monkeypatch.delenv("COPIACLAW_USER_DATA_DIR", raising=False)
    monkeypatch.delenv("COPIACLAW_SKILL_DATA_DIR", raising=False)
    monkeypatch.delenv("COPIACLAW_SKILL_PROJECTION_DIR", raising=False)

    assert get_user_data_dir() == Path("user-data")
    assert get_skill_data_dir() == Path("skill-sources")
    assert get_skill_projection_dir() == Path("skill-projections")
