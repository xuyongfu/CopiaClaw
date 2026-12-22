"""测试从 Sandbox 下载目录到宿主的边界校验、资源限制与失败回滚契约。"""
from pathlib import Path
from types import SimpleNamespace

import pytest
from copiaclaw.agents.backends.sandbox.download import (
    MAX_SANDBOX_TREE_BYTES,
    MAX_SANDBOX_TREE_DEPTH,
    MAX_SANDBOX_TREE_ENTRIES,
    download_sandbox_directory,
)

REMOTE_DIR = "/home/gem/user-data/outputs/remote/demo"


def test_download_sandbox_directory_rejects_outside_path_before_download(tmp_path: Path):
    """验证 Sandbox 返回根目录外路径时在下载前拒绝并抛出越界错误，不触发文件下载。"""
    class FakeBackend:
        """模拟返回远端根目录外条目的后端。"""
        downloaded = False

        def ls(self, _remote_dir):
            """返回一个指向远端根目录之外的普通文件条目。"""
            return SimpleNamespace(
                error=None,
                entries=[{"path": "/home/gem/user-data/outputs/outside.txt", "is_dir": False}],
            )

        def download_files(self, _paths):
            """记录下载是否被调用，并返回空内容占位。"""
            self.downloaded = True
            return [SimpleNamespace(error=None, content=b"")]

    backend = FakeBackend()

    with pytest.raises(ValueError, match="越界"):
        download_sandbox_directory(backend, REMOTE_DIR, tmp_path / "skill", empty_message="empty")

    assert backend.downloaded is False


def test_download_sandbox_directory_rejects_parent_path_escape(tmp_path: Path):
    """验证通过 `..` 逃逸远端根目录的条目被拒绝且不会写出文件。"""
    class FakeBackend:
        """模拟返回父目录逃逸条目的后端。"""
        def ls(self, _remote_dir):
            """返回包含 `..` 的逃逸文件条目。"""
            return SimpleNamespace(
                error=None,
                entries=[{"path": f"{REMOTE_DIR}/../escape.txt", "is_dir": False, "size": 1}],
            )

    with pytest.raises(ValueError, match="越界"):
        download_sandbox_directory(FakeBackend(), REMOTE_DIR, tmp_path / "skill", empty_message="empty")

    assert not (tmp_path / "escape.txt").exists()


def test_download_sandbox_directory_rejects_more_than_1000_files(tmp_path: Path):
    """验证远端文件数超过上限时拒绝下载。"""
    class FakeBackend:
        """模拟返回 1001 个普通文件的后端。"""
        def ls(self, _remote_dir):
            """返回超出文件数上限的条目列表。"""
            return SimpleNamespace(
                error=None,
                entries=[{"path": f"{REMOTE_DIR}/file-{idx}.txt", "is_dir": False, "size": 1} for idx in range(1001)],
            )

    with pytest.raises(ValueError, match="最多 1000 个文件"):
        download_sandbox_directory(FakeBackend(), REMOTE_DIR, tmp_path / "skill", empty_message="empty")


def test_download_sandbox_directory_limits_empty_directory_entries(tmp_path: Path):
    """验证空目录遍历同样受总条目数上限约束，避免条目洪泛。"""
    class FakeBackend:
        """模拟根目录下存在大量空子目录的后端。"""
        def ls(self, remote_dir):
            """根目录返回超过条目上限的子目录，其余目录返回空列表。"""
            if remote_dir == REMOTE_DIR:
                return SimpleNamespace(
                    error=None,
                    entries=[
                        {"path": f"{REMOTE_DIR}/dir-{idx}", "is_dir": True}
                        for idx in range(MAX_SANDBOX_TREE_ENTRIES + 1)
                    ],
                )
            return SimpleNamespace(error=None, entries=[])

    with pytest.raises(ValueError, match="条目数超过限制"):
        download_sandbox_directory(FakeBackend(), REMOTE_DIR, tmp_path / "skill", empty_message="empty")


def test_download_sandbox_directory_limits_directory_depth(tmp_path: Path):
    """验证目录嵌套深度超过上限时拒绝下载。"""
    class FakeBackend:
        """模拟持续向下嵌套目录的后端。"""
        def ls(self, remote_dir):
            """每层返回下一层子目录以触发深度限制。"""
            depth = remote_dir.count("/dir-")
            return SimpleNamespace(
                error=None,
                entries=[{"path": f"{remote_dir}/dir-{depth}", "is_dir": True}],
            )

    with pytest.raises(ValueError, match=f"最多 {MAX_SANDBOX_TREE_DEPTH} 层"):
        download_sandbox_directory(FakeBackend(), REMOTE_DIR, tmp_path / "skill", empty_message="empty")


def test_download_sandbox_directory_rejects_repeated_directory_path(tmp_path: Path):
    """验证重复出现的目录路径被检测并拒绝，避免无限递归。"""
    class FakeBackend:
        """模拟返回指向自身目录条目的后端。"""
        def ls(self, _remote_dir):
            """恒返回同一目录条目以触发重复目录校验。"""
            return SimpleNamespace(
                error=None,
                entries=[{"path": f"{REMOTE_DIR}/loop", "is_dir": True}],
            )

    with pytest.raises(ValueError, match="重复目录路径"):
        download_sandbox_directory(FakeBackend(), REMOTE_DIR, tmp_path / "skill", empty_message="empty")


def test_download_sandbox_directory_rejects_oversized_tree_before_download(tmp_path: Path):
    """验证依据元数据总大小超限时在下载前拒绝，不调用文件下载。"""
    class FakeBackend:
        """模拟声明超大文件的后端。"""
        downloaded = False

        def ls(self, _remote_dir):
            """返回大小超过总字节上限的文件条目。"""
            return SimpleNamespace(
                error=None,
                entries=[
                    {
                        "path": f"{REMOTE_DIR}/large.bin",
                        "is_dir": False,
                        "size": MAX_SANDBOX_TREE_BYTES + 1,
                    }
                ],
            )

        def download_files(self, _paths):
            """记录下载是否被调用，并返回空内容占位。"""
            self.downloaded = True
            return [SimpleNamespace(error=None, content=b"")]

    backend = FakeBackend()

    with pytest.raises(ValueError, match="总大小超过限制"):
        download_sandbox_directory(backend, REMOTE_DIR, tmp_path / "skill", empty_message="empty")

    assert backend.downloaded is False


def test_download_sandbox_directory_removes_partial_target_on_failure(tmp_path: Path):
    """验证任一下载失败时清理已创建的部分目标目录。"""
    class FakeBackend:
        """模拟首个文件成功、第二个文件读取失败的后端。"""
        def ls(self, _remote_dir):
            """返回两个普通文件条目。"""
            return SimpleNamespace(
                error=None,
                entries=[
                    {"path": f"{REMOTE_DIR}/SKILL.md", "is_dir": False, "size": 6},
                    {"path": f"{REMOTE_DIR}/broken.txt", "is_dir": False, "size": 1},
                ],
            )

        def download_files(self, paths):
            """按单个路径返回成功内容或读取失败结果。"""
            [path] = paths
            if path == f"{REMOTE_DIR}/SKILL.md":
                return [SimpleNamespace(error=None, content=b"# demo")]
            return [SimpleNamespace(error="read_failed", content=None)]

    target = tmp_path / "skill"

    with pytest.raises(ValueError, match="下载沙盒文件失败"):
        download_sandbox_directory(FakeBackend(), REMOTE_DIR, target, empty_message="empty")

    assert not target.exists()


def test_download_sandbox_directory_rejects_actual_size_over_limit(monkeypatch, tmp_path: Path):
    """验证元数据较小但实际下载内容超过总大小限制时拒绝并清理目标目录。"""
    class FakeBackend:
        """模拟元数据较小但内容超限的后端。"""
        def ls(self, _remote_dir):
            """返回小尺寸文件条目。"""
            return SimpleNamespace(
                error=None,
                entries=[{"path": f"{REMOTE_DIR}/SKILL.md", "is_dir": False, "size": 1}],
            )

        def download_files(self, _paths):
            """返回超过测试中调低的字节上限的内容。"""
            return [SimpleNamespace(error=None, content=b"oversized")]

    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.download.MAX_SANDBOX_TREE_BYTES", 5)
    target = tmp_path / "skill"

    with pytest.raises(ValueError, match="总大小超过限制"):
        download_sandbox_directory(FakeBackend(), REMOTE_DIR, target, empty_message="empty")

    assert not target.exists()


def test_download_sandbox_directory_preserves_preexisting_target(tmp_path: Path):
    """验证目标目录已存在时不覆盖或删除其中已有内容。"""
    class FakeBackend:
        """模拟返回单个普通文件的后端。"""
        def ls(self, _remote_dir):
            """返回一个普通文件条目。"""
            return SimpleNamespace(
                error=None,
                entries=[{"path": f"{REMOTE_DIR}/SKILL.md", "is_dir": False, "size": 6}],
            )

    target = tmp_path / "skill"
    target.mkdir()
    marker = target / "existing.txt"
    marker.write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError):
        download_sandbox_directory(FakeBackend(), REMOTE_DIR, target, empty_message="empty")

    assert marker.read_text(encoding="utf-8") == "keep"
