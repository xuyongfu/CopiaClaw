"""路径安全原语的单元测试：no-follow 目录打开、符号链接与非目录拒绝、fd 清理及根目录边界校验。"""
import errno
import os
from pathlib import Path
import pytest

from copiaclaw.utils import paths as paths_module
from copiaclaw.utils.paths import ensure_within_root, open_directory_fd


def test_open_directory_fd_creates_nested_directories_without_taking_root_fd(tmp_path: Path) -> None:
    """create=True 逐层创建 0700 嵌套目录并返回子目录 fd，同时保留调用方传入的根 fd 不被接管。"""
    root = tmp_path / "root"
    root.mkdir()
    root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)

    previous_umask = os.umask(0o077)
    try:
        directory_fd = open_directory_fd(root_fd, ("first", "second"), create=True)
    finally:
        os.umask(previous_umask)
    try:
        assert os.fstat(directory_fd).st_ino == (root / "first" / "second").stat().st_ino
        assert os.fstat(root_fd).st_ino == root.stat().st_ino
        assert (root / "first").stat().st_mode & 0o777 == 0o700
        assert (root / "first" / "second").stat().st_mode & 0o777 == 0o700
    finally:
        os.close(directory_fd)
        os.close(root_fd)


def test_open_directory_fd_distinguishes_symlink_and_non_directory_components(tmp_path: Path) -> None:
    """指向目录的符号链接以 ELOOP 拒绝，普通文件组件以 ENOTDIR 拒绝。"""
    root = tmp_path / "root"
    root.mkdir()
    (root / "target").mkdir()
    (root / "linked").symlink_to(root / "target", target_is_directory=True)
    (root / "file").write_text("not a directory", encoding="utf-8")

    with pytest.raises(OSError) as symlink_error:
        open_directory_fd(root, ("linked",))
    assert symlink_error.value.errno == errno.ELOOP

    with pytest.raises(NotADirectoryError) as non_directory_error:
        open_directory_fd(root, ("file",))
    assert non_directory_error.value.errno == errno.ENOTDIR


def test_open_directory_fd_closes_internal_fd_after_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """展开路径失败时关闭已复制或打开的内部控制 fd，避免描述符泄漏。"""
    closed: list[int] = []

    def fail_open(*_args, **_kwargs):
        """模拟逐层打开目录失败。"""
        raise OSError("boom")

    monkeypatch.setattr(paths_module.os, "dup", lambda _fd: 101)
    monkeypatch.setattr(paths_module.os, "open", fail_open)
    monkeypatch.setattr(paths_module.os, "close", closed.append)

    with pytest.raises(OSError, match="boom"):
        open_directory_fd(7, ("child",))

    assert closed == [101]


def test_ensure_within_root_returns_root_and_descendant(tmp_path: Path) -> None:
    """根路径与根内后代路径校验通过并原样返回。"""
    root = tmp_path / "root"
    child = root / "nested" / "file.txt"

    assert ensure_within_root(root, root, error_message="outside") == root
    assert ensure_within_root(child, root, error_message="outside") == child


def test_ensure_within_root_rejects_sibling_path(tmp_path: Path) -> None:
    """仅前缀相似的兄弟目录被判定越界并抛出指定错误消息。"""
    root = tmp_path / "root"
    sibling = tmp_path / "root-other" / "file.txt"

    with pytest.raises(ValueError, match="outside"):
        ensure_within_root(sibling, root, error_message="outside")
