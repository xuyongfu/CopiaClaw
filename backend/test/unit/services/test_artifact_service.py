"""artifact 服务单元测试：覆盖线程 artifact 视图的授权读取、预览与下载、跨项目/范围拒绝、Skill 权限复核及保存到工作区的路径校验与并发命名。"""
from __future__ import annotations

import asyncio
import threading
from pathlib import Path

import pytest
from fastapi import HTTPException

import copiaclaw.services.artifact_service as svc
from copiaclaw.agents.backends.paths import workspace_scope_from_runtime_path
from copiaclaw.workspace.errors import FileTransferLimitError
from copiaclaw.services.workdir_service import AuthorizedWorkdir
from copiaclaw.workspace.workdir import Workdir


class _Workspace:
    """内存假工作区：提供授权文件下载、上传、目录校验与 Skill 根目录，供 artifact 服务测试隔离真实存储。"""
    def __init__(self, skill_root: Path):
        """初始化假工作区的默认文件、目录与 Skill 内容。"""
        self._write_lock = threading.Lock()
        self.files = {
            "/projects/11111111-1111-4111-8111-111111111111/report.md": b"one\ntwo\n",
            "/notes.txt": b"private",
        }
        self.directories = {"/", "/exports", "/exports/reports"}
        self.skill_root = skill_root
        skill_root.mkdir()
        (skill_root / "SKILL.md").write_bytes(b"skill")

    def download_authorized_file_to_path(self, path, target, max_bytes):
        """按授权路径复制内存文件到目标路径；超限或缺失时抛出对应异常。"""
        content = self.files.get(path)
        if content is None:
            raise FileNotFoundError(path)
        assert len(content) <= max_bytes
        Path(target).write_bytes(content)
        return len(content)

    def stat_authorized_path(self, path, *, root):
        """按预置文件与目录判断路径类型；文件下的子路径视为非目录。"""
        assert root == "/"
        if path in self.directories:
            return {"is_dir": True}
        if path in self.files:
            return {"is_dir": False}
        if any(path.startswith(f"{file_path}/") for file_path in self.files):
            raise NotADirectoryError(path)
        raise FileNotFoundError(path)

    def upload_authorized_file_from_path(self, path, source, *, overwrite=True, create_parents=True):
        """将源文件写入内存工作区，按需创建父目录并支持禁止覆盖。"""
        parent = str(Path(path).parent)
        if parent not in self.directories:
            if not create_parents:
                raise FileNotFoundError(parent)
            self.directories.add(parent)
        content = Path(source).read_bytes()
        with self._write_lock:
            if not overwrite and path in self.files:
                raise FileExistsError(path)
            self.files[path] = content

    def expected_bytes(self, runtime_path: str) -> bytes:
        """根据运行时路径返回工作区或 Skill 根目录中应存的字节内容。"""
        if runtime_path.startswith("/home/gem/skills/reporter/"):
            return (self.skill_root / runtime_path.rsplit("/", 1)[-1]).read_bytes()
        return self.files[workspace_scope_from_runtime_path(runtime_path)]

    def add_runtime_file(self, runtime_path: str, content: bytes) -> None:
        """按运行时路径向工作区注入测试文件。"""
        self.files[workspace_scope_from_runtime_path(runtime_path)] = content


@pytest.fixture
def live_files(monkeypatch, tmp_path):
    """构造挂载到 artifact_service 的授权工作区、用户与 Skill 依赖替身，并返回假工作区。"""
    backend = _Workspace(tmp_path / "reporter")
    binding = AuthorizedWorkdir(
        conversation_id=1,
        thread_id="thread-1",
        uid="user-1",
        workdir=Workdir("projects/11111111-1111-4111-8111-111111111111", backend),
        project_id="11111111-1111-4111-8111-111111111111",
        directory_mode="managed",
    )

    async def resolve(**kwargs):
        """校验 uid 后返回测试用授权工作目录绑定。"""
        assert kwargs["uid"] == "user-1"
        return binding

    monkeypatch.setattr(svc, "resolve_authorized_workdir", resolve)
    monkeypatch.setattr(
        svc,
        "UserRepository",
        lambda _db: type(
            "Repo",
            (),
            {"get_by_uid": lambda self, uid: _async_value(type("User", (), {"uid": uid, "is_deleted": False})())},
        )(),
    )
    monkeypatch.setattr(
        svc,
        "list_accessible_skills",
        lambda _db, _user: _async_value([type("Skill", (), {"slug": "reporter", "source_dir": backend.skill_root})()]),
    )
    return backend


async def _async_value(value):
    """将普通值包装为可 await 的结果，供异步替身使用。"""
    return value


@pytest.mark.asyncio
async def test_artifact_allows_project_user_data_and_authorized_skills(live_files):
    """验证项目用户数据与当前已授权 Skill 文件均可通过线程 artifact 视图读取，且后台清理可执行。"""
    for path in (
        "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/report.md",
        "/home/gem/user-data/notes.txt",
        "/home/gem/skills/reporter/SKILL.md",
    ):
        response = await svc.resolve_thread_artifact_view(
            thread_id="thread-1", current_uid="user-1", db=object(), path=path
        )
        assert Path(response.path).read_bytes() == live_files.expected_bytes(path)
        await response.background()


@pytest.mark.asyncio
async def test_artifact_preview_uses_shared_file_renderer(live_files, monkeypatch):
    """验证预览模式从工作区读取原始字节并交给共享 render_file_preview，附带按用户与路径区分的缓存键。"""
    path = "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/report.docx"
    live_files.add_runtime_file(path, b"docx bytes")
    captured = {}
    sentinel = {"preview_type": "pdf", "supported": True}

    async def render_preview(file_path, raw_content, *, office_cache_key):
        """记录渲染入参并返回预设预览结果替身。"""
        captured.update(
            path=file_path,
            raw_content=raw_content,
            office_cache_key=office_cache_key,
        )
        return sentinel

    monkeypatch.setattr(svc, "render_file_preview", render_preview)

    response = await svc.resolve_thread_artifact_view(
        thread_id="thread-1",
        current_uid="user-1",
        db=object(),
        path=path,
        preview=True,
    )

    assert response is sentinel
    assert captured == {
        "path": path,
        "raw_content": b"docx bytes",
        "office_cache_key": f"artifact:user-1:{path}",
    }


@pytest.mark.asyncio
async def test_artifact_preview_reports_oversized_file_without_rendering(live_files, monkeypatch):
    """验证超过预览大小限制的文件不会进入渲染器，而是返回统一的过大提示载荷。"""
    path = "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/report.docx"

    def reject_large_file(_path, _target, max_bytes):
        """模拟下载时触发传输上限异常，并断言传入限制值。"""
        assert max_bytes == svc.MAX_BINARY_PREVIEW_SIZE_BYTES
        raise FileTransferLimitError("file exceeds transfer limit")

    async def reject_render(*_args, **_kwargs):
        """若渲染器被调用则测试失败，证明超限文件被提前拦截。"""
        raise AssertionError("oversized preview must not reach the renderer")

    monkeypatch.setattr(live_files, "download_authorized_file_to_path", reject_large_file)
    monkeypatch.setattr(svc, "render_file_preview", reject_render)

    response = await svc.resolve_thread_artifact_view(
        thread_id="thread-1",
        current_uid="user-1",
        db=object(),
        path=path,
        preview=True,
    )

    assert response == svc.preview_too_large().payload()


@pytest.mark.asyncio
@pytest.mark.parametrize("file_name", ["报告.txt", 'quoted"name.txt', "line\nbreak.txt"])
async def test_artifact_download_encodes_untrusted_posix_filename(live_files, file_name):
    """验证下载响应头使用安全编码的 POSIX 文件名，不包含换行或原始不可信名称。"""
    path = f"/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/{file_name}"
    live_files.add_runtime_file(path, b"safe")

    response = await svc.resolve_thread_artifact_view(
        thread_id="thread-1",
        current_uid="user-1",
        db=object(),
        path=path,
        download=True,
    )

    disposition = response.headers["content-disposition"]
    assert disposition.startswith("attachment;")
    assert "\r" not in disposition and "\n" not in disposition
    assert file_name not in disposition
    await response.background()


@pytest.mark.asyncio
async def test_artifact_rejects_other_project(live_files):
    """验证跨项目路径的 artifact 访问被拒绝并返回 404。"""
    with pytest.raises(HTTPException) as exc:
        await svc.resolve_thread_artifact_view(
            thread_id="thread-1",
            current_uid="user-1",
            db=object(),
            path="/home/gem/user-data/projects/other/secret.txt",
        )
    assert exc.value.status_code == 404


@pytest.mark.asyncio
async def test_artifact_rejects_workdir_viewer_scope(live_files):
    """验证 workdir 输出路径不属于线程 artifact 视图允许范围并返回 403。"""
    with pytest.raises(HTTPException) as exc:
        await svc.resolve_thread_artifact_view(
            thread_id="thread-1",
            current_uid="user-1",
            db=object(),
            path="/outputs/report.md",
        )

    assert exc.value.status_code == 403


@pytest.mark.asyncio
async def test_artifact_rechecks_current_skill_authorization(live_files, monkeypatch):
    """验证解析 Skill 文件时重新检查当前用户可访问 Skill，授权撤销后返回 403。"""
    monkeypatch.setattr(svc, "list_accessible_skills", lambda _db, _user: _async_value([]))

    with pytest.raises(HTTPException) as exc:
        await svc.resolve_thread_artifact_view(
            thread_id="thread-1",
            current_uid="user-1",
            db=object(),
            path="/home/gem/skills/reporter/SKILL.md",
        )

    assert exc.value.status_code == 403


@pytest.mark.asyncio
async def test_artifact_transfer_limit_is_not_reported_as_missing(live_files, monkeypatch):
    """验证文件传输超限映射为 413，而不是被误报为文件不存在。"""
    def reject_large_file(*_args, **_kwargs):
        """模拟文件传输超过上限并抛出 FileTransferLimitError。"""
        raise FileTransferLimitError("file exceeds transfer limit")

    monkeypatch.setattr(live_files, "download_authorized_file_to_path", reject_large_file)
    with pytest.raises(HTTPException) as exc:
        await svc.resolve_thread_artifact_view(
            thread_id="thread-1",
            current_uid="user-1",
            db=object(),
            path="/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/report.md",
        )
    assert exc.value.status_code == 413


@pytest.mark.asyncio
async def test_save_artifact_copies_live_bytes_to_user_data(live_files):
    """验证保存 artifact 将存活文件字节复制到默认 saved_artifacts 位置并返回目标路径。"""
    result = await svc.save_thread_artifact_to_workspace_view(
        thread_id="thread-1",
        current_uid="user-1",
        db=object(),
        path="/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/report.md",
    )
    assert result["saved_path"] == "/home/gem/user-data/saved_artifacts/report.md"
    assert live_files.expected_bytes(result["saved_path"]) == b"one\ntwo\n"


@pytest.mark.asyncio
async def test_save_artifact_uses_selected_workspace_destination(live_files):
    """验证保存 artifact 支持指定工作区目标目录并落到该目录下同名文件。"""
    result = await svc.save_thread_artifact_to_workspace_view(
        thread_id="thread-1",
        current_uid="user-1",
        db=object(),
        path="/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/report.md",
        destination_path="/exports/reports",
    )
    assert result["saved_path"] == "/home/gem/user-data/exports/reports/report.md"
    assert live_files.expected_bytes(result["saved_path"]) == b"one\ntwo\n"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "destination",
    ["../exports", "/exports/../reports", "/home/gem/user-data/exports", "/home/gem/skills/reporter"],
)
async def test_save_artifact_rejects_unsafe_destination(live_files, destination):
    """验证包含路径穿越、绝对用户数据前缀或 Skill 目录等不安全目标路径均被拒绝并返回 403。"""
    with pytest.raises(HTTPException) as exc:
        await svc.save_thread_artifact_to_workspace_view(
            thread_id="thread-1",
            current_uid="user-1",
            db=object(),
            path="/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/report.md",
            destination_path=destination,
        )
    assert exc.value.status_code == 403


@pytest.mark.asyncio
async def test_save_artifact_accepts_explicit_default_destination(live_files):
    """验证显式传入默认保存目录时仍映射到用户数据 saved_artifacts 目录。"""
    result = await svc.save_thread_artifact_to_workspace_view(
        thread_id="thread-1",
        current_uid="user-1",
        db=object(),
        path="/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/report.md",
        destination_path="/saved_artifacts",
    )
    assert result["saved_path"] == "/home/gem/user-data/saved_artifacts/report.md"
    assert live_files.expected_bytes(result["saved_path"]) == b"one\ntwo\n"


@pytest.mark.asyncio
async def test_save_artifact_rejects_missing_destination(live_files):
    """验证目标保存目录不存在时返回 404。"""
    with pytest.raises(HTTPException) as exc:
        await svc.save_thread_artifact_to_workspace_view(
            thread_id="thread-1",
            current_uid="user-1",
            db=object(),
            path="/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/report.md",
            destination_path="/missing",
        )
    assert exc.value.status_code == 404


@pytest.mark.asyncio
async def test_save_artifact_does_not_recreate_selected_directory_after_validation(live_files, monkeypatch):
    """验证目标目录校验通过后若被并发删除，保存流程返回 404 且不会私自重建目录。"""
    original_stat = live_files.stat_authorized_path

    def remove_after_stat(path, *, root):
        """在目录状态检查后立即移除该目录，模拟并发删除竞争。"""
        result = original_stat(path, root=root)
        live_files.directories.remove(path)
        return result

    monkeypatch.setattr(live_files, "stat_authorized_path", remove_after_stat)
    with pytest.raises(HTTPException) as exc:
        await svc.save_thread_artifact_to_workspace_view(
            thread_id="thread-1",
            current_uid="user-1",
            db=object(),
            path="/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/report.md",
            destination_path="/exports/reports",
        )
    assert exc.value.status_code == 404
    assert "/exports/reports" not in live_files.directories


@pytest.mark.asyncio
async def test_save_artifact_rejects_file_in_destination_path(live_files):
    """验证目标路径经过已有文件时返回 400，避免把文件当作目录。"""
    with pytest.raises(HTTPException) as exc:
        await svc.save_thread_artifact_to_workspace_view(
            thread_id="thread-1",
            current_uid="user-1",
            db=object(),
            path="/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/report.md",
            destination_path="/notes.txt/child",
        )
    assert exc.value.status_code == 400


@pytest.mark.asyncio
async def test_concurrent_artifact_saves_use_distinct_atomic_names(live_files):
    """验证并发保存同名 artifact 时生成互不冲突的原子目标名并保留各自内容。"""
    second_source = "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/outputs/report.md"
    live_files.add_runtime_file(second_source, b"second")

    first, second = await asyncio.gather(
        svc.save_thread_artifact_to_workspace_view(
            thread_id="thread-1",
            current_uid="user-1",
            db=object(),
            path="/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/report.md",
        ),
        svc.save_thread_artifact_to_workspace_view(
            thread_id="thread-1",
            current_uid="user-1",
            db=object(),
            path=second_source,
        ),
    )

    assert {first["saved_path"], second["saved_path"]} == {
        "/home/gem/user-data/saved_artifacts/report.md",
        "/home/gem/user-data/saved_artifacts/report (1).md",
    }
    assert set(live_files.expected_bytes(path) for path in (first["saved_path"], second["saved_path"])) == {
        b"one\ntwo\n",
        b"second",
    }
