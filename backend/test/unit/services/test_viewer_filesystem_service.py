"""Viewer 文件系统服务单元测试：验证实时 Project Workdir 的目录浏览、读取、搜索、上传、创建与删除。"""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from starlette.datastructures import UploadFile

import copiaclaw.services.viewer_filesystem_service as svc
from copiaclaw.workspace.errors import FileTransferLimitError
from copiaclaw.workspace.workdir import Workdir
from copiaclaw.services.workdir_service import AuthorizedWorkdir


class _Backend:
    """实现 Workdir backend 接口的内存替身，提供授权目录、文件读写与上传的隔离测试数据。"""
    def __init__(self):
        """初始化内存文件、目录与上传记录。"""
        self.uploads = []
        self.files = {
            "/projects/11111111-1111-4111-8111-111111111111/report.txt": b"hello\nworld\n",
        }
        self.directories = {
            "/projects/11111111-1111-4111-8111-111111111111": [
                {"name": "outputs", "is_dir": True, "size": 0, "modified_at": 1},
                {"name": "report.txt", "is_dir": False, "size": 12, "modified_at": 2},
            ],
            "/projects/11111111-1111-4111-8111-111111111111/outputs": [],
        }

    def list_authorized_directory(self, path, *, root):
        """校验 root 边界后返回指定目录条目，缺失目录抛 FileNotFoundError。"""
        assert root == "/projects/11111111-1111-4111-8111-111111111111"
        if path not in self.directories:
            raise FileNotFoundError(path)
        return self.directories[path]

    def download_authorized_file_to_path(self, path, target, max_bytes):
        """按 max_bytes 限制将授权文件复制到目标路径，并返回写入字节数。"""
        content = self.files.get(path)
        if content is None:
            raise FileNotFoundError(path)
        if len(content) > max_bytes:
            raise FileTransferLimitError("file exceeds limit")
        Path(target).write_bytes(content)
        return len(content)

    def read_authorized_file(self, path, max_bytes):
        """按 max_bytes 限制读取授权文件内容，越限抛 FileTransferLimitError。"""
        content = self.files.get(path)
        if content is None:
            raise FileNotFoundError(path)
        if len(content) > max_bytes:
            raise FileTransferLimitError("file exceeds limit")
        return content

    def search_authorized_tree(self, root, query, **_kwargs):
        """广度优先遍历授权目录树，按名称或路径大小写不敏感匹配查询词。"""
        results = []
        pending = [root]
        while pending:
            directory = pending.pop(0)
            for item in self.directories.get(directory, []):
                path = f"{directory.rstrip('/')}/{item['name']}"
                if item["is_dir"]:
                    pending.append(path)
                if query.lower() in item["name"].lower() or query.lower() in path.lower():
                    results.append({"path": path, **item})
        return results

    def create_authorized_directory(self, parent, name, *, root):
        """校验 root 边界并返回新建目录的条目元数据。"""
        assert root == "/projects/11111111-1111-4111-8111-111111111111"
        return {"is_dir": True, "size": 0, "modified_at": 1}

    def delete_authorized_path(self, path, *, root):
        """校验 root 边界后删除内存文件，文件不存在时抛 FileNotFoundError。"""
        assert root == "/projects/11111111-1111-4111-8111-111111111111"
        if self.files.pop(path, None) is None:
            raise FileNotFoundError(path)

    def upload_authorized_file_from_path(self, path, source, *, overwrite=True):
        """把本地源文件写入指定授权路径，overwrite=False 时拒绝覆盖已有文件。"""
        if not overwrite and path in self.files:
            raise FileExistsError(path)
        self.uploads.append(path)
        self.files[path] = Path(source).read_bytes()
        return {"is_dir": False, "size": len(self.files[path]), "modified_at": 0}


@pytest.fixture
def realtime_viewer(monkeypatch):
    """把授权 Workdir 解析固定为测试绑定，并返回共享的 _Backend 内存实例。"""
    backend = _Backend()
    binding = AuthorizedWorkdir(
        conversation_id=1,
        thread_id="thread-1",
        uid="user-1",
        workdir=Workdir("projects/11111111-1111-4111-8111-111111111111", backend),
        project_id="11111111-1111-4111-8111-111111111111",
        directory_mode="managed",
    )

    async def resolve(**kwargs):
        """断言线程与用户上下文后返回预置 AuthorizedWorkdir 绑定。"""
        assert kwargs["thread_id"] == "thread-1"
        assert kwargs["uid"] == "user-1"
        return binding

    monkeypatch.setattr(svc, "resolve_authorized_workdir", resolve)
    return backend


@pytest.mark.asyncio
async def test_viewer_root_is_realtime_project_workdir(realtime_viewer):
    """根路径 / 映射到当前线程实时 Project Workdir，目录项生成虚拟路径并保持目录优先排序。"""
    result = await svc.list_viewer_filesystem_tree(
        thread_id="thread-1", path="/", current_user=SimpleNamespace(uid="user-1"), db=object()
    )
    assert [item["name"] for item in result["entries"]] == ["outputs", "report.txt"]
    assert result["entries"][0]["path"] == "/outputs/"
    assert result["entries"][1]["path"] == "/report.txt"


@pytest.mark.asyncio
async def test_viewer_rejects_other_project_and_user_data(realtime_viewer):
    """涉及其他项目或用户数据目录的绝对路径必须以 403 拒绝。"""
    for path in ("/home/gem/user-data/projects/other/file.txt", "/home/gem/user-data/a.txt"):
        with pytest.raises(HTTPException) as exc:
            await svc.read_viewer_file_content(
                thread_id="thread-1", path=path, current_user=SimpleNamespace(uid="user-1"), db=object()
            )
        assert exc.value.status_code == 403


@pytest.mark.asyncio
async def test_viewer_reads_live_file_without_revision(realtime_viewer):
    """直接读取实时 Workdir 文件并返回文本预览内容与 preview_type。"""
    result = await svc.read_viewer_file_content(
        thread_id="thread-1",
        path="/report.txt",
        current_user=SimpleNamespace(uid="user-1"),
        db=object(),
    )
    assert result["content"] == "hello\nworld\n"
    assert result["preview_type"] == "text"


@pytest.mark.asyncio
async def test_viewer_rejects_other_workdir_runtime_identity(realtime_viewer):
    """其他 Workdir 的 runtime 绝对路径不能映射到当前线程，必须以 403 拒绝。"""
    with pytest.raises(HTTPException) as exc:
        await svc.read_viewer_file_content(
            thread_id="thread-1",
            path="/home/gem/user-data/projects/other/report.txt",
            current_user=SimpleNamespace(uid="user-1"),
            db=object(),
        )

    assert exc.value.status_code == 403


@pytest.mark.asyncio
async def test_viewer_missing_live_file_returns_not_found(realtime_viewer):
    """实时 Workdir 中不存在的虚拟文件读取返回 404。"""
    with pytest.raises(HTTPException) as exc:
        await svc.read_viewer_file_content(
            thread_id="thread-1",
            path="/missing.txt",
            current_user=SimpleNamespace(uid="user-1"),
            db=object(),
        )
    assert exc.value.status_code == 404


@pytest.mark.asyncio
async def test_viewer_create_and_delete_use_same_live_backend(realtime_viewer):
    """创建目录和删除文件均落到同一实时 backend，并在内存状态中生效。"""
    created = await svc.create_viewer_directory(
        thread_id="thread-1",
        parent_path="/",
        name="drafts",
        current_user=SimpleNamespace(uid="user-1"),
        db=object(),
    )
    assert created["entry"]["path"] == "/drafts/"
    deleted = await svc.delete_viewer_file(
        thread_id="thread-1",
        path="/report.txt",
        current_user=SimpleNamespace(uid="user-1"),
        db=object(),
    )
    assert deleted["success"] is True
    assert realtime_viewer.files == {}


@pytest.mark.asyncio
async def test_viewer_search_walks_current_workdir(realtime_viewer):
    """搜索遍历当前 Workdir 子树，同时匹配文件名和目录名。"""
    realtime_viewer.directories["/projects/11111111-1111-4111-8111-111111111111/outputs"] = [
        {"name": "final-report.md", "is_dir": False, "size": 10, "modified_at": 3}
    ]
    result = await svc.search_viewer_files(
        thread_id="thread-1", query="report", current_user=SimpleNamespace(uid="user-1"), db=object()
    )
    assert [item["name"] for item in result["entries"]] == ["report.txt", "final-report.md"]

    directory_result = await svc.search_viewer_files(
        thread_id="thread-1",
        query="output",
        current_user=SimpleNamespace(uid="user-1"),
        db=object(),
    )
    assert directory_result["entries"][0]["name"] == "outputs"
    assert directory_result["entries"][0]["is_dir"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "files",
    [
        [UploadFile(filename="report.txt", file=BytesIO(b"replacement"))],
        [
            UploadFile(filename="duplicate.txt", file=BytesIO(b"first")),
            UploadFile(filename="duplicate.txt", file=BytesIO(b"second")),
        ],
    ],
)
async def test_viewer_upload_rejects_existing_and_batch_duplicate_names_without_writing(
    realtime_viewer,
    files,
):
    """上传遇同名文件或批内重名时返回 409，且不得写入任何文件或记录上传。"""
    original = dict(realtime_viewer.files)

    with pytest.raises(HTTPException) as exc:
        await svc.upload_viewer_files(
            thread_id="thread-1",
            parent_path="/",
            files=files,
            current_user=SimpleNamespace(uid="user-1"),
            db=object(),
        )

    assert exc.value.status_code == 409
    assert realtime_viewer.uploads == []
    assert realtime_viewer.files == original


@pytest.mark.asyncio
async def test_viewer_upload_maps_final_no_clobber_conflict_to_409(realtime_viewer):
    """最终落盘阶段触发 no-clobber 冲突时映射为 409。"""
    realtime_viewer.directories["/projects/11111111-1111-4111-8111-111111111111"] = []

    with pytest.raises(HTTPException) as exc:
        await svc.upload_viewer_files(
            thread_id="thread-1",
            parent_path="/",
            files=[UploadFile(filename="report.txt", file=BytesIO(b"replacement"))],
            current_user=SimpleNamespace(uid="user-1"),
            db=object(),
        )

    assert exc.value.status_code == 409


@pytest.mark.asyncio
async def test_viewer_upload_returns_scope_path_and_artifact_url(realtime_viewer):
    """上传成功返回虚拟路径、大小、UTC 时间与线程 artifact URL，且不覆盖已有文件。"""
    realtime_viewer.directories["/projects/11111111-1111-4111-8111-111111111111"] = []

    result = await svc.upload_viewer_files(
        thread_id="thread-1",
        parent_path="/",
        files=[UploadFile(filename="new.txt", file=BytesIO(b"content"))],
        current_user=SimpleNamespace(uid="user-1"),
        db=object(),
    )

    assert result["entries"] == [
        {
            "path": "/new.txt",
            "name": "new.txt",
            "is_dir": False,
            "size": 7,
            "modified_at": "1970-01-01T00:00:00+00:00",
            "artifact_url": (
                "/api/chat/thread/thread-1/artifacts/home/gem/user-data/"
                "projects/11111111-1111-4111-8111-111111111111/new.txt"
            ),
        }
    ]
    assert (
        realtime_viewer.files["/projects/11111111-1111-4111-8111-111111111111/report.txt"]
        == b"hello\nworld\n"
    )
