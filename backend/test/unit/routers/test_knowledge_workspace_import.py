"""覆盖工作区文件导入知识库路由：读取工作区文件、上传 MinIO 并生成导入项，以及拒绝目录路径。"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from server.routers import knowledge_router

pytestmark = pytest.mark.asyncio


async def test_import_workspace_files_uploads_workspace_file_to_minio(monkeypatch):
    """验证导入路由校验文档能力与去重及重名查询，把工作区文件上传到知识库 MinIO 桶并返回包含路径、哈希、大小和工作区路径的导入项。"""
    async def fake_ensure_database_supports_documents(slug: str, operation: str) -> None:
        """测试桩：断言知识库 slug 与操作名称包含文档添加。"""
        assert slug == "db_1"
        assert "文档添加" in operation

    async def fake_file_existed_in_db(slug: str, content_hash: str) -> bool:
        """测试桩：断言去重查询参数并返回未存在。"""
        assert slug == "db_1"
        assert content_hash
        return False

    async def fake_get_same_name_files(slug: str, filename: str) -> list:
        """测试桩：断言重名查询参数并返回空列表。"""
        assert slug == "db_1"
        assert filename == "note.md"
        return []

    async def fake_upload(bucket_name: str, file_name: str, data: bytes) -> str:
        """测试桩：断言上传桶、对象名与内容并返回模拟 URL。"""
        assert bucket_name == knowledge_router.MinIOClient.KB_BUCKETS["documents"]
        assert file_name.startswith("db_1/upload/note_")
        assert data == b"# workspace note\n"
        return f"http://minio/{bucket_name}/{file_name}"

    monkeypatch.setattr(
        knowledge_router,
        "_ensure_database_supports_documents",
        fake_ensure_database_supports_documents,
    )

    user = SimpleNamespace(id="user_1")

    async def fake_read_workspace_file_bytes(*, path, current_user):
        """测试桩：断言工作区路径与用户并返回文件名与内容字节。"""
        assert path == "/note.md"
        assert current_user is user
        return "note.md", b"# workspace note\n"

    monkeypatch.setattr(knowledge_router, "read_workspace_file_bytes", fake_read_workspace_file_bytes)
    monkeypatch.setattr(knowledge_router.knowledge_base, "file_existed_in_db", fake_file_existed_in_db)
    monkeypatch.setattr(knowledge_router.knowledge_base, "get_same_name_files", fake_get_same_name_files)
    monkeypatch.setattr(knowledge_router, "aupload_file_to_minio", fake_upload)

    result = await knowledge_router.import_workspace_files(
        knowledge_router.WorkspaceImportRequest(kb_id="db_1", paths=["/note.md"]),
        current_user=user,
    )

    assert result["status"] == "success"
    assert len(result["items"]) == 1
    item = result["items"][0]
    assert item["file_path"].startswith(
        f"http://minio/{knowledge_router.MinIOClient.KB_BUCKETS['documents']}/db_1/upload/note_"
    )
    assert item["content_hash"]
    assert item["filename"] == "note.md"
    assert item["size"] == len(b"# workspace note\n")
    assert item["workspace_path"] == "/note.md"


async def test_import_workspace_files_rejects_directory(monkeypatch):
    """验证导入路径为目录时读取阶段抛出的 400 错误会透传给调用方。"""
    async def fake_ensure_database_supports_documents(slug: str, operation: str) -> None:
        """测试桩：跳过文档能力校验。"""
        return None

    async def fake_read_workspace_file_bytes(**_kwargs):
        """测试桩：模拟读取目录时抛出 400 错误。"""
        raise HTTPException(status_code=400, detail="当前路径不是文件: /folder")

    monkeypatch.setattr(
        knowledge_router,
        "_ensure_database_supports_documents",
        fake_ensure_database_supports_documents,
    )
    monkeypatch.setattr(knowledge_router, "read_workspace_file_bytes", fake_read_workspace_file_bytes)

    with pytest.raises(HTTPException) as exc_info:
        await knowledge_router.import_workspace_files(
            knowledge_router.WorkspaceImportRequest(kb_id="db_1", paths=["/folder"]),
            current_user=SimpleNamespace(id="user_1"),
        )

    assert exc_info.value.status_code == 400
    assert "不是文件" in exc_info.value.detail
