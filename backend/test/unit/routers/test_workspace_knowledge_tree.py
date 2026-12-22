"""覆盖工作区知识库树与文件预览路由：分页文档列表到树节点的映射、非文档知识库拒绝以及文件预览直连。"""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from server.routers import workspace_router
from server.routers.workspace_router import workspace_knowledge
from server.utils.auth_middleware import get_required_user
from copiaclaw.knowledge import preview
from copiaclaw.knowledge.read_models import KnowledgeBaseDetail
from copiaclaw.storage.postgres.models_business import User


class FakeKnowledgeBase:
    """模拟知识库服务的测试桩，返回可配置的文档支持能力及固定分页文档列表，并记录列表调用参数。"""
    def __init__(self, *, supports: bool = True):
        """初始化文档支持开关与列表调用记录。"""
        self.supports = supports
        self.list_calls = []

    async def check_accessible(self, _user, _kb_id):
        """始终返回当前用户可访问指定知识库。"""
        return True

    async def get_database_document_support(self, kb_id):
        """根据 supports 返回 milvus 或 dify 类型的知识库详情及文档支持标记。"""
        database = KnowledgeBaseDetail(
            kb_id=kb_id,
            name="知识库",
            description=None,
            kb_type="milvus" if self.supports else "dify",
            embedding_model_spec=None,
            llm_model_spec=None,
            query_params={},
            additional_params={},
            share_config={"version": 2, "read_scope": None, "manage_scope": None},
            created_by=None,
            created_at=None,
        )
        return database, self.supports

    async def list_document_files(self, **kwargs):
        """记录列表参数并返回包含虚拟文件夹和普通文件的分页结果。"""
        self.list_calls.append(kwargs)
        return {
            "items": [
                {
                    "file_id": "__virtual_folder__:root:资料/",
                    "filename": "资料",
                    "status": "done",
                    "is_folder": True,
                    "parent_id": None,
                    "is_virtual_folder": True,
                    "path_prefix": "资料/",
                    "created_at": None,
                    "updated_at": None,
                    "file_size": 0,
                },
                {
                    "file_id": "file_1",
                    "filename": "alpha.pdf",
                    "status": "indexed",
                    "is_folder": False,
                    "parent_id": None,
                    "is_virtual_folder": False,
                    "path_prefix": None,
                    "created_at": "2026-06-20T00:00:00Z",
                    "updated_at": "2026-06-20T01:00:00Z",
                    "file_size": 2048,
                    "has_original_file": True,
                    "has_parsed_markdown": True,
                },
            ],
            "page": kwargs["page"],
            "page_size": kwargs["page_size"],
            "total": 2,
            "has_more": False,
            "parent_id": kwargs["parent_id"],
            "path_prefix": kwargs["path_prefix"] or "",
        }


def _build_client(monkeypatch, fake_kb: FakeKnowledgeBase) -> TestClient:
    """构建注入当前用户依赖并用伪知识库替换工作区路由知识库获取的测试客户端。"""
    app = FastAPI()
    app.include_router(workspace_knowledge, prefix="/api")

    async def fake_required_user():
        """测试桩：返回普通用户作为当前登录用户。"""
        return User(username="user", uid="user", password_hash="x", role="user", department_id=1)

    app.dependency_overrides[get_required_user] = fake_required_user
    monkeypatch.setattr(workspace_router, "_get_knowledge_base", lambda: fake_kb)
    return TestClient(app)


def test_workspace_knowledge_tree_uses_paginated_document_listing(monkeypatch):
    """验证知识库树路由把分页与过滤参数传给文档列表接口，并将虚拟文件夹与普通文件映射为带路径、大小和修改时间的树节点。"""
    fake_kb = FakeKnowledgeBase()
    client = _build_client(monkeypatch, fake_kb)

    response = client.get(
        "/api/workspace/knowledge/tree",
        params={
            "kb_id": "kb_1",
            "parent_id": "folder_1",
            "path_prefix": "资料/",
            "page": 2,
            "page_size": 100,
            "files_only": True,
        },
    )

    assert response.status_code == 200, response.text
    assert fake_kb.list_calls == [
        {
            "kb_id": "kb_1",
            "parent_id": "folder_1",
            "path_prefix": "资料/",
            "page": 2,
            "page_size": 100,
            "recursive": False,
            "files_only": True,
            "include_stats": False,
        }
    ]
    payload = response.json()
    assert payload["page"] == 2
    assert payload["total"] == 2
    assert payload["entries"][0]["is_virtual_folder"] is True
    assert payload["entries"][0]["path"] == "/knowledge/kb_1/virtual/%E8%B5%84%E6%96%99%2F"
    assert payload["entries"][1]["path"] == "/knowledge/kb_1/file/file_1"
    assert payload["entries"][1]["size"] == 2048
    assert payload["entries"][1]["modified_at"] == "2026-06-20T01:00:00Z"


def test_workspace_knowledge_tree_rejects_non_document_kb(monkeypatch):
    """验证对不支持文件浏览的知识库返回 501 并提示不支持文件浏览。"""
    client = _build_client(monkeypatch, FakeKnowledgeBase(supports=False))

    response = client.get("/api/workspace/knowledge/tree", params={"kb_id": "kb_1"})

    assert response.status_code == 501
    assert "不支持文件浏览" in response.json()["detail"]


def test_workspace_knowledge_file_calls_knowledge_preview_directly(monkeypatch):
    """验证知识库文件预览路由直接把 kb_id 与 file_id 传给知识预览服务并返回其内容。"""
    client = _build_client(monkeypatch, FakeKnowledgeBase())
    calls = []

    async def read_preview(*, kb_id: str, file_id: str) -> dict:
        """测试桩：记录预览请求参数并返回文本预览结果。"""
        calls.append((kb_id, file_id))
        return {
            "source": "knowledge",
            "kb_id": kb_id,
            "file_id": file_id,
            "content": "preview",
            "preview_type": "text",
            "supported": True,
        }

    monkeypatch.setattr(preview, "read_knowledge_file_preview", read_preview)

    response = client.get(
        "/api/workspace/knowledge/file",
        params={"kb_id": "kb_1", "file_id": "file_1"},
    )

    assert response.status_code == 200, response.text
    assert response.json()["content"] == "preview"
    assert calls == [("kb_1", "file_1")]

def test_workspace_knowledge_download_rejects_non_document_kb(monkeypatch):
    """知识库下载接口与树/预览接口一致，拒绝不支持文档的知识库。"""
    fake_kb = FakeKnowledgeBase(supports=False)
    client = _build_client(monkeypatch, fake_kb)

    response = client.get(
        "/api/workspace/knowledge/download",
        params={"kb_id": "kb_1", "file_id": "file_1"},
    )

    assert response.status_code == 501
    assert "不支持文件浏览" in response.json()["detail"]
