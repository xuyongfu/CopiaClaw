"""个人工作区与知识库文件浏览的 HTTP 路由。

工作区读写委派给 ``workspace_service``（路径边界与权限在该层强制校验）；
知识库只读浏览与下载在路由内先校验知识库访问权限与文档支持，再调用知识库
运行时，并将二进制预览包装为流式响应。
"""
from __future__ import annotations

import io
from urllib.parse import quote

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from server.utils.auth_middleware import get_db, get_required_user
from copiaclaw.services.workspace_service import (
    create_workspace_directory,
    delete_workspace_path,
    download_workspace_file,
    list_workspace_tree,
    read_workspace_file_content,
    search_workspace_files,
    upload_workspace_files,
    write_workspace_file_content,
)
from copiaclaw.storage.postgres.models_business import User

workspace = APIRouter(prefix="/workspace", tags=["workspace"])
workspace_knowledge = APIRouter(prefix="/workspace", tags=["workspace"])


class CreateWorkspaceDirectoryRequest(BaseModel):
    """创建单个工作区目录的请求体。"""
    parent_path: str
    name: str


class UpdateWorkspaceFileContentRequest(BaseModel):
    """覆写工作区文本文件内容的请求体。"""
    path: str
    content: str


def _get_knowledge_base():
    """仅在已注册的知识库工作区路由被调用时加载重运行时。"""

    from copiaclaw.knowledge.runtime import knowledge_base

    return knowledge_base


async def _ensure_knowledge_read_access(current_user: User, kb_id: str) -> None:
    """校验当前用户对目标知识库的访问权限，拒绝时抛出 403。"""
    allowed = await _get_knowledge_base().check_accessible(
        {
            "uid": current_user.uid,
            "role": current_user.role,
            "department_id": current_user.department_id,
        },
        kb_id,
    )
    if not allowed:
        raise HTTPException(status_code=403, detail="Access denied")


async def _ensure_knowledge_supports_documents(kb_id: str) -> None:
    """检查知识库存在且支持文件浏览，不存在抛 404，不支持抛 501。"""
    db_info, supports_documents = await _get_knowledge_base().get_database_document_support(kb_id)
    if not db_info:
        raise HTTPException(status_code=404, detail=f"知识库 {kb_id} 不存在")
    if not supports_documents:
        raise HTTPException(status_code=501, detail=f"{db_info.name or db_info.kb_type} 不支持文件浏览")


def _raise_knowledge_read_error(error: ValueError) -> None:
    """将知识库读取的 ValueError 映射为 HTTP 错误：Dify 不支持返回 501，其余返回 400。"""
    message = str(error) or "知识库文件读取失败"
    if message.startswith("Dify 知识库不支持"):
        raise HTTPException(status_code=501, detail=message) from error
    raise HTTPException(status_code=400, detail=message) from error


def _workspace_knowledge_entry(kb_id: str, item: dict) -> dict:
    """把知识库文档项转换为工作区树条目，生成只读虚拟路径。

    虚拟文件夹路径编码 ``path_prefix``；普通文件夹与文件分别使用
    ``/knowledge/{kb_id}/folder/{file_id}/`` 与 ``/knowledge/{kb_id}/file/{file_id}``。
    """
    is_dir = bool(item.get("is_folder"))
    is_virtual_folder = bool(item.get("is_virtual_folder"))
    file_id = item.get("file_id")
    path_prefix = item.get("path_prefix") or ""
    if is_virtual_folder:
        path = f"/knowledge/{kb_id}/virtual/{quote(path_prefix, safe='')}"
    elif is_dir:
        path = f"/knowledge/{kb_id}/folder/{file_id}/"
    else:
        path = f"/knowledge/{kb_id}/file/{file_id}"

    return {
        "source": "knowledge",
        "kb_id": kb_id,
        "file_id": file_id,
        "parent_id": item.get("parent_id"),
        "path": path,
        "virtual_path": path,
        "name": item.get("filename") or file_id,
        "is_dir": is_dir,
        "size": 0 if is_dir else int(item.get("file_size") or 0),
        "modified_at": item.get("updated_at") or item.get("created_at") or "",
        "readonly": True,
        "status": item.get("status") or "done",
        "has_original_file": bool(item.get("has_original_file")),
        "has_parsed_markdown": bool(item.get("has_parsed_markdown")),
        "is_virtual_folder": is_virtual_folder,
        "path_prefix": path_prefix,
    }


@workspace.get("/tree", response_model=dict)
async def get_workspace_tree(
    path: str = Query("/", description="工作区目录路径"),
    recursive: bool = Query(False, description="是否递归返回子目录文件"),
    files_only: bool = Query(False, description="是否仅返回文件"),
    include_unbound_project_dirs: bool = Query(False, description="Project 选目录时展示未绑定目录"),
    current_user: User = Depends(get_required_user),
    db: AsyncSession = Depends(get_db),
):
    """列出当前用户工作区目录树，支持递归、仅文件与展示未绑定 Project 目录。"""
    return await list_workspace_tree(
        path=path,
        recursive=recursive,
        files_only=files_only,
        include_unbound_project_dirs=include_unbound_project_dirs,
        current_user=current_user,
        db=db,
    )


@workspace.get("/search", response_model=dict)
async def search_workspace_files_route(
    query: str = Query(..., description="搜索关键词"),
    current_user: User = Depends(get_required_user),
):
    """按关键词搜索当前用户工作区内的文件。"""
    return await search_workspace_files(query=query, current_user=current_user)


def _binary_preview_response(data: dict) -> StreamingResponse:
    """将二进制预览数据包装为内联流式响应，并写入预览类型与编码文件名响应头。"""
    filename = data.get("filename") or "preview"
    preview_type = data.get("preview_type") or "unsupported"
    return StreamingResponse(
        io.BytesIO(data.get("content") or b""),
        media_type=data.get("media_type") or "application/octet-stream",
        headers={
            "Content-Disposition": f"inline; filename*=UTF-8''{quote(filename)}",
            "X-CopiaClaw-Preview-Type": preview_type,
            "X-CopiaClaw-Preview-Filename": quote(filename),
        },
    )


def _preview_response(data):
    """若预览结果为二进制载荷则转为流式响应，否则原样返回。"""
    if isinstance(data, dict) and data.get("binary"):
        return _binary_preview_response(data)
    return data


@workspace.get("/file")
async def get_workspace_file(
    path: str = Query(..., description="工作区文件路径"),
    current_user: User = Depends(get_required_user),
):
    """读取工作区文件并返回预览内容（二进制文件返回流式响应）。"""
    return await read_workspace_file_content(path=path, current_user=current_user)


@workspace_knowledge.get("/knowledge/tree", response_model=dict)
async def get_workspace_knowledge_tree(
    kb_id: str = Query(..., description="知识库 ID"),
    parent_id: str | None = Query(None, description="父文件夹 ID"),
    path_prefix: str | None = Query(None, description="虚拟目录路径前缀"),
    page: int = Query(1, ge=1, description="页码"),
    page_size: int = Query(100, ge=1, le=500, description="每页数量"),
    recursive: bool = Query(False, description="是否递归返回子目录文件"),
    files_only: bool = Query(False, description="是否仅返回文件"),
    current_user: User = Depends(get_required_user),
):
    """分页列出知识库文件树并映射为工作区只读条目。"""
    await _ensure_knowledge_read_access(current_user, kb_id)
    await _ensure_knowledge_supports_documents(kb_id)
    try:
        data = await _get_knowledge_base().list_document_files(
            kb_id=kb_id,
            parent_id=parent_id,
            path_prefix=path_prefix,
            page=page,
            page_size=page_size,
            recursive=recursive,
            files_only=files_only,
            include_stats=False,
        )
        return {
            "entries": [_workspace_knowledge_entry(kb_id, item) for item in data.get("items", [])],
            "readonly": True,
            "page": data.get("page", page),
            "page_size": data.get("page_size", page_size),
            "total": data.get("total", 0),
            "has_more": bool(data.get("has_more")),
            "parent_id": data.get("parent_id"),
            "path_prefix": data.get("path_prefix", ""),
        }
    except ValueError as error:
        _raise_knowledge_read_error(error)


@workspace_knowledge.get("/knowledge/file")
async def get_workspace_knowledge_file(
    kb_id: str = Query(..., description="知识库 ID"),
    file_id: str = Query(..., description="知识库文件 ID"),
    current_user: User = Depends(get_required_user),
):
    """预览知识库文件内容，二进制内容以流式响应返回。"""
    await _ensure_knowledge_read_access(current_user, kb_id)
    await _ensure_knowledge_supports_documents(kb_id)
    try:
        from copiaclaw.knowledge.preview import read_knowledge_file_preview

        return _preview_response(await read_knowledge_file_preview(kb_id=kb_id, file_id=file_id))
    except ValueError as error:
        _raise_knowledge_read_error(error)


@workspace_knowledge.get("/knowledge/download")
async def download_workspace_knowledge_file(
    kb_id: str = Query(..., description="知识库 ID"),
    file_id: str = Query(..., description="知识库文件 ID"),
    variant: str = Query("original", description="下载模式：original 或 parsed"),
    current_user: User = Depends(get_required_user),
):
    """以附件流下载知识库文件，``variant`` 选择原始文件或解析后文件。"""
    await _ensure_knowledge_read_access(current_user, kb_id)
    await _ensure_knowledge_supports_documents(kb_id)
    try:
        data = await _get_knowledge_base().get_file_download(kb_id=kb_id, file_id=file_id, variant=variant)
    except ValueError as error:
        _raise_knowledge_read_error(error)

    filename = data["filename"]
    return StreamingResponse(
        io.BytesIO(data["content"]),
        media_type=data["media_type"],
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename)}"},
    )


@workspace.put("/file", response_model=dict)
async def update_workspace_file(
    payload: UpdateWorkspaceFileContentRequest,
    current_user: User = Depends(get_required_user),
):
    """覆写工作区内的可编辑文本文件内容。"""
    return await write_workspace_file_content(
        path=payload.path,
        content=payload.content,
        current_user=current_user,
    )


@workspace.delete("/file", response_model=dict)
async def delete_workspace_file_route(
    path: str = Query(..., description="工作区文件或目录路径"),
    current_user: User = Depends(get_required_user),
):
    """删除工作区内的文件或目录。"""
    return await delete_workspace_path(path=path, current_user=current_user)


@workspace.post("/directory", response_model=dict)
async def create_workspace_directory_route(
    payload: CreateWorkspaceDirectoryRequest,
    current_user: User = Depends(get_required_user),
):
    """在工作区指定父目录下创建单级目录。"""
    return await create_workspace_directory(
        parent_path=payload.parent_path,
        name=payload.name,
        current_user=current_user,
    )


@workspace.post("/upload", response_model=dict)
async def upload_workspace_files_route(
    parent_path: str = Form(..., description="父目录路径"),
    files: list[UploadFile] = File(..., description="上传文件列表"),
    current_user: User = Depends(get_required_user),
):
    """将上传文件批量写入工作区指定父目录。"""
    return await upload_workspace_files(parent_path=parent_path, files=files, current_user=current_user)


@workspace.get("/download")
async def download_workspace(
    path: str = Query(..., description="工作区文件路径"),
    current_user: User = Depends(get_required_user),
):
    """以附件形式下载工作区文件。"""
    return await download_workspace_file(path=path, current_user=current_user)
