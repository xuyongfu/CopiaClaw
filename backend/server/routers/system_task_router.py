"""用于查看、取消和删除后台任务的管理员 HTTP 路由。

位于 ``copiaclaw.services.task_service.tasker`` 之上的薄路由层；
所有路由都要求管理员用户。
"""
from fastapi import APIRouter, Depends, HTTPException, Query

from copiaclaw.storage.postgres.models_business import User
from copiaclaw.services.task_service import tasker
from server.utils.auth_middleware import get_admin_user

tasks = APIRouter(prefix="/tasks", tags=["tasks"])


@tasks.get("")
async def list_tasks(
    status: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=100),
    current_user: User = Depends(get_admin_user),
):
    """列出任务，可选按状态过滤。"""
    return await tasker.list_tasks(status=status, limit=limit)


@tasks.get("/{task_id}")
async def get_task(task_id: str, current_user: User = Depends(get_admin_user)):
    """按 id 获取单个任务。"""
    task = await tasker.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    return {"task": task}


@tasks.post("/{task_id}/cancel")
async def cancel_task(task_id: str, current_user: User = Depends(get_admin_user)):
    """请求取消任务。"""
    task = await tasker.cancel_task(task_id)
    if task is None:
        raise HTTPException(status_code=400, detail="Task cannot be cancelled")
    return {
        "task_id": task_id,
        "status": task.status,
        "cancel_requested": task.cancel_requested,
    }


@tasks.delete("/{task_id}")
async def delete_task(task_id: str, current_user: User = Depends(get_admin_user)):
    """按 id 删除任务。"""
    success = await tasker.delete_task(task_id)
    if not success:
        raise HTTPException(status_code=409, detail="Task must exist and be terminal before deletion")
    return {"task_id": task_id, "status": "deleted"}
