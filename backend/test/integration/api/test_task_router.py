"""
任务管理路由的集成测试。
"""

from __future__ import annotations

import asyncio
import uuid

import pytest

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


async def test_task_routes_require_admin(test_client, standard_user):
    """非管理员用户访问任务 API 时应被拦截。"""
    headers = standard_user["headers"]

    list_response = await test_client.get("/api/tasks", headers=headers)
    assert list_response.status_code == 403

    detail_response = await test_client.get("/api/tasks/some-task", headers=headers)
    assert detail_response.status_code == 403

    cancel_response = await test_client.post("/api/tasks/some-task/cancel", headers=headers)
    assert cancel_response.status_code == 403


async def test_admin_can_list_tasks(test_client, admin_headers):
    """管理员应收到结构良好的任务列表载荷。"""
    response = await test_client.get("/api/tasks", headers=admin_headers)
    assert response.status_code == 200, response.text

    payload = response.json()
    assert "tasks" in payload
    assert isinstance(payload["tasks"], list)
    assert "summary" in payload
    assert isinstance(payload["summary"], dict)


async def test_cancel_unknown_task_returns_client_error(test_client, admin_headers):
    """取消不存在的任务时应返回 400 响应。"""
    response = await test_client.post("/api/tasks/not-real/cancel", headers=admin_headers)
    assert response.status_code == 400, response.text


async def test_enqueue_document_creates_task(
    test_client,
    admin_headers,
):
    """触发知识入库，确保任务记录被创建。"""
    create_response = await test_client.post(
        "/api/knowledge/databases",
        json={
            "database_name": f"pytest_task_router_{uuid.uuid4().hex[:8]}",
            "description": "Task router integration test",
            "embedding_model_spec": "siliconflow-cn:Pro/BAAI/bge-m3",
            "kb_type": "milvus",
            "additional_params": {},
        },
        headers=admin_headers,
    )
    assert create_response.status_code == 200, create_response.text
    kb_id = create_response.json()["kb_id"]

    try:
        upload_response = await test_client.post(
            "/api/knowledge/files/upload",
            params={"kb_id": kb_id},
            files={
                "file": (
                    f"pytest_task_{uuid.uuid4().hex[:8]}.txt",
                    b"task router integration test",
                    "text/plain",
                )
            },
            headers=admin_headers,
        )
        assert upload_response.status_code == 200, upload_response.text
        upload_payload = upload_response.json()
        file_path = upload_payload["file_path"]

        enqueue_response = await test_client.post(
            f"/api/knowledge/databases/{kb_id}/documents",
            json={
                "items": [file_path],
                "params": {
                    "content_type": "file",
                    "content_hashes": {file_path: upload_payload["content_hash"]},
                    "file_sizes": {file_path: upload_payload["size"]},
                },
            },
            headers=admin_headers,
        )
        assert enqueue_response.status_code == 200, enqueue_response.text

        enqueue_payload = enqueue_response.json()
        assert enqueue_payload.get("status") == "queued"
        task_id = enqueue_payload.get("task_id")
        assert task_id, "Knowledge ingestion did not return a task_id"

        # 任务在入队后应立即可以查询。
        detail_response = await test_client.get(f"/api/tasks/{task_id}", headers=admin_headers)
        assert detail_response.status_code == 200, detail_response.text
        detail_payload = detail_response.json().get("task", {})
        assert detail_payload.get("id") == task_id
        assert detail_payload.get("status") in {"queued", "pending", "running", "failed", "success", "cancelled"}

        # 确保任务在短时间内出现在列表接口中。
        for _ in range(10):
            list_response = await test_client.get("/api/tasks", headers=admin_headers)
            assert list_response.status_code == 200, list_response.text
            all_tasks = list_response.json().get("tasks", [])
            if any(entry.get("id") == task_id for entry in all_tasks):
                break
            await asyncio.sleep(0.2)
        else:
            pytest.fail("Task did not appear in list endpoint within timeout window")

        # 轮询等待 worker 成功完成，然后独立读取持久化的文件结果。
        detail_payload = {}
        for _ in range(120):
            detail_response = await test_client.get(f"/api/tasks/{task_id}", headers=admin_headers)
            assert detail_response.status_code == 200, detail_response.text
            detail_payload = detail_response.json().get("task", {})
            task_status = detail_payload.get("status")
            if task_status in {"success", "failed", "cancelled"}:
                break
            await asyncio.sleep(0.5)
        else:
            pytest.fail("Task did not reach a terminal status within timeout window")

        assert task_status == "success", detail_payload
        result = detail_payload.get("result") or {}
        assert result.get("failed") == 0, result
        assert len(result.get("items") or []) == 1, result
        file_id = result["items"][0].get("file_id")
        assert file_id, result

        file_response = await test_client.get(
            f"/api/knowledge/databases/{kb_id}/documents/{file_id}/basic",
            headers=admin_headers,
        )
        assert file_response.status_code == 200, file_response.text
        file_payload = file_response.json()
        file_meta = file_payload.get("meta") or file_payload
        assert file_meta.get("file_id") == file_id
        assert file_meta.get("status") == "parsed", file_payload
        assert file_meta.get("markdown_file"), file_payload
    finally:
        await test_client.delete(f"/api/knowledge/databases/{kb_id}", headers=admin_headers)
