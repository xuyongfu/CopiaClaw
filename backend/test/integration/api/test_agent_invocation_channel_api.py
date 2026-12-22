"""Agent Invocation 渠道消息接口集成测试：验证 /state 命令读取线程状态而不创建 Run。"""
from __future__ import annotations

import uuid

import pytest
from test.live_api_cleanup import make_test_conversation_metadata, make_test_conversation_title

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


async def test_channel_state_command_reads_thread_without_creating_run(test_client, admin_headers):
    """验证渠道消息 /state 被识别为 command，并返回线程 agent_state 负载。"""
    agents_response = await test_client.get("/api/agent", headers=admin_headers)
    assert agents_response.status_code == 200, agents_response.text
    agent_slug = agents_response.json()["agents"][0].get("slug") or agents_response.json()["agents"][0].get("agent_id")

    thread_response = await test_client.post(
        "/api/chat/thread",
        json={
            "agent_id": agent_slug,
            "title": make_test_conversation_title("agent-invocation-channel"),
            "metadata": make_test_conversation_metadata("agent-invocation-channel"),
        },
        headers=admin_headers,
    )
    assert thread_response.status_code == 200, thread_response.text
    thread_id = thread_response.json().get("thread_id") or thread_response.json().get("id")

    response = await test_client.post(
        "/api/agent-invocation/channel/messages",
        json={
            "channel": "cli",
            "account_id": "integration",
            "chat_id": "state-check",
            "thread_id": thread_id,
            "message_id": f"state-{uuid.uuid4().hex}",
            "agent_slug": agent_slug,
            "message": {"type": "text", "text": "/state"},
        },
        headers=admin_headers,
    )

    assert response.status_code == 200, response.text
    assert response.json()["kind"] == "command"
    assert response.json()["command"] == "state"
    assert "agent_state" in response.json()["state"]

    snapshot = await test_client.get(
        f"/api/agent/thread/{thread_id}/requests",
        params={"agent_slug": agent_slug},
        headers=admin_headers,
    )
    assert snapshot.status_code == 200, snapshot.text
    assert snapshot.json()["requests"] == []
    assert snapshot.json()["queue"]["status"] != "running"
