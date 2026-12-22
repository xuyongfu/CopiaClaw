"""用户级 Agent 环境变量 HTTP 接口的鉴权、读写替换、校验与用户隔离测试。"""
from __future__ import annotations

import pytest

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]

AGENT_ENV_PATH = "/api/user/agent-env"


async def test_agent_env_requires_auth(test_client):
    """未登录访问 agent-env 返回 401。"""
    response = await test_client.get(AGENT_ENV_PATH)
    assert response.status_code == 401


async def test_agent_env_round_trip_and_replace(test_client, standard_user):
    """环境变量支持读写，PUT 以整体替换语义覆盖原内容并保留空值。"""
    headers = standard_user["headers"]

    initial_response = await test_client.get(AGENT_ENV_PATH, headers=headers)
    assert initial_response.status_code == 200, initial_response.text
    assert initial_response.json()["env"] == {}

    payload = {"env": {"COPIACLAW_TEST_TOKEN": "secret", "COPIACLAW_EMPTY_VALUE": ""}}
    save_response = await test_client.put(AGENT_ENV_PATH, json=payload, headers=headers)
    assert save_response.status_code == 200, save_response.text
    assert save_response.json()["env"] == payload["env"]

    replace_response = await test_client.put(
        AGENT_ENV_PATH,
        json={"env": {"COPIACLAW_TEST_TOKEN": "updated"}},
        headers=headers,
    )
    assert replace_response.status_code == 200, replace_response.text
    assert replace_response.json()["env"] == {"COPIACLAW_TEST_TOKEN": "updated"}

    final_response = await test_client.get(AGENT_ENV_PATH, headers=headers)
    assert final_response.status_code == 200, final_response.text
    assert final_response.json()["env"] == {"COPIACLAW_TEST_TOKEN": "updated"}


async def test_agent_env_rejects_invalid_keys(test_client, standard_user):
    """非法环境变量键名被拒绝返回 400。"""
    response = await test_client.put(
        AGENT_ENV_PATH,
        json={"env": {"INVALID-KEY": "value"}},
        headers=standard_user["headers"],
    )
    assert response.status_code == 400


async def test_agent_env_rejects_duplicate_normalized_keys(test_client, standard_user):
    """去除空格后重复的键名被拒绝返回 400。"""
    response = await test_client.put(
        AGENT_ENV_PATH,
        json={"env": {"COPIACLAW_TOKEN": "first", " COPIACLAW_TOKEN ": "second"}},
        headers=standard_user["headers"],
    )
    assert response.status_code == 400


async def test_agent_env_is_user_scoped(test_client, standard_user, admin_headers):
    """不同用户的 agent-env 相互隔离，admin 看不到普通用户的变量。"""
    standard_headers = standard_user["headers"]
    user_payload = {"env": {"COPIACLAW_USER_ONLY": "user-value"}}

    user_save_response = await test_client.put(AGENT_ENV_PATH, json=user_payload, headers=standard_headers)
    assert user_save_response.status_code == 200, user_save_response.text

    admin_response = await test_client.get(AGENT_ENV_PATH, headers=admin_headers)
    assert admin_response.status_code == 200, admin_response.text
    assert admin_response.json()["env"] != user_payload["env"]

    user_response = await test_client.get(AGENT_ENV_PATH, headers=standard_headers)
    assert user_response.status_code == 200, user_response.text
    assert user_response.json()["env"] == user_payload["env"]
