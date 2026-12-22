"""
API Key 路由端点的集成测试。
"""

from __future__ import annotations

import asyncio
import os
import uuid

import pytest
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from copiaclaw.services.oidc_service import restore_deleted_oidc_user
from copiaclaw.storage.postgres.models_business import APIKey, User

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]

API_KEYS_PATH = "/api/user/apikey/"
# 受登录保护的轻量端点，用于验证 Bearer 鉴权（API Key / JWT）是否生效，无需执行智能体
PROTECTED_PATH = "/api/agent"


def _create_payload(name: str) -> dict[str, str]:
    """构造带有全新幂等 request_id 的创建请求体。"""
    return {"request_id": str(uuid.uuid4()), "name": name}


async def test_list_api_keys_requires_auth(test_client):
    """列出 API Key 需要身份认证。"""
    response = await test_client.get(API_KEYS_PATH)
    assert response.status_code == 401


async def test_list_api_keys_requires_admin(test_client, admin_headers):
    """列出 API Key 需要管理员权限。"""
    response = await test_client.get(API_KEYS_PATH, headers=admin_headers)
    assert response.status_code == 200, response.text
    data = response.json()
    assert "api_keys" in data
    assert "total" in data


async def test_create_api_key(test_client, admin_headers):
    """管理员应当能够创建新的 API Key。"""
    payload = _create_payload("Test API Key")
    response = await test_client.post(API_KEYS_PATH, json=payload, headers=admin_headers)
    assert response.status_code == 200, response.text
    data = response.json()
    assert "api_key" in data
    assert "secret" in data
    assert data["api_key"]["name"] == "Test API Key"
    assert data["api_key"]["key_prefix"].startswith("yxkey_")
    assert data["secret"].startswith(data["api_key"]["key_prefix"])

    replay = await test_client.post(API_KEYS_PATH, json=payload, headers=admin_headers)
    assert replay.status_code == 200, replay.text
    assert replay.json() == data

    conflict = await test_client.post(
        API_KEYS_PATH,
        json={**payload, "name": "Different intent"},
        headers=admin_headers,
    )
    assert conflict.status_code == 409, conflict.text


async def test_concurrent_create_replays_one_committed_api_key(test_client, admin_headers):
    """同一幂等请求并发到达时只提交一行，并向双方发布同一 secret。"""

    payload = _create_payload("Concurrent Replay")
    responses = await asyncio.gather(
        test_client.post(API_KEYS_PATH, json=payload, headers=admin_headers),
        test_client.post(API_KEYS_PATH, json=payload, headers=admin_headers),
    )

    assert [response.status_code for response in responses] == [200, 200]
    assert responses[0].json() == responses[1].json()
    created = responses[0].json()

    engine = create_async_engine(os.environ["POSTGRES_URL"], pool_pre_ping=True)
    try:
        factory = async_sessionmaker(engine, expire_on_commit=False)
        async with factory() as db:
            row_count = await db.scalar(select(func.count(APIKey.id)).where(APIKey.request_id == payload["request_id"]))
        assert row_count == 1
    finally:
        await engine.dispose()
        await test_client.delete(f"{API_KEYS_PATH}{created['api_key']['id']}", headers=admin_headers)


async def test_get_api_key(test_client, admin_headers):
    """管理员应当能够获取单个 API Key。"""
    # 先创建一个密钥
    create_response = await test_client.post(API_KEYS_PATH, json=_create_payload("Get Test"), headers=admin_headers)
    assert create_response.status_code == 200
    created = create_response.json()["api_key"]

    # 再获取该密钥
    response = await test_client.get(f"{API_KEYS_PATH}{created['id']}", headers=admin_headers)
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["api_key"]["id"] == created["id"]
    assert data["api_key"]["name"] == "Get Test"


async def test_update_api_key(test_client, admin_headers):
    """管理员应当能够更新 API Key。"""
    # 创建密钥
    create_response = await test_client.post(API_KEYS_PATH, json=_create_payload("Update Test"), headers=admin_headers)
    assert create_response.status_code == 200
    created = create_response.json()["api_key"]

    # 更新该密钥
    response = await test_client.put(
        f"{API_KEYS_PATH}{created['id']}",
        json={"name": "Updated Name", "is_enabled": False},
        headers=admin_headers,
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["api_key"]["name"] == "Updated Name"
    assert data["api_key"]["is_enabled"] is False


async def test_original_creation_intent_remains_replayable_after_mutable_fields_change(test_client, admin_headers):
    """重命名后重放原始创建载荷，仍返回相同的 key 与 secret。"""
    payload = _create_payload("Original Intent")
    create_response = await test_client.post(API_KEYS_PATH, json=payload, headers=admin_headers)
    assert create_response.status_code == 200, create_response.text
    created = create_response.json()

    update_response = await test_client.put(
        f"{API_KEYS_PATH}{created['api_key']['id']}",
        json={"name": "Renamed Later"},
        headers=admin_headers,
    )
    assert update_response.status_code == 200, update_response.text

    replay_response = await test_client.post(API_KEYS_PATH, json=payload, headers=admin_headers)
    assert replay_response.status_code == 200, replay_response.text
    assert replay_response.json()["secret"] == created["secret"]
    assert replay_response.json()["api_key"]["id"] == created["api_key"]["id"]
    assert replay_response.json()["api_key"]["name"] == "Renamed Later"

    await test_client.delete(f"{API_KEYS_PATH}{created['api_key']['id']}", headers=admin_headers)


async def test_delete_api_key(test_client, admin_headers):
    """管理员应当能够删除 API Key。"""
    # 创建密钥
    create_response = await test_client.post(API_KEYS_PATH, json=_create_payload("Delete Test"), headers=admin_headers)
    assert create_response.status_code == 200
    created = create_response.json()["api_key"]

    # 删除该密钥
    response = await test_client.delete(f"{API_KEYS_PATH}{created['id']}", headers=admin_headers)
    assert response.status_code == 200, response.text
    assert response.json()["success"] is True

    # 验证其已被删除
    get_response = await test_client.get(f"{API_KEYS_PATH}{created['id']}", headers=admin_headers)
    assert get_response.status_code == 404


async def test_revoked_api_key_cannot_be_resurrected_by_replaying_creation_request(test_client, admin_headers):
    """删除 key 会留下 tombstone，使其创建请求重放发生冲突，旧 secret 持续被拒绝。"""
    payload = _create_payload("Revocation Tombstone")
    create_response = await test_client.post(API_KEYS_PATH, json=payload, headers=admin_headers)
    assert create_response.status_code == 200, create_response.text
    secret = create_response.json()["secret"]
    api_key_id = create_response.json()["api_key"]["id"]

    delete_response = await test_client.delete(f"{API_KEYS_PATH}{api_key_id}", headers=admin_headers)
    assert delete_response.status_code == 200, delete_response.text

    replay_response = await test_client.post(API_KEYS_PATH, json=payload, headers=admin_headers)
    assert replay_response.status_code == 409, replay_response.text
    assert "secret" not in replay_response.text.lower()

    auth_response = await test_client.get(PROTECTED_PATH, headers={"Authorization": f"Bearer {secret}"})
    assert auth_response.status_code == 401, auth_response.text


async def test_user_delete_oidc_restore_cannot_republish_or_enable_old_api_key(test_client, admin_headers):
    """用户恢复不能清除删除事务写入的凭据 tombstone。"""

    suffix = uuid.uuid4().hex[:12]
    user_response = await test_client.post(
        "/api/auth/users",
        json={"username": f"revive_{suffix}", "password": "routerTest123!", "role": "user"},
        headers=admin_headers,
    )
    assert user_response.status_code == 200, user_response.text
    user_id = user_response.json()["id"]
    payload = {**_create_payload("Deleted User Tombstone"), "user_id": user_id}
    create_response = await test_client.post(API_KEYS_PATH, json=payload, headers=admin_headers)
    assert create_response.status_code == 200, create_response.text
    created = create_response.json()
    api_key_id = created["api_key"]["id"]
    secret = created["secret"]
    engine = create_async_engine(os.environ["POSTGRES_URL"], pool_pre_ping=True)
    factory = async_sessionmaker(engine, expire_on_commit=False)

    try:
        delete_response = await test_client.delete(f"/api/auth/users/{user_id}", headers=admin_headers)
        assert delete_response.status_code == 200, delete_response.text

        async with factory() as db:
            deleted_user = await db.get(User, user_id)
            persisted_key = await db.get(APIKey, api_key_id)
            assert deleted_user is not None and deleted_user.is_deleted == 1
            assert persisted_key is not None and persisted_key.is_enabled is False
            assert persisted_key.revoked_at is not None
            await restore_deleted_oidc_user(
                db,
                deleted_user,
                {"name": f"restored_{suffix}", "username": f"restored_{suffix}", "sub": f"test:{suffix}"},
            )

        list_response = await test_client.get(API_KEYS_PATH, headers=admin_headers)
        assert list_response.status_code == 200, list_response.text
        assert api_key_id not in {item["id"] for item in list_response.json()["api_keys"]}

        replay_response = await test_client.post(API_KEYS_PATH, json=payload, headers=admin_headers)
        assert replay_response.status_code == 409, replay_response.text
        assert "secret" not in replay_response.json()

        enable_response = await test_client.put(
            f"{API_KEYS_PATH}{api_key_id}",
            json={"is_enabled": True},
            headers=admin_headers,
        )
        assert enable_response.status_code == 404, enable_response.text

        auth_response = await test_client.get(PROTECTED_PATH, headers={"Authorization": f"Bearer {secret}"})
        assert auth_response.status_code == 401, auth_response.text

        async with factory() as db:
            persisted_key = await db.get(APIKey, api_key_id)
            assert persisted_key is not None and persisted_key.revoked_at is not None
            assert persisted_key.is_enabled is False
    finally:
        async with factory() as db:
            await db.execute(delete(APIKey).where(APIKey.id == api_key_id))
            await db.execute(delete(User).where(User.id == user_id))
            await db.commit()
        await engine.dispose()


async def test_regenerate_api_key_endpoint_is_removed(test_client, admin_headers):
    """已弃用的 regenerate 端点不得再被路由（返回 404）。"""
    response = await test_client.post(f"{API_KEYS_PATH}1/regenerate", headers=admin_headers)
    assert response.status_code == 404, response.text


async def test_api_key_auth_protected_endpoint(test_client, admin_headers):
    """验证 API Key 可作为 Bearer 令牌用于认证受保护端点。"""
    # 创建一个 API Key
    create_response = await test_client.post(API_KEYS_PATH, json=_create_payload("Auth Test"), headers=admin_headers)
    assert create_response.status_code == 200
    api_key_secret = create_response.json()["secret"]
    created = create_response.json()["api_key"]

    try:
        response = await test_client.get(
            PROTECTED_PATH,
            headers={"Authorization": f"Bearer {api_key_secret}"},
        )
        assert response.status_code == 200, response.text
    finally:
        # 清理：删除测试用 API Key
        await test_client.delete(f"{API_KEYS_PATH}{created['id']}", headers=admin_headers)


async def test_api_key_auth_requires_valid_key(test_client):
    """验证无效 API Key 会被拒绝。"""
    # 使用无效 API Key 调用受保护端点
    response = await test_client.get(
        PROTECTED_PATH,
        headers={"Authorization": "Bearer yxkey_invalid_key_that_does_not_exist"},
    )
    assert response.status_code == 401, response.text


async def test_api_key_auth_requires_bearer_prefix(test_client, admin_headers):
    """验证 API Key 必须带有 'Bearer ' 前缀。"""
    # 创建一个 API Key
    admin_response = await test_client.post(API_KEYS_PATH, json=_create_payload("Prefix Test"), headers=admin_headers)
    assert admin_response.status_code == 200
    api_key_secret = admin_response.json()["secret"]
    created = admin_response.json()["api_key"]

    try:
        # 不带 Bearer 前缀调用应当失败
        response = await test_client.get(
            PROTECTED_PATH,
            headers={"Authorization": api_key_secret},  # 缺少 "Bearer " 前缀
        )
        assert response.status_code == 401, response.text
    finally:
        # 清理：删除测试用 API Key
        await test_client.delete(f"{API_KEYS_PATH}{created['id']}", headers=admin_headers)


async def test_api_key_auto_binds_to_current_user(test_client, admin_headers):
    """验证未指定 user_id 时创建的 API Key 会自动绑定到创建者。"""
    # 以管理员身份创建 API Key
    create_response = await test_client.post(
        API_KEYS_PATH,
        json=_create_payload("Auto Bind Test"),
        headers=admin_headers,
    )
    assert create_response.status_code == 200
    created = create_response.json()["api_key"]

    try:
        # 验证 user_id 已设置（自动绑定到管理员）
        assert created["user_id"] is not None, "API Key should be auto-bound to creator"
    finally:
        # 清理：删除测试用 API Key
        await test_client.delete(f"{API_KEYS_PATH}{created['id']}", headers=admin_headers)
