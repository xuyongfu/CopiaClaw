"""
设置路由接口的集成测试。
"""

from __future__ import annotations

import pytest

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


async def test_reranker_endpoint_is_offline(test_client, standard_user, admin_headers):
    """重排序器（reranker）列表接口已移除；所有角色都得到 404。"""
    for headers in (None, standard_user["headers"], admin_headers):
        response = await test_client.get("/api/settings/rerankers", headers=headers)
        assert response.status_code == 404, response.text
