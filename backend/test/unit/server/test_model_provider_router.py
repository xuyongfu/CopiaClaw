"""覆盖模型提供商路由请求模型与更新流程契约的单元测试。"""
import pytest

from server.routers import model_provider_router
from server.routers.model_provider_router import ModelProviderPayload


def test_model_provider_payload_accepts_embedding_and_rerank_urls():
    """验证 ModelProviderPayload 接收并保留独立的 embedding/rerank Base URL，并在排除空值序列化时输出。"""
    payload = ModelProviderPayload(
        provider_id="mixed-provider",
        display_name="Mixed Provider",
        base_url="https://api.example.com/v1",
        embedding_base_url="https://api.example.com/v1/embeddings",
        rerank_base_url="https://api.example.com/v1/rerank",
        capabilities=["chat", "embedding", "rerank"],
    )

    data = payload.model_dump(exclude_none=True)

    assert data["embedding_base_url"] == "https://api.example.com/v1/embeddings"
    assert data["rerank_base_url"] == "https://api.example.com/v1/rerank"


@pytest.mark.asyncio
async def test_update_provider_commits_before_refreshing_cache(monkeypatch):
    """验证更新提供商时按数据库提交、刷新模型缓存的顺序执行，并返回序列化后的提供商数据。"""
    calls = []

    class Db:
        """模拟数据库会话，按调用顺序记录 commit 事件。"""
        async def commit(self):
            """记录事务提交事件供顺序断言。"""
            calls.append("commit")

    class User:
        """提供当前用户最小替身，仅暴露路由需要的 username 属性。"""
        username = "admin"

    class Provider:
        """提供带 to_dict 序列化能力的提供商替身。"""
        def to_dict(self):
            """返回最小提供商字典供响应断言。"""
            return {"provider_id": "alibaba"}

    async def fake_update_provider_config(db, provider_id, data, username):
        """记录配置更新步骤并返回 Provider 替身。"""
        calls.append("update")
        return Provider()

    async def fake_refresh_model_cache():
        """记录模型缓存刷新步骤，替代真实缓存刷新。"""
        calls.append("refresh")

    monkeypatch.setattr(model_provider_router, "update_provider_config", fake_update_provider_config)
    monkeypatch.setattr(model_provider_router, "_refresh_model_cache", fake_refresh_model_cache)

    result = await model_provider_router.update_provider(
        "alibaba",
        ModelProviderPayload(enabled_models=[]),
        current_user=User(),
        db=Db(),
    )

    assert result == {"success": True, "data": {"provider_id": "alibaba"}}
    assert calls == ["update", "commit", "refresh"]
