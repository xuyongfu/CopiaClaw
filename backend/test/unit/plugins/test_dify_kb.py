"""Dify 只读知识库连接器单元测试：覆盖创建参数校验、只读限制、检索结果映射与错误降级。"""
from __future__ import annotations

import pytest

from copiaclaw.knowledge.implementations.dify import DifyKB
from copiaclaw.knowledge.read_models import KnowledgeBaseConfig


class _FakeResponse:
    """模拟带 raise_for_status 与 json 的最小 HTTP 响应。"""
    def __init__(self, payload: dict):
        """保存将返回的 JSON 载荷。"""
        self._payload = payload

    def raise_for_status(self) -> None:
        """模拟成功响应不抛出 HTTP 错误。"""
        return None

    def json(self) -> dict:
        """返回预设响应载荷。"""
        return self._payload


class _FakeAsyncClient:
    """模拟异步 HTTP 客户端，校验检索请求参数并返回预设响应或抛出异常。"""
    def __init__(self, response_payload: dict | None = None, raises: Exception | None = None, **kwargs):
        """保存响应载荷与可选异常，忽略额外的客户端参数。"""
        del kwargs
        self._response_payload = response_payload or {}
        self._raises = raises

    async def __aenter__(self):
        """返回自身作为异步上下文管理器。"""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """不吞掉上下文中的异常。"""
        return False

    async def post(self, url: str, json: dict, headers: dict):
        """校验 Dify 检索请求的 URL、鉴权与检索参数，并按配置返回响应或抛出异常。"""
        assert "/datasets/" in url
        assert headers.get("Authorization", "").startswith("Bearer ")
        if self._raises:
            raise self._raises
        assert json["retrieval_model"]["search_method"] == "semantic_search"
        assert json["retrieval_model"]["top_k"] == 5
        assert json["retrieval_model"]["reranking_enable"] is False
        assert json["retrieval_model"]["score_threshold_enabled"] is True
        assert json["retrieval_model"]["score_threshold"] == 0.3
        return _FakeResponse(self._response_payload)


@pytest.mark.asyncio
async def test_dify_rejects_folder_rename(tmp_path):
    """Dify 为只读检索连接器，重命名文件夹必须被拒绝。"""
    kb = DifyKB(str(tmp_path))

    with pytest.raises(ValueError, match="只读检索连接器不支持该操作"):
        await kb.rename_folder("kb-1", "folder-1", "renamed")


def test_dify_create_params_config_and_validation():
    """创建参数配置声明三个必填选项；规范化去除首尾空白且不添加分块参数。"""
    config = DifyKB.get_create_params_config()
    keys = [option["key"] for option in config["options"]]
    assert keys == ["dify_api_url", "dify_token", "dify_dataset_id"]
    assert all(option["required"] for option in config["options"])

    params = DifyKB.normalize_additional_params(
        {
            "dify_api_url": " https://api.dify.ai/v1 ",
            "dify_token": " token ",
            "dify_dataset_id": " dataset-123 ",
        }
    )
    assert params == {
        "dify_api_url": "https://api.dify.ai/v1",
        "dify_token": "token",
        "dify_dataset_id": "dataset-123",
    }
    assert "chunk_preset_id" not in params


def test_dify_validation_rejects_missing_or_invalid_params():
    """缺少必填参数或 API URL 不以 /v1 结尾时拒绝配置。"""
    with pytest.raises(ValueError, match="Dify 参数缺失"):
        DifyKB.normalize_additional_params({"dify_api_url": "https://api.dify.ai/v1"})

    with pytest.raises(ValueError, match="必须以 /v1 结尾"):
        DifyKB.normalize_additional_params(
            {
                "dify_api_url": "https://api.dify.ai",
                "dify_token": "token",
                "dify_dataset_id": "dataset-123",
            }
        )


@pytest.mark.asyncio
async def test_dify_kb_aquery_maps_records(monkeypatch, tmp_path):
    """检索结果把 Dify 记录映射为内容、分数及来源/文档/分块元数据。"""
    kb = DifyKB(str(tmp_path))
    slug = "kb_test_dify"
    query_options = {
        "search_mode": "vector",
        "final_top_k": 5,
        "score_threshold_enabled": True,
        "similarity_threshold": 0.3,
    }
    additional_params = {
        "dify_api_url": "https://api.dify.ai/v1",
        "dify_token": "token",
        "dify_dataset_id": "dataset-123",
    }
    config = KnowledgeBaseConfig(
        kb_id=slug,
        kb_type="dify",
        query_params={"options": query_options},
        additional_params=additional_params,
    )

    payload = {
        "records": [
            {
                "score": 0.98,
                "segment": {
                    "id": "seg-1",
                    "position": 2,
                    "content": "hello world",
                    "document": {"id": "doc-1", "name": "Doc One"},
                },
            }
        ]
    }

    monkeypatch.setattr(
        "copiaclaw.knowledge.implementations.dify.httpx.AsyncClient",
        lambda **kwargs: _FakeAsyncClient(response_payload=payload, **kwargs),
    )

    result = await kb.aquery(
        "hello",
        slug,
        config=config,
    )
    assert len(result) == 1
    assert result[0]["content"] == "hello world"
    assert result[0]["score"] == 0.98
    assert result[0]["metadata"]["source"] == "Doc One"
    assert result[0]["metadata"]["file_id"] == "doc-1"
    assert result[0]["metadata"]["chunk_id"] == "seg-1"
    assert result[0]["metadata"]["chunk_index"] == 2


@pytest.mark.asyncio
async def test_dify_kb_aquery_error_returns_empty(monkeypatch, tmp_path):
    """检索请求异常时返回空列表而不抛出。"""
    kb = DifyKB(str(tmp_path))
    slug = "kb_test_dify_error"
    additional_params = {
        "dify_api_url": "https://api.dify.ai/v1",
        "dify_token": "token",
        "dify_dataset_id": "dataset-123",
    }
    config = KnowledgeBaseConfig(
        kb_id=slug,
        kb_type="dify",
        query_params={"options": {}},
        additional_params=additional_params,
    )

    monkeypatch.setattr(
        "copiaclaw.knowledge.implementations.dify.httpx.AsyncClient",
        lambda **kwargs: _FakeAsyncClient(raises=RuntimeError("boom"), **kwargs),
    )

    result = await kb.aquery(
        "hello",
        slug,
        config=config,
    )
    assert result == []
