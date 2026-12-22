"""覆盖模型供应商载荷规范化、请求体覆盖校验、凭证状态、远端模型抓取与更新范围约束的单元测试。"""
import os
from types import SimpleNamespace

import pytest

os.environ.setdefault("OPENAI_API_KEY", "test-key")

from copiaclaw.models.providers.builtin import BUILTIN_PROVIDERS
from copiaclaw.models.providers.service import (
    _normalize_payload,
    _normalize_remote_model,
    _validate_request_body_overrides_scope,
    check_credential_status,
    fetch_remote_models,
    update_provider_config,
)


def test_normalize_payload_accepts_enabled_chat_model():
    """验证 chat 模型载荷默认 provider_type 为 openai、补齐 display_name 与 source，且不保留废弃 endpoint 字段。"""
    payload = _normalize_payload(
        {
            "provider_id": "openrouter-local",
            "display_name": "OpenRouter Local",
            "base_url": "https://openrouter.ai/api/v1",
            "enabled_models": [{"id": "anthropic/claude-sonnet-4.5", "type": "chat"}],
        }
    )

    assert payload["provider_id"] == "openrouter-local"
    assert payload["provider_type"] == "openai"
    assert "models_endpoint" not in payload
    assert "embedding_models_endpoint" not in payload
    assert payload["enabled_models"][0]["display_name"] == "anthropic/claude-sonnet-4.5"
    assert payload["enabled_models"][0]["source"] == "remote"


def test_normalize_payload_accepts_allowed_model_request_body_overrides():
    """验证允许的请求体覆盖字段被原样保留。"""
    overrides = {
        "enable_thinking": True,
        "thinking_budget": 1024,
        "thinking": {"type": "enabled"},
        "reasoning": {"future_provider_option": {"enabled": True}},
        "reasoning_effort": "high",
    }
    payload = _normalize_payload(
        {
            "provider_id": "siliconflow-local",
            "display_name": "SiliconFlow Local",
            "base_url": "https://api.siliconflow.cn/v1",
            "enabled_models": [
                {
                    "id": "Qwen/Qwen3-8B",
                    "type": "chat",
                    "request_body_overrides": overrides,
                }
            ],
        }
    )

    assert payload["enabled_models"][0]["request_body_overrides"] == overrides


@pytest.mark.parametrize(
    ("value", "error"),
    [
        (["enable_thinking"], "必须是 JSON 对象"),
        ({"messages": []}, "包含不支持的 extra_body 字段"),
        ({"thinking_budget": float("nan")}, "只能包含合法 JSON 值"),
    ],
)
def test_normalize_request_body_overrides_rejects_invalid_values(value, error):
    """参数化验证请求体覆盖拒绝非对象、禁止的 extra_body 字段与非合法 JSON 值。"""
    data = {
        "provider_id": "siliconflow-local",
        "display_name": "SiliconFlow Local",
        "base_url": "https://api.siliconflow.cn/v1",
        "enabled_models": [
            {
                "id": "Qwen/Qwen3-8B",
                "type": "chat",
                "request_body_overrides": value,
            }
        ],
    }
    with pytest.raises(ValueError, match=error):
        _normalize_payload(data)


@pytest.mark.parametrize(
    ("provider_type", "model_type", "error"),
    [
        ("anthropic", "chat", "仅支持 OpenAI 兼容供应商"),
        ("openai", "rerank", "仅支持 chat 模型"),
    ],
)
def test_request_body_overrides_require_openai_chat_model(provider_type, model_type, error):
    """参数化验证请求体覆盖仅允许 OpenAI 兼容供应商的 chat 模型。"""
    model = {
        "id": "model",
        "type": model_type,
        "request_body_overrides": {"thinking_budget": 1024},
    }
    with pytest.raises(ValueError, match=error):
        _validate_request_body_overrides_scope([model], provider_type)


@pytest.mark.asyncio
async def test_update_provider_config_rejects_provider_type_change_with_existing_overrides(monkeypatch):
    """验证已有 request_body_overrides 的 provider 变更 provider_type 时在写入前被拒绝。"""
    provider = SimpleNamespace(
        provider_id="openai-local",
        provider_type="openai",
        capabilities=["chat"],
        enabled_models=[
            {
                "id": "chat-model",
                "type": "chat",
                "request_body_overrides": {"enable_thinking": False},
            }
        ],
    )

    async def fake_get_model_provider(db, provider_id):
        """仅对目标 provider_id 返回预置 provider 的查询替身。"""
        del db
        return provider if provider_id == "openai-local" else None

    async def fail_update_model_provider(db, provider, data):
        """在非法载荷进入写入前直接使测试失败的守卫。"""
        pytest.fail("不应在非法 request_body_overrides 范围下写入 provider")

    monkeypatch.setattr("copiaclaw.models.providers.service.get_model_provider", fake_get_model_provider)
    monkeypatch.setattr("copiaclaw.models.providers.service.update_model_provider", fail_update_model_provider)

    with pytest.raises(ValueError, match="仅支持 OpenAI 兼容供应商"):
        await update_provider_config(None, "openai-local", {"provider_type": "anthropic"}, "tester")


def test_normalize_payload_accepts_anthropic_provider_type():
    """验证 anthropic 类型的 provider 载荷可正常规范化并保留模型手工来源。"""
    payload = _normalize_payload(
        {
            "provider_id": "xiaomi-token-plan",
            "display_name": "Xiaomi Token Plan",
            "provider_type": "anthropic",
            "base_url": "https://token-plan-cn.xiaomimimo.com/anthropic",
            "capabilities": ["chat"],
            "enabled_models": [{"id": "mimo-v2.5-pro", "type": "chat", "source": "manual"}],
        }
    )

    assert payload["provider_type"] == "anthropic"
    assert payload["enabled_models"][0]["id"] == "mimo-v2.5-pro"


def test_normalize_payload_rejects_unknown_enabled_model_type():
    """验证 enabled_models 中出现未知 type 时抛 ValueError。"""
    with pytest.raises(ValueError, match="type 必须是"):
        _normalize_payload(
            {
                "provider_id": "openrouter-local",
                "display_name": "OpenRouter Local",
                "base_url": "https://openrouter.ai/api/v1",
                "enabled_models": [{"id": "unknown-model", "type": "unknown"}],
            }
        )


def test_normalize_payload_allows_embedding_without_dimension():
    """embedding 模型的 dimension 是可选字段，不提供也不会报错。"""
    payload = _normalize_payload(
        {
            "provider_id": "embedding-local",
            "display_name": "Embedding Local",
            "base_url": "https://example.com/v1",
            "capabilities": ["embedding"],
            "embedding_base_url": "https://example.com/v1/embeddings",
            "enabled_models": [{"id": "text-embedding", "type": "embedding"}],
        }
    )
    assert payload["provider_id"] == "embedding-local"
    assert payload["enabled_models"][0].get("dimension") is None


def test_normalize_remote_model_preserves_detailed_model_config():
    """验证远端模型规范化保留多模态输入、最大输出 token、显示名及原始 metadata。"""
    model = _normalize_remote_model(
        {
            "id": "xiaomi/mimo-v2-omni",
            "name": "Xiaomi: MiMo-V2-Omni",
            "context_length": 262144,
            "architecture": {
                "input_modalities": ["text", "audio", "image", "video"],
                "output_modalities": ["text"],
            },
            "top_provider": {"max_completion_tokens": 65536},
            "supported_parameters": ["temperature", "tools"],
        }
    )

    assert model["id"] == "xiaomi/mimo-v2-omni"
    assert model["display_name"] == "Xiaomi: MiMo-V2-Omni"
    assert model["type"] == "chat"
    assert model["input_modalities"] == ["text", "audio", "image", "video"]
    assert model["max_completion_tokens"] == 65536
    assert model["raw_metadata"]["supported_parameters"] == ["temperature", "tools"]


def test_normalize_remote_model_uses_endpoint_model_type():
    """验证远端模型缺少有效 type 时采用调用方传入的端点模型类型。"""
    model = _normalize_remote_model({"id": "BAAI/bge-m3", "object": "model"}, "embedding")

    assert model["id"] == "BAAI/bge-m3"
    assert model["type"] == "embedding"


@pytest.mark.asyncio
async def test_fetch_remote_models_loads_embedding_only_when_capability_enabled(monkeypatch):
    """验证远端模型抓取仅对声明 embedding 能力的 provider 拉取嵌入端点，并合并 chat 与 embedding 结果。"""
    calls = []

    async def fake_fetch(client, provider, headers, endpoint, model_type):
        """记录端点与模型类型并返回占位远端模型。"""
        calls.append((endpoint, model_type))
        return [{"id": f"{model_type}-model", "type": model_type}]

    monkeypatch.setattr("copiaclaw.models.providers.service._fetch_models_from_endpoint", fake_fetch)

    class Provider:
        """声明 chat/embedding/rerank 能力与端点配置的 provider 替身。"""
        base_url = "https://example.com/v1"
        api_key = None
        api_key_env = None
        headers_json = {}
        capabilities = ["chat", "embedding", "rerank"]
        models_endpoint = "/models"
        embedding_models_endpoint = "/embeddings/models"
        rerank_models_endpoint = None

    models = await fetch_remote_models(Provider())

    assert calls == [("/models", "chat"), ("/embeddings/models", "embedding")]
    assert [model["type"] for model in models] == ["chat", "embedding"]


def test_normalize_payload_rejects_ollama_provider_type():
    """验证 ollama provider_type 被拒绝。"""
    with pytest.raises(ValueError, match="provider_type 必须是"):
        _normalize_payload(
            {
                "provider_id": "ollama-local",
                "display_name": "Ollama Local",
                "provider_type": "ollama",
                "base_url": "http://localhost:11434",
            }
        )


def test_builtin_provider_templates_default_to_openai_provider_type():
    """验证内置供应商模板均可规范化为 openai 类型且不包含 ollama provider。"""
    provider_types = {
        _normalize_payload(
            {
                "provider_id": provider["provider_id"],
                "display_name": provider["display_name"],
                "base_url": provider["base_url"],
                "provider_type": provider.get("provider_type"),
            }
        )["provider_type"]
        for provider in BUILTIN_PROVIDERS
    }
    assert provider_types == {"openai"}
    assert all("ollama" not in provider["provider_id"] for provider in BUILTIN_PROVIDERS)


@pytest.mark.parametrize(
    ("is_enabled", "api_key", "api_key_env", "expected"),
    [
        (False, None, None, "ok"),
        (True, "sk-test", None, "ok"),
        (True, None, "TEST_API_KEY", "ok"),
        (True, None, "MISSING_KEY", "warning"),
        (True, None, None, "warning"),
    ],
)
def test_check_credential_status(monkeypatch, is_enabled, api_key, api_key_env, expected):
    """check_credential_status 依据启用状态与凭证配置返回 ok / warning。"""
    if api_key_env == "TEST_API_KEY":
        monkeypatch.setenv(api_key_env, "exists")
    elif api_key_env == "MISSING_KEY":
        monkeypatch.delenv(api_key_env, raising=False)

    provider = SimpleNamespace(is_enabled=is_enabled, api_key=api_key, api_key_env=api_key_env)

    assert check_credential_status(provider) == expected


# ==================== 手动添加模型 / source 字段 ====================


def test_normalize_payload_accepts_manual_source():
    """source=manual 表示管理员手动添加的模型，规范化保留该标签。"""
    payload = _normalize_payload(
        {
            "provider_id": "custom-local",
            "display_name": "Custom Local",
            "base_url": "https://example.com/v1",
            "capabilities": ["chat"],
            "enabled_models": [{"id": "my-chat-model", "type": "chat", "source": "manual"}],
        }
    )

    assert payload["enabled_models"][0]["source"] == "manual"


def test_normalize_payload_rejects_invalid_source():
    """source 仅允许 manual 或 remote，其他取值视为非法。"""
    with pytest.raises(ValueError, match="source 必须是"):
        _normalize_payload(
            {
                "provider_id": "custom-local",
                "display_name": "Custom Local",
                "base_url": "https://example.com/v1",
                "enabled_models": [{"id": "x", "type": "chat", "source": "custom"}],
            }
        )


def test_normalize_payload_rejects_model_type_not_in_capabilities():
    """provider 仅声明 chat 能力时，不允许写入 embedding 类型的模型。"""
    with pytest.raises(ValueError, match="不在 provider 能力"):
        _normalize_payload(
            {
                "provider_id": "chat-only",
                "display_name": "Chat Only",
                "base_url": "https://example.com/v1",
                "capabilities": ["chat"],
                "enabled_models": [{"id": "rogue-embedding", "type": "embedding", "dimension": 1024}],
            }
        )


def test_normalize_payload_allows_model_type_within_capabilities():
    """provider 同时声明 chat + embedding 时，两类模型均可正常写入。"""
    payload = _normalize_payload(
        {
            "provider_id": "multi-cap",
            "display_name": "Multi Cap",
            "base_url": "https://example.com/v1",
            "capabilities": ["chat", "embedding"],
            "embedding_base_url": "https://example.com/v1/embeddings",
            "embedding_models_endpoint": "/embeddings/models",
            "enabled_models": [
                {"id": "chat-1", "type": "chat", "source": "manual"},
                {
                    "id": "embed-1",
                    "type": "embedding",
                    "source": "manual",
                    "dimension": 1024,
                },
            ],
        }
    )

    types = [model["type"] for model in payload["enabled_models"]]
    sources = [model["source"] for model in payload["enabled_models"]]
    assert types == ["chat", "embedding"]
    assert sources == ["manual", "manual"]
