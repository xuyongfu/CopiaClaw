"""覆盖模型选择器（chat/embedding/rerank）加载、参数转换、OpenCode 会话头、请求体覆盖合并与 embedding 重试告警的单元测试。"""
import json
from types import SimpleNamespace

import httpx
import pytest
import requests
from copiaclaw.models.chat import LangChainChatAdapter, load_chat_model, resolve_chat_model_spec, select_model
from copiaclaw.models.embed import OtherEmbedding, select_embedding_model
from copiaclaw.models.providers.cache import ModelInfo
from copiaclaw.models.rerank import OpenAIReranker, get_reranker


def _model_info(model_type: str) -> ModelInfo:
    """构造指定模型类型的 ModelInfo 测试数据（embedding 附带维度）。"""
    return ModelInfo(
        provider_id="test-provider",
        model_id=f"namespace/{model_type}-model",
        model_type=model_type,
        display_name=f"Test {model_type}",
        api_key="test-key",
        base_url="https://example.com/v1",
        provider_type="openai",
        dimension=1024 if model_type == "embedding" else None,
    )


def _chat_model_info(
    provider_id: str,
    model_id: str,
    provider_type: str = "openai",
    request_body_overrides: dict | None = None,
) -> ModelInfo:
    """构造指定 provider、模型与覆盖参数的 chat ModelInfo 测试数据。"""
    return ModelInfo(
        provider_id=provider_id,
        model_id=model_id,
        model_type="chat",
        display_name=model_id,
        api_key="test-key",
        base_url="https://example.com/v1",
        provider_type=provider_type,
        request_body_overrides=request_body_overrides or {},
    )


def _capture_embed_warnings(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """替换 embedding 日志器并返回收集到的 warning 列表。"""
    warnings = []
    monkeypatch.setattr(
        "copiaclaw.models.embed.logger",
        SimpleNamespace(
            warning=warnings.append,
            error=lambda *_args, **_kwargs: None,
            info=lambda *_args, **_kwargs: None,
        ),
    )
    return warnings


def _requests_embedding_response(status_code: int, content: bytes | None = None) -> requests.Response:
    """构造带指定状态码与响应体的同步 requests Response。"""
    response = requests.Response()
    response.status_code = status_code
    response.url = "https://example.com/v1/embeddings"
    response._content = content or b'{"error":"temporary error"}'
    return response


def _httpx_embedding_response(status_code: int, content: str | None = None) -> httpx.Response:
    """构造带指定状态码与响应体的 httpx Response。"""
    request = httpx.Request("POST", "https://example.com/v1/embeddings")
    return httpx.Response(status_code, request=request, text=content or '{"error":"temporary error"}')


@pytest.mark.parametrize(
    "selector,args",
    [
        (select_model, {"model_spec": "unknown-provider:namespace/model"}),
        (load_chat_model, {"fully_specified_name": "unknown-provider:namespace/model"}),
        (select_embedding_model, {"model_id": "unknown-provider:namespace/model"}),
        (get_reranker, {"model_id": "unknown-provider:namespace/model"}),
    ],
)
def test_selectors_report_unknown_unconfigured_specs(selector, args):
    """参数化验证四类模型选择入口对未配置 spec 均抛出值错误。"""
    with pytest.raises(ValueError, match="Unknown|未找到模型"):
        selector(**args)


def test_resolve_chat_model_spec_prefers_explicit_then_fallback():
    """验证 chat model spec 优先使用去空白后的显式值，为空时回退 fallback。"""
    assert resolve_chat_model_spec(" explicit:model ", fallback="fallback:model") == "explicit:model"
    assert resolve_chat_model_spec("", fallback=" fallback:model ") == "fallback:model"


def test_resolve_chat_model_spec_rejects_all_empty():
    """验证显式与 fallback 均为空时抛出 model spec 不能为空错误。"""
    with pytest.raises(ValueError, match="model spec 不能为空"):
        resolve_chat_model_spec("", fallback=None)


def test_select_embedding_model_loads_model_from_cache(monkeypatch):
    """验证 embedding 选择器从缓存模型信息构造 OtherEmbedding 并保留模型名与维度。"""
    monkeypatch.setattr(
        "copiaclaw.models.embed.model_cache.get_model_info",
        lambda spec: _model_info("embedding") if spec == "test-provider:namespace/embedding-model" else None,
    )

    model = select_embedding_model("test-provider:namespace/embedding-model")

    assert isinstance(model, OtherEmbedding)
    assert model.model == "namespace/embedding-model"
    assert model.dimension == 1024


def test_select_model_wraps_langchain_model_and_expands_model_params(monkeypatch):
    """验证 select_model 将模型参数与超时传给 load_chat_model 并返回 LangChainChatAdapter 封装。"""
    fake_model = SimpleNamespace()
    captured = {}

    monkeypatch.setattr(
        "copiaclaw.models.chat.model_cache.get_model_info",
        lambda spec: (
            _chat_model_info("test-provider", "namespace/chat-model")
            if spec == "test-provider:namespace/chat-model"
            else None
        ),
    )

    def fake_load_chat_model(spec, **kwargs):
        """记录加载 spec 与关键字参数并返回假底层模型。"""
        captured["spec"] = spec
        captured["kwargs"] = kwargs
        return fake_model

    monkeypatch.setattr("copiaclaw.models.chat.load_chat_model", fake_load_chat_model)

    model = select_model(
        "test-provider:namespace/chat-model",
        model_params={"temperature": 0.2},
        timeout=60.0,
    )

    assert isinstance(model, LangChainChatAdapter)
    assert model.model is fake_model
    assert model.model_name == "namespace/chat-model"
    assert captured == {
        "spec": "test-provider:namespace/chat-model",
        "kwargs": {"temperature": 0.2, "timeout": 60.0},
    }


def test_select_model_maps_anthropic_max_completion_tokens(monkeypatch):
    """验证 anthropic 供应商下 max_completion_tokens 被映射为 max_tokens。"""
    captured = {}

    monkeypatch.setattr(
        "copiaclaw.models.chat.model_cache.get_model_info",
        lambda spec: (
            _chat_model_info("anthropic", "mimo-v2.5", provider_type="anthropic")
            if spec == "anthropic:mimo-v2.5"
            else None
        ),
    )
    monkeypatch.setattr(
        "copiaclaw.models.chat.load_chat_model",
        lambda spec, **kwargs: captured.update({"spec": spec, "kwargs": kwargs}) or SimpleNamespace(),
    )

    select_model("anthropic:mimo-v2.5", model_params={"max_completion_tokens": 123})

    assert captured == {"spec": "anthropic:mimo-v2.5", "kwargs": {"max_tokens": 123}}


def test_load_chat_model_uses_toolcall_chunk_fix_for_openai_compatible(monkeypatch):
    """验证 siliconflow OpenAI 兼容模型使用 ChatCompletionsAdapter 修复流式 tool_call 累积缺陷，保持流式开启并写入模型 metadata。"""
    from copiaclaw.models.chat import ChatCompletionsAdapter

    monkeypatch.setattr(
        "copiaclaw.models.chat.model_cache.get_model_info",
        lambda spec: (
            _chat_model_info("siliconflow-cn", "deepseek-ai/DeepSeek-V4-Flash")
            if spec == "siliconflow-cn:deepseek-ai/DeepSeek-V4-Flash"
            else None
        ),
    )

    model = load_chat_model("siliconflow-cn:deepseek-ai/DeepSeek-V4-Flash")

    # 不再按 provider 禁用流式，改用归一化子类规避 v3 流式累积丢 tool_call 字段的缺陷
    assert isinstance(model, ChatCompletionsAdapter)
    assert model.disable_streaming is False
    assert model.metadata["copiaclaw_provider_id"] == "siliconflow-cn"
    assert model.metadata["copiaclaw_provider_type"] == "openai"
    assert model.metadata["copiaclaw_model_id"] == "deepseek-ai/DeepSeek-V4-Flash"
    assert model.metadata["copiaclaw_model_spec"] == "siliconflow-cn:deepseek-ai/DeepSeek-V4-Flash"


def test_load_chat_model_keeps_non_siliconflow_openai_streaming(monkeypatch):
    """验证非 siliconflow 的 OpenAI 兼容模型默认保持流式，且显式 disable_streaming=True 生效。"""
    monkeypatch.setattr(
        "copiaclaw.models.chat.model_cache.get_model_info",
        lambda spec: (
            _chat_model_info("openai-compatible", "namespace/chat-model")
            if spec == "openai-compatible:namespace/chat-model"
            else None
        ),
    )

    model = load_chat_model("openai-compatible:namespace/chat-model")
    explicit = load_chat_model("openai-compatible:namespace/chat-model", disable_streaming=True)

    assert model.disable_streaming is False
    assert explicit.disable_streaming is True


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_id", ["opencode", "opencode-go", "openai-compatible"])
async def test_opencode_session_headers_reach_stream_and_regular_requests(monkeypatch, provider_id):
    """真实 SDK 请求携带稳定会话头，其他供应商不受影响。"""
    monkeypatch.setattr(
        "copiaclaw.models.chat.model_cache.get_model_info",
        lambda _spec: _chat_model_info(provider_id, "test-model"),
    )
    requests_seen = []

    def respond(request):
        """捕获出站协议并返回确定性模型结果。"""
        requests_seen.append(request)
        body = json.loads(request.content)
        assert "session_id" not in body
        if body.get("stream"):
            event = {
                "id": "chatcmpl-test",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "test-model",
                "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}],
            }
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text=f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n",
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 0,
                "model": "test-model",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        for session_id in ["thread-a", "thread-a", "thread-b"]:
            model = load_chat_model(
                f"{provider_id}:test-model",
                session_id=session_id,
                http_async_client=client,
                default_headers={"X-Test": "preserved"},
            )
            assert (await model.ainvoke("hi")).text == "ok"
            assert "".join([chunk.text async for chunk in model.astream("hi")]) == "ok"

    assert len(requests_seen) == 6
    for request, session_id in zip(requests_seen, ["thread-a"] * 4 + ["thread-b"] * 2, strict=True):
        assert request.headers["X-Test"] == "preserved"
        if provider_id in {"opencode", "opencode-go"}:
            assert request.headers["x-opencode-session"] == session_id
            assert request.headers["user-agent"].startswith("copiaclaw/")
        else:
            assert "x-opencode-session" not in request.headers


def test_opencode_standalone_models_have_distinct_stable_sessions(monkeypatch):
    """无 Thread 的独立操作使用各模型实例自己的会话 ID。"""
    monkeypatch.setattr(
        "copiaclaw.models.chat.model_cache.get_model_info", lambda _spec: _chat_model_info("opencode-go", "test-model")
    )
    first = load_chat_model("opencode-go:test-model")
    second = load_chat_model("opencode-go:test-model")
    assert first.default_headers["x-opencode-session"]
    assert first.default_headers["x-opencode-session"] != second.default_headers["x-opencode-session"]


def test_load_chat_model_merges_request_body_overrides_into_extra_body(monkeypatch):
    """验证模型级 request_body_overrides 覆盖调用方 extra_body 与参数，并保留调用方独立字段。"""
    captured_body = {}

    monkeypatch.setattr(
        "copiaclaw.models.chat.model_cache.get_model_info",
        lambda spec: (
            _chat_model_info(
                "siliconflow-cn",
                "Qwen/Qwen3-8B",
                request_body_overrides={
                    "enable_thinking": False,
                    "reasoning_effort": "high",
                    "thinking_budget": 1024,
                },
            )
            if spec == "siliconflow-cn:Qwen/Qwen3-8B"
            else None
        ),
    )

    def capture_request(request: httpx.Request) -> httpx.Response:
        """记录出站请求 JSON 体并返回固定模型响应。"""
        captured_body.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 0,
                "model": "Qwen/Qwen3-8B",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    with httpx.Client(transport=httpx.MockTransport(capture_request)) as http_client:
        model = load_chat_model(
            "siliconflow-cn:Qwen/Qwen3-8B",
            reasoning_effort="low",
            temperature=0.1,
            extra_body={"thinking_budget": 256, "caller_only": True},
            http_client=http_client,
        )
        response = model.invoke("hello")

    assert response.text == "ok"
    assert captured_body["temperature"] == 0.1
    assert captured_body["caller_only"] is True
    assert captured_body["enable_thinking"] is False
    assert captured_body["reasoning_effort"] == "high"
    assert captured_body["thinking_budget"] == 1024


@pytest.mark.asyncio
async def test_langchain_chat_adapter_preserves_call_response_contract():
    """验证 LangChainChatAdapter.call 将消息转为 HumanMessage、拼接文本内容块并标记非完整响应。"""
    from langchain_core.messages import AIMessage

    captured = {}

    class FakeLangChainModel:
        """返回固定多文本块 AIMessage 的 LangChain 模型替身。"""
        async def ainvoke(self, messages):
            """记录输入消息并返回两段文本块 AIMessage。"""
            captured["messages"] = messages
            return AIMessage(content=[{"type": "text", "text": "he"}, {"type": "text", "text": "llo"}])

    adapter = LangChainChatAdapter(FakeLangChainModel(), model_name="test-model")

    response = await adapter.call([{"role": "user", "content": "Say hello"}], stream=False)

    assert response.content == "hello"
    assert response.is_full is False
    assert type(captured["messages"][0]).__name__ == "HumanMessage"


@pytest.mark.asyncio
async def test_embedding_connection_checks_configured_dimension(monkeypatch):
    """验证 embedding 连接测试在返回向量维度与配置一致时报告连接正常。"""
    model = OtherEmbedding(
        model="namespace/embedding-model",
        base_url="https://example.com/v1/embeddings",
        api_key="test-key",
        dimension=3,
    )

    async def fake_aencode(_messages):
        """返回固定 3 维向量的异步编码替身。"""
        return [[0.1, 0.2, 0.3]]

    monkeypatch.setattr(model, "aencode", fake_aencode)

    assert await model.test_connection() == (True, "连接正常")


@pytest.mark.asyncio
async def test_embedding_connection_reports_dimension_mismatch(monkeypatch):
    """验证向量维度与配置不一致时连接测试返回失败及维度差异说明。"""
    model = OtherEmbedding(
        model="namespace/embedding-model",
        base_url="https://example.com/v1/embeddings",
        api_key="test-key",
        dimension=4,
    )

    async def fake_aencode(_messages):
        """返回固定 3 维向量的异步编码替身。"""
        return [[0.1, 0.2, 0.3]]

    monkeypatch.setattr(model, "aencode", fake_aencode)

    assert await model.test_connection() == (False, "Embedding 维度不一致：配置 4，实际 3")


def test_embedding_sync_400_logs_warning(monkeypatch):
    """验证同步 embedding 400 错误不重试，记录含状态、模型、输入长度与远端错误内容的告警并抛出 ValueError。"""
    warnings = _capture_embed_warnings(monkeypatch)
    model = OtherEmbedding(
        model="namespace/embedding-model",
        base_url="https://example.com/v1/embeddings",
        api_key="test-key",
    )
    response = _requests_embedding_response(400, b'{"error":"bad embedding input"}')
    calls = []

    def fake_post(*_args, **_kwargs):
        """记录请求次数并返回 400 响应。"""
        calls.append(1)
        return response

    monkeypatch.setattr("copiaclaw.models.embed.requests.post", fake_post)

    with pytest.raises(ValueError, match="400 Client Error") as exc_info:
        model.encode(["hello", "test"])

    assert len(calls) == 1
    assert len(warnings) == 1
    warning = warnings[0]
    assert "400 Bad Request" in warning
    assert "model=namespace/embedding-model" in warning
    assert "input_count=2" in warning
    assert "input_lengths=[5, 4]" in warning
    assert "bad embedding input" not in warning
    assert "hello" not in str(exc_info.value)
    assert "hello" not in warning


def test_embedding_sync_429_retries_ten_times_before_success(monkeypatch):
    """验证同步 embedding 遇到 429 按指数退避（上限 10 秒）重试至多 10 次后成功，并记录每次重试告警。"""
    warnings = _capture_embed_warnings(monkeypatch)
    sleeps = []
    monkeypatch.setattr("copiaclaw.models.embed.time.sleep", sleeps.append)

    model = OtherEmbedding(
        model="namespace/embedding-model",
        base_url="https://example.com/v1/embeddings",
        api_key="test-key",
    )
    success = _requests_embedding_response(200, b'{"data":[{"embedding":[0.1,0.2]}]}')
    responses = [_requests_embedding_response(429) for _ in range(10)] + [success]

    monkeypatch.setattr("copiaclaw.models.embed.requests.post", lambda *_args, **_kwargs: responses.pop(0))

    assert model.encode(["hello"]) == [[0.1, 0.2]]
    assert len(sleeps) == 10
    assert sleeps == [1.0, 2.0, 4.0, 8.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0]
    assert len(warnings) == 10
    assert "status=429" in warnings[-1]
    assert "retry=10/10" in warnings[-1]


def test_embedding_sync_5xx_uses_short_retry_budget(monkeypatch):
    """验证同步 embedding 5xx 使用较短重试预算，耗尽后抛错并记录重试告警。"""
    warnings = _capture_embed_warnings(monkeypatch)
    sleeps = []
    calls = []
    monkeypatch.setattr("copiaclaw.models.embed.time.sleep", sleeps.append)

    model = OtherEmbedding(
        model="namespace/embedding-model",
        base_url="https://example.com/v1/embeddings",
        api_key="test-key",
    )

    def fake_post(*_args, **_kwargs):
        """记录请求次数并返回 503 响应。"""
        calls.append(1)
        return _requests_embedding_response(503)

    monkeypatch.setattr("copiaclaw.models.embed.requests.post", fake_post)

    with pytest.raises(ValueError, match="503 Server Error"):
        model.encode(["hello"])

    assert len(calls) == 3
    assert sleeps == [1.0, 2.0]
    assert len(warnings) == 2
    assert "retry=2/2" in warnings[-1]


@pytest.mark.asyncio
async def test_embedding_async_400_logs_warning(monkeypatch):
    """验证异步 embedding 400 错误不重试，记录同类告警并抛出 HTTPStatusError。"""
    warnings = _capture_embed_warnings(monkeypatch)
    model = OtherEmbedding(
        model="namespace/embedding-model",
        base_url="https://example.com/v1/embeddings",
        api_key="test-key",
    )

    class FakeAsyncClient:
        """模拟 httpx.AsyncClient 上下文并返回固定 400 响应的替身。"""
        async def __aenter__(self):
            """返回异步客户端自身。"""
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            """不抑制异常。"""
            return False

        async def post(self, url, **_kwargs):
            """构造并返回 400 响应。"""
            request = httpx.Request("POST", url)
            return httpx.Response(400, request=request, text='{"error":"bad embedding input"}')

    monkeypatch.setattr("copiaclaw.models.embed.httpx.AsyncClient", FakeAsyncClient)

    with pytest.raises(httpx.HTTPStatusError, match="400 Bad Request"):
        await model.aencode(["hello", "test"])

    assert len(warnings) == 1
    warning = warnings[0]
    assert "400 Bad Request" in warning
    assert "model=namespace/embedding-model" in warning
    assert "input_count=2" in warning
    assert "input_lengths=[5, 4]" in warning
    assert "bad embedding input" not in warning
    assert "hello" not in warning


@pytest.mark.asyncio
async def test_embedding_async_429_retries_ten_times_before_success(monkeypatch):
    """验证异步 embedding 429 按指数退避重试至多 10 次后成功并记录每次告警。"""
    warnings = _capture_embed_warnings(monkeypatch)
    sleeps = []

    async def fake_sleep(delay):
        """记录 asyncio.sleep 延迟而不实际等待。"""
        sleeps.append(delay)

    monkeypatch.setattr("copiaclaw.models.embed.asyncio.sleep", fake_sleep)

    model = OtherEmbedding(
        model="namespace/embedding-model",
        base_url="https://example.com/v1/embeddings",
        api_key="test-key",
    )
    success = _httpx_embedding_response(200, '{"data":[{"embedding":[0.1,0.2]}]}')
    responses = [_httpx_embedding_response(429) for _ in range(10)] + [success]

    class FakeAsyncClient:
        """模拟 httpx.AsyncClient 上下文并按序返回预置响应的替身。"""
        async def __aenter__(self):
            """返回异步客户端自身。"""
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            """不抑制异常。"""
            return False

        async def post(self, *_args, **_kwargs):
            """按序弹出并返回预置响应。"""
            return responses.pop(0)

    monkeypatch.setattr("copiaclaw.models.embed.httpx.AsyncClient", FakeAsyncClient)

    assert await model.aencode(["hello"]) == [[0.1, 0.2]]
    assert sleeps == [1.0, 2.0, 4.0, 8.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0]
    assert len(warnings) == 10
    assert "status=429" in warnings[-1]
    assert "retry=10/10" in warnings[-1]


def test_get_reranker_loads_model_from_cache(monkeypatch):
    """验证 rerank 选择器从缓存模型信息构造 OpenAIReranker 并保留模型 ID。"""
    monkeypatch.setattr(
        "copiaclaw.models.rerank.model_cache.get_model_info",
        lambda spec: _model_info("rerank") if spec == "test-provider:namespace/rerank-model" else None,
    )

    reranker = get_reranker("test-provider:namespace/rerank-model")

    assert isinstance(reranker, OpenAIReranker)
    assert reranker.model == "namespace/rerank-model"
