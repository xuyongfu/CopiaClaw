"""模型输入兼容中间件测试：覆盖 OpenAI 工具图片兼容桥接、非 OpenAI 透传、图片不支持错误到 OCR 回退转换及无关/畸形图片错误不误判。"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI

from copiaclaw.agents.middlewares.model_input import ImageInputCompatibilityMiddleware


def _request(model, messages) -> ModelRequest:
    """构造携带指定模型与消息的 ModelRequest。"""
    return ModelRequest(model=model, messages=messages)


def _openai_model() -> ChatOpenAI:
    """构造指向测试地址的 ChatOpenAI 实例用于 OpenAI 兼容判断。"""
    return ChatOpenAI(model="test-model", api_key="test-key", base_url="https://example.com/v1")


def _read_file_image_message(path: str = "/home/gem/user-data/uploads/image.png") -> ToolMessage:
    """构造带图片块与 read_file 路径元数据的 ToolMessage。"""
    return ToolMessage(
        content_blocks=[{"type": "image", "base64": "abc", "mime_type": "image/png"}],
        tool_call_id="call_image",
        additional_kwargs={"read_file_path": path, "read_file_media_type": "image/png"},
    )


def test_bridges_openai_tool_images_after_parallel_tool_results_without_mutating_state() -> None:
    """OpenAI 模型下并行工具结果中的图片被移到后续人类消息中桥接，原消息不被就地修改且工具调用顺序保持不变。"""
    middleware = ImageInputCompatibilityMiddleware()
    original_messages = [
        HumanMessage("读图并列目录"),
        ToolMessage(
            content_blocks=[{"type": "image", "base64": "abc", "mime_type": "image/png"}],
            name="read_file",
            tool_call_id="call_image",
        ),
        ToolMessage(content="['a.png']", name="ls", tool_call_id="call_ls"),
    ]
    seen = {}

    def handler(request):
        """记录中间件传入的消息并返回模型响应。"""
        seen["messages"] = request.messages
        return ModelResponse(result=[AIMessage(content="ok")])

    middleware.wrap_model_call(_request(_openai_model(), original_messages), handler)

    messages = seen["messages"]
    assert original_messages[1].content_blocks[0]["type"] == "image"
    assert [message.type for message in messages] == ["human", "tool", "tool", "human"]
    assert messages[1].tool_call_id == "call_image"
    assert isinstance(messages[1].content, str)
    assert messages[2].tool_call_id == "call_ls"
    assert messages[3].content_blocks[1] == {
        "type": "image",
        "base64": "abc",
        "mime_type": "image/png",
    }


def test_keeps_non_openai_tool_images_unchanged() -> None:
    """非 OpenAI 模型消息原样透传，不做工具图片桥接。"""
    middleware = ImageInputCompatibilityMiddleware()
    messages = [
        ToolMessage(
            content_blocks=[{"type": "image", "base64": "abc", "mime_type": "image/png"}],
            tool_call_id="call_image",
        )
    ]
    seen = {}

    def handler(request):
        """记录收到的消息并返回模型响应。"""
        seen["messages"] = request.messages
        return ModelResponse(result=[AIMessage(content="ok")])

    middleware.wrap_model_call(_request(SimpleNamespace(), messages), handler)

    assert seen["messages"] is messages


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error_message", "status_code"),
    [
        ("This model does not support image input", 400),
        ("No endpoints found that support image input", 404),
        (
            "Error code: 400 - {'code': 20041, 'message': "
            "'The model is not a VLM (Vision Language Model). Please use text-only prompts.'}",
            400,
        ),
    ],
)
async def test_translates_provider_image_rejection_to_ocr_fallback(error_message: str, status_code: int) -> None:
    """提供方以图片输入不支持错误拒绝时转换为调用 ocr_parse_file 工具的回退响应。"""
    middleware = ImageInputCompatibilityMiddleware()
    request = _request(
        SimpleNamespace(),
        [_read_file_image_message()],
    )
    calls = 0

    async def handler(_request):
        """抛出带状态码的提供方模型错误。"""
        nonlocal calls
        calls += 1
        error = RuntimeError(error_message)
        error.status_code = status_code
        raise error

    response = await middleware.awrap_model_call(request, handler)

    assert calls == 1
    assert [tool.name for tool in middleware.tools] == ["ocr_parse_file"]
    assert response.result[0].content == "当前模型不支持图片输入，正在改用 OCR 工具提取图片文字。"
    assert response.result[0].tool_calls[0]["name"] == "ocr_parse_file"
    assert response.result[0].tool_calls[0]["args"] == {"file_path": "/home/gem/user-data/uploads/image.png"}


@pytest.mark.asyncio
async def test_does_not_mask_unrelated_provider_errors_when_image_is_present() -> None:
    """消息含图片但错误与图片输入无关时原样抛出，不误判为需要 OCR 回退。"""
    middleware = ImageInputCompatibilityMiddleware()
    request = _request(
        SimpleNamespace(),
        [HumanMessage(content=[{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}])],
    )

    async def handler(_request):
        """抛出与图片无关的 400 工具 schema 错误。"""
        error = RuntimeError("invalid tool schema")
        error.status_code = 400
        raise error

    with pytest.raises(RuntimeError, match="invalid tool schema"):
        await middleware.awrap_model_call(request, handler)


@pytest.mark.asyncio
async def test_translates_openrouter_missing_vision_endpoint() -> None:
    """OpenRouter 缺少支持图片端点错误被识别并转换为 OCR 回退。"""
    middleware = ImageInputCompatibilityMiddleware()
    request = _request(
        SimpleNamespace(),
        [_read_file_image_message()],
    )

    async def handler(_request):
        """抛出 404 缺少视觉端点错误。"""
        error = RuntimeError("No endpoints found that support image input")
        error.status_code = 404
        raise error

    response = await middleware.awrap_model_call(request, handler)

    assert response.result[0].tool_calls[0]["name"] == "ocr_parse_file"


def test_omits_historical_tool_image_after_ocr_fallback() -> None:
    """OCR 回退已请求后，历史工具图片在后续模型调用中被替换为文本提示，避免再次触发图片输入错误。"""
    middleware = ImageInputCompatibilityMiddleware()
    path = "/home/gem/user-data/uploads/image.png"
    messages = [
        _read_file_image_message(path),
        AIMessage(
            content="正在改用 OCR。",
            tool_calls=[
                {
                    "name": "ocr_parse_file",
                    "args": {"file_path": path},
                    "id": "call_ocr",
                }
            ],
        ),
        ToolMessage(content="OCR result", tool_call_id="call_ocr"),
    ]
    seen = {}

    def handler(request):
        """记录桥接后的消息并返回模型响应。"""
        seen["messages"] = request.messages
        return ModelResponse(result=[AIMessage(content="ok")])

    middleware.wrap_model_call(_request(_openai_model(), messages), handler)

    assert [message.type for message in seen["messages"]] == ["tool", "ai", "tool"]
    assert "OCR fallback was requested" in seen["messages"][0].content


@pytest.mark.asyncio
async def test_does_not_report_malformed_image_as_unsupported_model() -> None:
    """图片 URL 畸形错误不被当作模型不支持图片，原样抛出。"""
    middleware = ImageInputCompatibilityMiddleware()
    request = _request(
        SimpleNamespace(),
        [HumanMessage(content=[{"type": "image_url", "image_url": {"url": "broken"}}])],
    )

    async def handler(_request):
        """抛出 400 非法 image_url 错误。"""
        error = RuntimeError("image_url provided is not a valid image")
        error.status_code = 400
        raise error

    with pytest.raises(RuntimeError, match="not a valid image"):
        await middleware.awrap_model_call(request, handler)
