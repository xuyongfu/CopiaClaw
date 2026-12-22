"""真实模型调用下的 CopiaClaw 会话摘要中间件工具结果卸载测试。"""
from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Any

import pytest
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, get_buffer_string

from copiaclaw.models.chat import load_chat_model
from copiaclaw.agents.middlewares.summary import CopiaClawSummarizationMiddleware
from copiaclaw.models.providers.cache import ModelInfo
from copiaclaw.models.providers.builtin import BUILTIN_PROVIDERS
from copiaclaw.agents.backends.paths import workdir_runtime_paths

VIRTUAL_PATH_LARGE_TOOL_RESULTS, VIRTUAL_PATH_CONVERSATION_HISTORY = workdir_runtime_paths(
    "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111"
)

pytestmark = [
    pytest.mark.asyncio(loop_scope="session"),
    pytest.mark.integration,
    pytest.mark.slow,
    pytest.mark.skipif(
        os.getenv("RUN_MODEL_PROVIDER_CONNECTIVITY") != "1",
        reason="Set RUN_MODEL_PROVIDER_CONNECTIVITY=1 to call real provider model APIs.",
    ),
]


class _MemoryBackend:
    """记录写盘调用的最小内存 backend，替代真实文件系统支撑摘要中间件的工具结果卸载。"""
    def __init__(self) -> None:
        """初始化已写入 (path, content) 记录列表。"""
        self.writes: list[tuple[str, str]] = []

    def download_files(self, paths: list[str]) -> list[SimpleNamespace]:
        """返回所有请求路径不存在的错误结果，模拟首次读取缺失文件。"""
        return [SimpleNamespace(content=None, error="file_not_found") for _ in paths]

    def write(self, path: str, content: str) -> SimpleNamespace:
        """记录写入路径与完整内容并返回成功结果，用于断言卸载文件落盘。"""
        self.writes.append((path, content))
        return SimpleNamespace(error=None)

    def edit(self, path: str, old_string: str, new_string: str) -> SimpleNamespace:
        """记录编辑后的新内容并返回成功结果，模拟替换写入。"""
        self.writes.append((path, new_string))
        return SimpleNamespace(error=None)

    async def adownload_files(self, paths: list[str]) -> list[SimpleNamespace]:
        """download_files 的异步委托。"""
        return self.download_files(paths)

    async def awrite(self, path: str, content: str) -> SimpleNamespace:
        """write 的异步委托。"""
        return self.write(path, content)

    async def aedit(self, path: str, old_string: str, new_string: str) -> SimpleNamespace:
        """edit 的异步委托。"""
        return self.edit(path, old_string, new_string)


def _content_char_counter(messages, **_kwargs) -> int:
    """统计消息内容字符总数作为 token 计数替身，用于触发摘要阈值。"""
    total = 0
    for message in messages:
        if message is None:
            continue
        content = getattr(message, "content", "")
        if isinstance(content, list):
            total += sum(len(str(item)) for item in content)
        else:
            total += len(str(content))
    return total


def _load_provider_config() -> dict[str, Any]:
    """从内置 Provider 配置中选择 TEST_MODEL_PROVIDER_ID 指定条目，缺失则跳过测试。"""
    provider_id = os.getenv("TEST_MODEL_PROVIDER_ID", "siliconflow-cn")
    for provider in BUILTIN_PROVIDERS:
        if provider.get("provider_id") == provider_id:
            return provider
    pytest.skip(f"Builtin provider {provider_id} is not configured.")


def _select_enabled_chat_model(provider: dict[str, Any]) -> dict[str, Any]:
    """选择启用的 chat 模型（可用 TEST_PROVIDER_CHAT_MODEL 指定 id），不可用时跳过测试。"""
    preferred_model_id = os.getenv("TEST_PROVIDER_CHAT_MODEL")
    for model in provider.get("enabled_models") or []:
        if model.get("type") != "chat":
            continue
        if preferred_model_id and model.get("id") != preferred_model_id:
            continue
        return model
    if preferred_model_id:
        pytest.skip(f"{provider['provider_id']} does not expose {preferred_model_id} as chat.")
    pytest.skip(f"{provider['provider_id']} has no enabled chat model.")


async def test_compacted_messages_call_real_chat_model(monkeypatch: pytest.MonkeyPatch):
    """用真实 chat 模型验证中间件把超限 ToolMessage 卸载到虚拟路径并替换为保存标记，handler 收到的消息不含原始尾部、原消息未被就地修改，且真实模型返回非空文本。"""
    provider = _load_provider_config()
    model_config = _select_enabled_chat_model(provider)
    api_key_env = provider.get("api_key_env")
    api_key = os.getenv(api_key_env or "") if api_key_env else None
    if not api_key:
        pytest.skip(f"{provider['provider_id']} requires {api_key_env} for connectivity testing.")

    model_spec = f"{provider['provider_id']}:{model_config['id']}"
    info = ModelInfo(
        provider_id=provider["provider_id"],
        model_id=model_config["id"],
        model_type="chat",
        display_name=model_config.get("display_name") or model_config["id"],
        api_key=api_key,
        base_url=model_config.get("base_url_override") or provider["base_url"],
        provider_type=provider.get("provider_type") or "openai",
        extra=dict(provider.get("extra_json") or {}),
    )

    def get_model_info(current: str):
        """仅对目标 model_spec 返回构造的 ModelInfo，使模型加载解析到测试选定的 Provider 与参数。"""
        return info if current == model_spec else None

    monkeypatch.setattr("copiaclaw.models.chat.model_cache.get_model_info", get_model_info)

    model_params = (model_config.get("extra") or {}).get("parameters") or {}
    real_model = load_chat_model(model_spec, **model_params)
    backend = _MemoryBackend()
    large_result = "BEGIN\n" + ("raw tool result payload\n" * 200) + "END"
    messages = [
        HumanMessage(content="请读取工具结果后继续。"),
        AIMessage(content="", tool_calls=[{"id": "call-1", "name": "query_kb", "args": {}}]),
        ToolMessage(content=large_result, tool_call_id="call-1", name="query_kb"),
        HumanMessage(content="请只回答 OK。"),
    ]
    middleware = CopiaClawSummarizationMiddleware(
        model=real_model,
        backend=backend,
        trigger=("tokens", 2000),
        keep=("messages", 2),
        token_counter=_content_char_counter,
        trim_tokens_to_summarize=None,
    )
    middleware._history_path_prefix = VIRTUAL_PATH_CONVERSATION_HISTORY
    middleware._large_tool_results_prefix = VIRTUAL_PATH_LARGE_TOOL_RESULTS
    captured_messages: list | None = None

    async def handler(request: ModelRequest) -> ModelResponse:
        """捕获中间件传给模型的最终消息并调用真实模型，返回包装后的 ModelResponse。"""
        nonlocal captured_messages
        captured_messages = request.messages
        response = await request.model.ainvoke(request.messages)
        return ModelResponse(result=[response])

    request = ModelRequest(
        model=real_model,
        messages=messages,
        system_message=None,
        tools=[],
        runtime=SimpleNamespace(context={}, config={}),
        state={"messages": messages},
    )
    result = await middleware.awrap_model_call(request, handler)

    assert isinstance(result, ModelResponse)
    assert result.result[0].text.strip()
    assert captured_messages is not None
    formatted = get_buffer_string(captured_messages)
    assert "[Tool result saved]" in formatted
    assert "END" not in formatted
    assert messages[2].content == large_result
    assert any(
        path.startswith(VIRTUAL_PATH_LARGE_TOOL_RESULTS) and content == large_result for path, content in backend.writes
    )
