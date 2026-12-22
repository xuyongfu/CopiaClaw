"""Agent 基类与流式事件桥接。

`BaseAgent` 统一管理 LangGraph 编译图的生命周期与调用入口、按 context 组装运行配置、
将 astream_events 事件规整为前端可消费的流事件（含子智能体路由），并提供消息/状态
流式、恢复、单次调用、checkpoint 校验与历史读取。LangGraph checkpoint 仅使用
PostgreSQL checkpointer。
"""

from __future__ import annotations

import asyncio
from abc import abstractmethod
from contextlib import aclosing, suppress
from typing import Any

from langchain_core.messages import ToolMessage
from langgraph.graph.state import CompiledStateGraph
from langgraph.stream.transformers import CustomTransformer
from langgraph.types import Command

from copiaclaw.agents.context import DEFAULT_MAX_EXECUTION_STEPS, BaseContext, resolve_agent_resource_options
from copiaclaw.storage.postgres.manager import pg_manager
from copiaclaw.utils import logger
from copiaclaw.utils.hash_utils import subagent_child_thread_id
from copiaclaw.utils.thread_utils import extract_thread_id as _metadata_thread_id


def _json_safe(value: Any) -> Any:
    """递归把任意值转换为 JSON 可序列化结构：字典键转字符串、模型对象取 `model_dump`、其余回退为 `str`。"""
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(child) for key, child in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(child) for child in value]
    if hasattr(value, "model_dump"):
        return _json_safe(value.model_dump())
    return str(value)


def _normalize_tool_event_data(data: Any) -> Any:
    """规整 tools 流事件：write_todos / task 等返回 Command 的工具，其 tool-finished
    output 是 Command 对象，_json_safe 只能退化成 repr 字符串，前端无法关联结果。
    这里从 Command.update["messages"] 取出真正的 ToolMessage，使其与普通工具一致。"""
    if not isinstance(data, dict) or data.get("event") != "tool-finished":
        return data
    output = data.get("output")
    if not isinstance(output, Command):
        return data
    update = output.update if isinstance(output.update, dict) else {}
    messages = update.get("messages")
    if not isinstance(messages, list):
        return data
    tool_call_id = data.get("tool_call_id")
    tool_message = next(
        (m for m in messages if isinstance(m, ToolMessage) and m.tool_call_id == tool_call_id),
        next((m for m in messages if isinstance(m, ToolMessage)), None),
    )
    if tool_message is None:
        return data
    return {**data, "output": tool_message}


def _subagent_route_for_namespace(
    routes: dict[tuple[str, ...], dict[str, str]], namespace: list[str]
) -> dict[str, str] | None:
    """按最长已注册 namespace 前缀匹配子智能体路由，未匹配返回 None。"""
    ns = tuple(namespace)
    for path, route in sorted(routes.items(), key=lambda item: len(item[0]), reverse=True):
        if ns[: len(path)] == path:
            return route
    return None


async def _collect_subagent_routes(run, parent_thread_id: str, routes: dict[tuple[str, ...], dict[str, str]]) -> None:
    """后台消费 `run.subagents` 流，记录各子智能体 namespace 路由并就地填充 `routes`。

    路由包含子线程 ID、父线程 ID、subagent slug 与触发 tool_call_id；子线程 ID 优先取
    metadata/state，缺失时按父线程、slug 和 tool_call_id 稳定派生。除取消外异常仅记录
    debug 日志；调用方需在流结束后取消该任务。
    """
    subagents = getattr(run, "subagents", None)
    if subagents is None:
        return

    try:
        async for subagent in subagents:
            path = tuple(getattr(subagent, "path", ()) or ())
            subagent_slug = getattr(subagent, "name", None) or getattr(subagent, "graph_name", None)
            cause = getattr(subagent, "cause", None)
            tool_call_id = (
                cause.get("tool_call_id") if isinstance(cause, dict) else getattr(subagent, "trigger_call_id", None)
            )
            state = getattr(subagent, "state", None)
            metadata = getattr(subagent, "metadata", None)
            thread_id = _metadata_thread_id(metadata) or _metadata_thread_id(state)
            if not thread_id and isinstance(subagent_slug, str) and isinstance(tool_call_id, str) and tool_call_id:
                thread_id = subagent_child_thread_id(parent_thread_id, subagent_slug, tool_call_id)
            if path and isinstance(subagent_slug, str) and isinstance(tool_call_id, str) and tool_call_id and thread_id:
                routes[path] = {
                    "thread_id": thread_id,
                    "parent_thread_id": parent_thread_id,
                    "subagent_slug": subagent_slug,
                    "tool_call_id": tool_call_id,
                }
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.debug(f"collect subagent stream routes failed: {exc}")


def _recursion_limit_from_context(context: BaseContext, default: int) -> int:
    """读取 context.max_execution_steps 作为递归上限；非正整数或缺失时使用 default。"""
    value = getattr(context, "max_execution_steps", default)
    return int(value) if isinstance(value, int) and value > 0 else default


class BaseAgent:
    """
    定义一个基础 Agent 供 各类 graph 继承
    """

    name = "base_agent"
    description = "base_agent"
    capabilities: list[str] = []  # 智能体能力列表，如 ["file_upload", "web_search"] 等
    context_schema: type[BaseContext] = BaseContext  # 智能体上下文 schema

    def __init__(self, **kwargs):
        """初始化 Agent 实例，图实例缓存 `graph` 延迟到 `get_graph` 构建；kwargs 当前忽略。"""
        self.graph = None  # 将由 get_graph 覆盖

    @property
    def module_name(self) -> str:
        """获取智能体类所在模块的名称。"""
        return self.__class__.__module__.split(".")[-2]

    @property
    def id(self) -> str:
        """获取智能体类的名称。"""
        return self.__class__.__name__

    async def get_info(
        self,
        include_configurable_items: bool = True,
        user_role: str | None = None,
        db=None,
        user=None,
    ):
        """返回供前端展示与配置的 Agent 信息字典。

        metadata 来自类属性；当 include_configurable_items 为真时，按 user_role 获取
        context_schema 的可配置项，并在同时提供 db 与 user 时解析资源类字段（tools、
        knowledges、mcps、skills、subagents）的可选项注入 `options`。不修改实例状态。
        """
        # metadata 固定在代码中，由各 Agent 的类属性提供
        metadata = self.load_metadata()
        configurable_items = {}
        if include_configurable_items:
            configurable_items = self.context_schema.get_configurable_items(user_role=user_role)
            if db is not None and user is not None:
                resource_fields = {
                    item["kind"]
                    for item in configurable_items.values()
                    if item.get("kind") in {"tools", "knowledges", "mcps", "skills", "subagents"}
                }
                resource_options = await resolve_agent_resource_options(resource_fields, db=db, user=user)
                for item in configurable_items.values():
                    if item.get("kind") in resource_options:
                        item["options"] = resource_options[item["kind"]]

        # 合并 metadata 与类属性，metadata 优先
        return {
            "id": self.id,
            "name": getattr(self, "name", "Unknown"),
            "description": getattr(self, "description", "Unknown"),
            "metadata": metadata,
            "configurable_items": configurable_items,
            "capabilities": getattr(self, "capabilities", []),  # 智能体能力列表
        }

    async def get_config(self):
        """返回 context_schema 的默认配置实例（对应 `get_config` 接口，当前无额外逻辑）。"""
        return self.context_schema()

    async def stream_values(self, messages: list[str], input_context=None, **kwargs):
        """异步生成器：以 values 模式运行图，逐个 yield 每次状态更新中的 messages 列表。

        用 input_context 覆盖 context 字段，并构造含 thread_id/uid、递归上限及可选
        callbacks/metadata/tags 的 LangGraph 配置；kwargs 只读取这三个键。
        """
        context = self.context_schema()
        context.update_from_dict(input_context or {})
        graph = await self.get_graph(context=context)
        input_config = {
            "configurable": {"thread_id": context.thread_id, "uid": context.uid},
            "recursion_limit": _recursion_limit_from_context(context, DEFAULT_MAX_EXECUTION_STEPS),
        }
        if callbacks := kwargs.get("callbacks"):
            input_config["callbacks"] = list(callbacks)
        if metadata := kwargs.get("metadata"):
            input_config["metadata"] = dict(metadata)
        if tags := kwargs.get("tags"):
            input_config["tags"] = list(tags)
        async for event in graph.astream(
            {"messages": messages},
            stream_mode="values",
            context=context,
            config=input_config,
        ):
            yield event["messages"]

    async def stream_messages(self, messages: list[str], input_context=None, **kwargs):
        """异步生成器：以 messages 模式流式运行图，yield `(msg, metadata)`。

        用 input_context 覆盖 context 字段，并构造含 thread_id/uid、递归上限及可选
        callbacks/metadata/tags 的 LangGraph 配置；kwargs 只读取这三个键。
        """
        context = self.context_schema()
        context.update_from_dict(input_context or {})
        graph = await self.get_graph(context=context)
        logger.debug(f"stream_messages: {context=}")

        # 构建配置：LangGraph 会自动从 checkpointer 恢复 state
        input_config = {
            "configurable": {"thread_id": context.thread_id, "uid": context.uid},
            "recursion_limit": _recursion_limit_from_context(context, DEFAULT_MAX_EXECUTION_STEPS),
        }

        # 集成 langfuse metadata 与 callbacks
        if callbacks := kwargs.get("callbacks"):
            input_config["callbacks"] = list(callbacks)
        if metadata := kwargs.get("metadata"):
            input_config["metadata"] = dict(metadata)
        if tags := kwargs.get("tags"):
            input_config["tags"] = list(tags)

        async for msg, metadata in graph.astream(
            {"messages": messages},
            stream_mode="messages",
            context=context,
            config=input_config,
        ):
            yield msg, metadata

    async def _stream_input_with_state(self, graph_input, input_context=None, **kwargs):
        """以 astream_events(v3) 运行图并 yield 规整后的事件元组。

        在流建立后先 await 可选的 `on_prepared` 回调，再启动子智能体路由收集任务。yield 形式：
        `("messages", (msg, metadata))`（附 namespace、stream_event 与子智能体路由/thread_id）、
        `("values", data)`（仅根 namespace）、`("custom", data)`、
        `("stream_event", payload)`（tasks/tools/lifecycle 事件，data 经 JSON 安全转换并在
        tool-finished 时把 Command 规整为 ToolMessage）。流耗尽后额外 yield
        `("checkpoint", graph.aget_state(config))`；finally 中取消并等待路由收集任务。
        """
        context = self.context_schema()
        context.update_from_dict(input_context or {})
        graph = await self.get_graph(context=context)
        logger.debug(f"stream_with_state: {context=}")

        input_config = {
            "configurable": {"thread_id": context.thread_id, "uid": context.uid},
            "recursion_limit": _recursion_limit_from_context(context, DEFAULT_MAX_EXECUTION_STEPS),
        }

        if callbacks := kwargs.get("callbacks"):
            input_config["callbacks"] = list(callbacks)
        if metadata := kwargs.get("metadata"):
            input_config["metadata"] = dict(metadata)
        if tags := kwargs.get("tags"):
            input_config["tags"] = list(tags)

        async with await graph.astream_events(
            graph_input,
            context=context,
            config=input_config,
            version="v3",
            transformers=[CustomTransformer],
        ) as run:
            if on_prepared := kwargs.get("on_prepared"):
                await on_prepared()
            subagent_routes: dict[tuple[str, ...], dict[str, str]] = {}
            route_task = asyncio.create_task(_collect_subagent_routes(run, context.thread_id, subagent_routes))
            try:
                async for event in run:
                    params = event.get("params") or {}
                    namespace = list(params.get("namespace") or [])
                    method = event.get("method")
                    data = params.get("data")
                    sequence = event.get("seq")
                    timestamp = params.get("timestamp")
                    subagent_route = _subagent_route_for_namespace(subagent_routes, namespace)

                    if method == "custom":
                        yield "custom", data
                        continue
                    if method == "messages":
                        msg, metadata = data
                        metadata = dict(metadata or {})
                        actual_thread_id = (subagent_route or {}).get("thread_id") or _metadata_thread_id(metadata)
                        metadata["namespace"] = namespace
                        metadata["stream_event"] = {
                            "method": method,
                            "namespace": namespace,
                            "seq": sequence,
                            "timestamp": timestamp,
                        }
                        if subagent_route:
                            metadata.update(subagent_route)
                        if actual_thread_id:
                            metadata["thread_id"] = actual_thread_id
                        yield "messages", (msg, metadata)
                    elif method == "values" and not namespace:
                        yield "values", data
                    elif method in {"tasks", "tools", "lifecycle"}:
                        if method == "tools":
                            data = _normalize_tool_event_data(data)
                        event_payload = {
                            "method": method,
                            "namespace": namespace,
                            "seq": sequence,
                            "timestamp": timestamp,
                            "data": _json_safe(data),
                        }
                        actual_thread_id = (subagent_route or {}).get("thread_id") or _metadata_thread_id(params)
                        if subagent_route:
                            event_payload.update(subagent_route)
                        if actual_thread_id:
                            event_payload["thread_id"] = actual_thread_id
                        yield "stream_event", event_payload
            finally:
                route_task.cancel()
                with suppress(asyncio.CancelledError):
                    await route_task

        # 流已耗尽、checkpoint 写入已完成；收尾消费者共享本次图的持久状态。
        yield "checkpoint", await graph.aget_state(input_config)

    async def stream_messages_with_state(self, messages: list[str], input_context=None, **kwargs):
        """异步生成器：以 `{"messages": messages}` 为输入转发 `_stream_input_with_state` 的全部事件。"""
        graph_input = {"messages": messages}
        async with aclosing(self._stream_input_with_state(graph_input, input_context, **kwargs)) as stream:
            async for event in stream:
                yield event

    async def stream_resume_with_state(self, resume_input, input_context=None, **kwargs):
        """异步生成器：以恢复输入（如 `Command` resume）转发 `_stream_input_with_state` 的全部事件。"""
        async with aclosing(self._stream_input_with_state(resume_input, input_context, **kwargs)) as stream:
            async for event in stream:
                yield event

    async def invoke_messages(self, messages: list[str], input_context=None, **kwargs):
        """以单次 `ainvoke` 运行图并返回最终状态；配置与流式入口一致，支持可选 callbacks/metadata/tags。"""
        context = self.context_schema()
        context.update_from_dict(input_context or {})
        graph = await self.get_graph(context=context)
        logger.debug(f"invoke_messages: {context}")

        # 构建配置
        input_config = {
            "configurable": {"thread_id": context.thread_id, "uid": context.uid},
            "recursion_limit": _recursion_limit_from_context(context, DEFAULT_MAX_EXECUTION_STEPS),
        }

        # 集成 langfuse metadata 与 callbacks
        if callbacks := kwargs.get("callbacks"):
            input_config["callbacks"] = list(callbacks)
        if metadata := kwargs.get("metadata"):
            input_config["metadata"] = dict(metadata)
        if tags := kwargs.get("tags"):
            input_config["tags"] = list(tags)

        msg = await graph.ainvoke(
            {"messages": messages},
            context=context,
            config=input_config,
        )
        return msg

    async def check_checkpointer(self):
        """构建图并检查其是否配置了非空 checkpointer，返回布尔值。"""
        app = await self.get_graph()
        if not hasattr(app, "checkpointer") or app.checkpointer is None:
            return False
        return True

    async def get_history(self, uid, thread_id) -> list[dict]:
        """获取历史消息"""
        try:
            app = await self.get_graph()

            if not await self.check_checkpointer():
                return []

            config = {"configurable": {"thread_id": thread_id, "uid": uid}}
            state = await app.aget_state(config)

            result = []
            if state:
                messages = state.values.get("messages", [])
                for msg in messages:
                    if hasattr(msg, "model_dump"):
                        msg_dict = msg.model_dump()  # 转换成字典
                    else:
                        msg_dict = dict(msg) if hasattr(msg, "__dict__") else {"content": str(msg)}
                    result.append(msg_dict)

            return result

        except Exception as e:
            logger.error(f"获取智能体 {self.name} 历史消息出错: {e}")
            return []

    def reload_graph(self):
        """重置 graph 缓存，强制下次调用 get_graph 时重新构建"""
        self.graph = None
        logger.info(f"{self.name} graph 缓存已清空，将在下次调用时重新构建")

    @abstractmethod
    async def get_graph(self, **kwargs) -> CompiledStateGraph:
        """
        获取并编译对话图实例。
        必须确保在编译时设置 checkpointer，否则将无法获取历史记录。
        例如: graph = workflow.compile(checkpointer=checkpointer)
        """
        pass

    async def _get_checkpointer(self):
        """每次构图独享 saver，避免全局 Agent 缓存把不同用户的 I/O 串行化。"""
        return pg_manager.get_langgraph_checkpointer()

    def load_metadata(self) -> dict:
        """从智能体类属性加载 metadata。"""
        metadata = getattr(self, "metadata", {})
        if isinstance(metadata, dict):
            return metadata
        logger.warning(f"Agent {self.module_name} metadata is not a dict, fallback to empty metadata")
        return {}
