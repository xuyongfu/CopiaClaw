"""ChatBot 内置 Agent 的图构建入口。

组装运行时上下文准备、Skill 投影同步、本 Run 独享 backend、中间件栈、模型与工具，
并使用 PostgreSQL checkpointer 编译 LangChain Agent 图。
"""

from deepagents.middleware.patch_tool_calls import PatchToolCallsMiddleware
from langchain.agents import create_agent
from langchain.agents.middleware import ModelRetryMiddleware, TodoListMiddleware

from copiaclaw.agents import BaseAgent
from copiaclaw.agents.backends import (
    create_agent_composite_backend,
    create_agent_filesystem_middleware,
    sync_agent_context_skills,
)
from copiaclaw.agents.backends.paths import runtime_workdir_path
from copiaclaw.agents.context import (
    DEFAULT_TOOL_RESULT_EVICTION_K_TOKENS,
    prepare_agent_runtime_context,
)
from copiaclaw.agents.middlewares import (
    ImageInputCompatibilityMiddleware,
    SteerMiddleware,
    TokenUsageMiddleware,
    create_memory_middleware,
    create_summary_middleware_from_context,
)
from copiaclaw.agents.middlewares.skills import SkillsMiddleware
from copiaclaw.agents.middlewares.subagent_task import create_subagent_task_middleware
from copiaclaw.agents.tool_approval import create_tool_approval_middleware, normalize_tool_approval_mode
from copiaclaw.agents.toolkits.service import resolve_configured_runtime_tools
from copiaclaw.models.chat import load_chat_model, resolve_chat_model_spec

from .context import ChatBotContext
from .prompt import TODO_MID_PROMPT, build_prompt_with_context
from .state import ChatBotState


async def _build_middlewares(context, backend):
    """构建中间件列表"""
    middlewares = [
        SteerMiddleware(),
        create_agent_filesystem_middleware(
            getattr(context, "tool_token_limit", DEFAULT_TOOL_RESULT_EVICTION_K_TOKENS) * 1024,
            backend=backend,
        ),
        SkillsMiddleware(),
    ]
    memory_middleware = await create_memory_middleware(context)
    if memory_middleware:
        middlewares.append(memory_middleware)
    subagent_middleware = await create_subagent_task_middleware(context)
    if subagent_middleware:
        middlewares.append(subagent_middleware)
    middlewares.extend(
        [
            create_summary_middleware_from_context(context, backend=backend),
            TodoListMiddleware(system_prompt=TODO_MID_PROMPT),
            PatchToolCallsMiddleware(),
            ModelRetryMiddleware(max_retries=getattr(context, "model_retry_times", 2)),
            ImageInputCompatibilityMiddleware(),
            TokenUsageMiddleware(),
        ]
    )
    approval_middleware = create_tool_approval_middleware(
        normalize_tool_approval_mode(getattr(context, "tool_approval_mode", "default")),
        current_project_path=runtime_workdir_path(context.workdir_relative_path),
    )
    if approval_middleware:
        middlewares.append(approval_middleware)
    return middlewares


class ChatbotAgent(BaseAgent):
    """内置对话 Agent“智能助手”。

    支持文件上传、文件与上下文压缩能力；每次 `get_graph` 基于给定 context 重新准备
    运行时资源并构建独立图实例，不复用 backend。
    """

    name = "智能助手"
    description = "基础的对话机器人，可以回答问题，可在配置中启用需要的工具。"
    capabilities = ["file_upload", "files", "context_compression"]
    context_schema = ChatBotContext

    def __init__(self, **kwargs):
        """委托 BaseAgent 初始化，graph 缓存由基类延迟构建。"""
        super().__init__(**kwargs)

    async def get_graph(self, context=None, **kwargs):
        """基于 context 构造并返回已编译的对话图。

        未传入 context 时使用默认 ChatBotContext；先准备运行时上下文（解析资源配置等）
        并同步当前用户 Skill 投影，再创建本 Run 独享 CompositeBackend、解析模型与运行时
        工具、组合系统提示与中间件，最后以 ChatBotState 和新的 PostgreSQL checkpointer
        编译图。
        """
        context = await prepare_agent_runtime_context(
            context or self.context_schema(),
            context_schema=self.context_schema,
        )
        await sync_agent_context_skills(context)

        # DeepAgents 0.7 移除 backend factory：每次 graph 构造创建本 Run 独享的
        # CompositeBackend，filesystem 与 summary middleware 共用同一实例。
        backend = create_agent_composite_backend(context)
        model_spec = resolve_chat_model_spec(context.model)
        graph = create_agent(
            model=load_chat_model(fully_specified_name=model_spec, session_id=context.thread_id),
            tools=await resolve_configured_runtime_tools(context),
            system_prompt=build_prompt_with_context(context),
            middleware=await _build_middlewares(context, backend),
            state_schema=ChatBotState,
            checkpointer=await self._get_checkpointer(),
        )
        return graph


def main():
    """脚本入口占位，当前不执行任何操作。"""
    pass


if __name__ == "__main__":
    main()
    # asyncio.run(main())
