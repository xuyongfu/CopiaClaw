"""Agent backend 组装与文件系统工具约定。

定义每次 Agent Run 独享的 CompositeBackend 作用域（用 runtime scope、相对 workdir 与 uid
构造 ProvisionerSandboxBackend 并绑定 outputs artifacts 根），以及文件系统中间件对
大工具结果驱逐的例外工具与工具 allowlist。
"""

from __future__ import annotations

from dataclasses import dataclass

from deepagents.backends import CompositeBackend
from deepagents.middleware.filesystem import (
    TOOLS_EXCLUDED_FROM_EVICTION,
    FilesystemMiddleware,
    FsToolName,
)

from copiaclaw.agents.backends.paths import runtime_workdir_path
from copiaclaw.agents.skills.service import refresh_user_skill_projection_async

from .sandbox import ProvisionerSandboxBackend

# CopiaClaw 在 DeepAgents 内建排除集之上额外豁免知识库文档工具结果，
# 避免 read_file/offload 循环：该工具自带分页与引用语义。
_TOOL_RESULT_EVICTION_EXEMPT_TOOLS = frozenset(TOOLS_EXCLUDED_FROM_EVICTION) | {"open_kb_document"}

# 文件工具 allowlist：显式排除 destructive delete。CopiaClaw backend 未实现 delete，
# 且删除语义需要审批与审计设计，开放前不应让模型看到该工具。
_AGENT_FS_TOOLS: tuple[FsToolName, ...] = (
    "ls",
    "read_file",
    "write_file",
    "edit_file",
    "glob",
    "grep",
    "execute",
)


class CopiaClawFilesystemMiddleware(FilesystemMiddleware):
    """在大型工具输出进入模型上下文之前对其进行预算控制的文件系统中间件。"""

    def wrap_tool_call(self, request, handler):
        """同步包装工具调用：豁免工具和未配置驱逐阈值时透传结果，其余截断大结果。"""
        tool_result = handler(request)

        if request.tool_call["name"] in _TOOL_RESULT_EVICTION_EXEMPT_TOOLS:
            return tool_result
        if self._tool_token_limit_before_evict is None:
            return tool_result

        return self._intercept_large_tool_result(tool_result)

    async def awrap_tool_call(self, request, handler):
        """异步包装工具调用，行为与 `wrap_tool_call` 一致，等待 handler 并异步截断大结果。"""
        tool_result = await handler(request)

        if request.tool_call["name"] in _TOOL_RESULT_EVICTION_EXEMPT_TOOLS:
            return tool_result
        if self._tool_token_limit_before_evict is None:
            return tool_result

        return await self._aintercept_large_tool_result(tool_result)


@dataclass(frozen=True)
class _BackendScope:
    """一次 Agent Run 的 backend 隔离作用域。

    不可变数据类，保存 runtime_scope_id、相对 workdir 路径与 uid；用于派生虚拟
    workdir 路径并构造本 Run 独享的 CompositeBackend 实例。
    """

    runtime_scope_id: str
    workdir_relative_path: str
    uid: str

    @property
    def workdir_path(self) -> str:
        """把相对 workdir 路径映射为 sandbox runtime 虚拟绝对路径。"""
        return runtime_workdir_path(self.workdir_relative_path)

    @classmethod
    def from_sources(cls, *sources, error_context: str) -> _BackendScope:
        """从多个 context 源（映射或对象）中提取并校验作用域字段。

        按 sources 顺序取首个非空字符串：`thread_id` 与 `uid` 必填，`runtime_scope_id`
        缺省为 `thread_id`，`workdir_relative_path` 缺省为空字符串；缺失必填字段时抛
        `ValueError`，错误信息附带 `error_context`。
        """

        def string_value(key: str) -> str | None:
            """按顺序从各 source 取首个非空字符串字段，未找到返回 None。"""
            for source in sources:
                value = source.get(key) if isinstance(source, dict) else getattr(source, key, None)
                if isinstance(value, str) and value.strip():
                    return value.strip()
            return None

        thread_id = string_value("thread_id")
        if not thread_id:
            raise ValueError(f"thread_id is required in {error_context}")

        uid = string_value("uid")
        if not uid:
            raise ValueError(f"uid is required in {error_context}")

        runtime_scope_id = string_value("runtime_scope_id") or thread_id
        relative_path = string_value("workdir_relative_path") or ""
        return cls(
            runtime_scope_id=runtime_scope_id,
            workdir_relative_path=relative_path,
            uid=uid,
        )

    def create_backend(self) -> CompositeBackend:
        """构造本作用域的 CompositeBackend 实例。

        要求 `workdir_relative_path` 非空；默认路由指向 `ProvisionerSandboxBackend`，
        `artifacts_root` 固定为 workdir 下的 `outputs` 目录，与 middleware 的大结果/历史
        目录约定一致；缺少 workdir 时抛 `ValueError`。
        """
        if not self.workdir_relative_path:
            raise ValueError("workdir path is required in runtime context")
        # artifacts_root 指向 outputs 目录：Filesystem/Summarization middleware 由此
        # 派生 large_tool_results 与 conversation_history 前缀，与 CopiaClaw 契约一致。
        return CompositeBackend(
            default=ProvisionerSandboxBackend(
                thread_id=self.runtime_scope_id,
                uid=self.uid,
                workdir_path=self.workdir_relative_path,
                create_if_missing=True,
            ),
            routes={},
            artifacts_root=f"{self.workdir_path.rstrip('/')}/outputs",
        )


async def sync_agent_context_skills(context) -> None:
    """在 Agent Run 初始化时同步当前用户获授权的共享 Skill 投影。"""
    scope = _BackendScope.from_sources(context, error_context="runtime context")
    await refresh_user_skill_projection_async(scope.uid)


def create_agent_composite_backend(context) -> CompositeBackend:
    """按已准备的 Agent context 构造本 Run 独享的 CompositeBackend 实例。

    DeepAgents 0.7 移除了 backend factory：每次 graph 构造时基于 context 创建
    具体实例，并由 filesystem 与 summary middleware 共用同一实例，保持
    user/thread/file_thread 的隔离边界。
    """
    return _BackendScope.from_sources(context, error_context="agent context").create_backend()


def create_agent_filesystem_middleware(
    tool_token_limit_before_evict: int | None = None,
    *,
    backend: CompositeBackend,
    disabled_tools: frozenset[str] = frozenset(),
) -> FilesystemMiddleware:
    """构造文件系统中间件，在 ToolNode 注册前排除禁用工具。"""
    return CopiaClawFilesystemMiddleware(
        backend=backend,
        tool_token_limit_before_evict=tool_token_limit_before_evict,
        tools=[name for name in _AGENT_FS_TOOLS if name not in disabled_tools],
    )
