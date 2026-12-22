"""Agent backend 公共导出入口。

聚合 CompositeBackend 工厂、文件系统中间件、知识库可见性解析与 Sandbox backend/provider。
"""

from deepagents.backends import CompositeBackend, StateBackend

from .composite import (
    create_agent_composite_backend,
    create_agent_filesystem_middleware,
    sync_agent_context_skills,
)
from .knowledge_base_backend import resolve_visible_knowledge_bases_for_context
from .sandbox import (
    ProvisionerSandboxBackend,
    ProvisionerSandboxProvider,
    SandboxConnection,
    get_sandbox_provider,
    init_sandbox_provider,
    sandbox_id_for_thread,
    shutdown_sandbox_provider,
)

__all__ = [
    "CompositeBackend",
    "StateBackend",
    "create_agent_composite_backend",
    "create_agent_filesystem_middleware",
    "sync_agent_context_skills",
    "ProvisionerSandboxBackend",
    "ProvisionerSandboxProvider",
    "SandboxConnection",
    "get_sandbox_provider",
    "init_sandbox_provider",
    "shutdown_sandbox_provider",
    "resolve_visible_knowledge_bases_for_context",
    "sandbox_id_for_thread",
]
