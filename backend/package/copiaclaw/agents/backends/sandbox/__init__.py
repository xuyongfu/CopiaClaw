"""Sandbox backend 公共导出入口。

导出基于 provisioner 的 Sandbox backend/provider、连接结构与全局 provider 生命周期接口。
"""

from .backend import ProvisionerSandboxBackend
from .provider import (
    ProvisionerSandboxProvider,
    SandboxConnection,
    get_sandbox_provider,
    init_sandbox_provider,
    sandbox_id_for_thread,
    shutdown_sandbox_provider,
)

__all__ = [
    "ProvisionerSandboxBackend",
    "ProvisionerSandboxProvider",
    "SandboxConnection",
    "get_sandbox_provider",
    "init_sandbox_provider",
    "sandbox_id_for_thread",
    "shutdown_sandbox_provider",
]
