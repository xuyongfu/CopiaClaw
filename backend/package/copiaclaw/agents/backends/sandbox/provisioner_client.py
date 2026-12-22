"""Sandbox provisioner HTTP 客户端。

封装对 provisioner 服务的健康检查与 Sandbox 创建/发现/touch/删除请求；使用 Bearer
token 鉴权，并将非预期 HTTP 状态映射为 RuntimeError。create 为同步长操作，因此仅其
响应读取不设超时。
"""

from __future__ import annotations

from dataclasses import dataclass

import httpx


@dataclass(slots=True)
class SandboxRecord:
    """provisioner 返回的 Sandbox 记录。

    包含连接所需的 sandbox_id 与 sandbox_url，以及可选的 status、generation 和 workdir_path。
    """

    sandbox_id: str
    sandbox_url: str
    status: str | None = None
    generation: str | None = None
    workdir_path: str | None = None


class ProvisionerClient:
    """Sandbox provisioner 的同步 HTTP 客户端。

    保存服务地址、鉴权头和按操作区分的超时配置，不持有业务状态；各方法在非预期状态码时
    抛出 RuntimeError（discover/touch 的 404 与 delete 的 404 按各自语义处理）。
    """

    def __init__(
        self,
        base_url: str,
        *,
        token: str,
        timeout_seconds: int = 20,
        delete_timeout_seconds: int = 120,
    ):
        """初始化客户端配置：规范化 base_url、构造普通/create/delete 超时与 Bearer 鉴权头。"""
        self._base_url = base_url.rstrip("/")
        self._timeout = httpx.Timeout(timeout_seconds)
        # create 是同步长操作，镜像拉取和 Sandbox 健康等待由 provisioner
        # 拥有；仅取消响应读取上限，连接、写入和连接池仍快速失败。
        self._create_timeout = httpx.Timeout(timeout_seconds, read=None)
        self._delete_timeout = httpx.Timeout(delete_timeout_seconds)
        self._headers = {"Authorization": f"Bearer {token}"}

    def _request(self, method: str, path: str, *, timeout: httpx.Timeout | None = None, **kwargs) -> httpx.Response:
        """向 provisioner 发起 HTTP 请求，合并鉴权头和超时并透传其余参数。"""
        return httpx.request(
            method=method,
            url=f"{self._base_url}{path}",
            timeout=timeout or self._timeout,
            headers=self._headers,
            **kwargs,
        )

    def health(self) -> bool:
        """检查 provisioner 健康端点是否返回 200。"""
        response = self._request("GET", "/health")
        return response.status_code == 200

    def create(
        self,
        sandbox_id: str,
        thread_id: str,
        uid: str,
        env: dict[str, str] | None = None,
        *,
        workdir_path: str | None = None,
        inherit_env: bool = True,
    ) -> SandboxRecord:
        """创建 Sandbox 并返回 provisioner 记录。

        同步长操作使用不限制读取时长的超时；env 缺省为空字典；HTTP 状态码 >=400 时抛
        RuntimeError。`workdir_path` 与 `inherit_env` 原样发送给 provisioner。
        """
        response = self._request(
            "POST",
            "/api/sandboxes",
            timeout=self._create_timeout,
            json={
                "sandbox_id": sandbox_id,
                "thread_id": thread_id,
                "workdir_path": workdir_path,
                "uid": uid,
                "env": env or {},
                "inherit_env": inherit_env,
            },
        )
        if response.status_code >= 400:
            raise RuntimeError(f"failed to create sandbox {sandbox_id}: {response.status_code} {response.text}")
        return self._record_from_payload(response.json())

    def discover(self, sandbox_id: str) -> SandboxRecord | None:
        """按 sandbox_id 查询 Sandbox 记录；404 返回 None，其他错误状态抛 RuntimeError。"""
        response = self._request("GET", f"/api/sandboxes/{sandbox_id}")
        if response.status_code == 404:
            return None
        if response.status_code >= 400:
            raise RuntimeError(f"failed to discover sandbox {sandbox_id}: {response.status_code} {response.text}")
        return self._record_from_payload(response.json())

    @staticmethod
    def _record_from_payload(payload: dict) -> SandboxRecord:
        """把 provisioner wire payload 转为内部 Sandbox 记录。"""
        return SandboxRecord(
            sandbox_id=payload["sandbox_id"],
            sandbox_url=payload["sandbox_url"],
            status=payload.get("status"),
            generation=payload.get("generation"),
            workdir_path=payload.get("workdir_path"),
        )

    def touch(self, sandbox_id: str) -> bool:
        """为 Sandbox 续期 keepalive；404 表示记录不存在返回 False，其他错误状态抛 RuntimeError。"""
        response = self._request("POST", f"/api/sandboxes/{sandbox_id}/touch")
        if response.status_code == 404:
            return False
        if response.status_code >= 400:
            raise RuntimeError(f"failed to touch sandbox {sandbox_id}: {response.status_code} {response.text}")
        return True

    def delete(self, sandbox_id: str, *, expected_generation: str | None = None) -> None:
        """删除 Sandbox；可带 expected_generation 做代际保护，200/404 均视为成功，其他状态抛 RuntimeError。"""
        params = {"expected_generation": expected_generation} if expected_generation else None
        response = self._request(
            "DELETE",
            f"/api/sandboxes/{sandbox_id}",
            timeout=self._delete_timeout,
            params=params,
        )
        if response.status_code in {200, 404}:
            return
        raise RuntimeError(f"failed to delete sandbox {sandbox_id}: {response.status_code} {response.text}")
