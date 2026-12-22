"""CLI HTTP 客户端：封装服务端 REST 调用、错误归一化与 SSE 事件流解析。"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode

import httpx

from copiaclaw_cli.config import Remote, build_url


class ClientError(Exception):
    """远程请求失败：包含人类可读消息及可选的 error_code、HTTP status_code。"""
    def __init__(self, message: str, *, error_code: str | None = None, status_code: int | None = None):
        """初始化异常并保存可选的 error_code 与 status_code；网络层错误时 status_code 为 None。"""
        super().__init__(message)
        self.error_code = error_code
        self.status_code = status_code


@dataclass
class CLIAuthSession:
    """CLI 浏览器登录的设备授权会话。"""
    device_code: str
    user_code: str
    verification_uri: str
    expires_in: int
    interval: int

    @property
    def authorize_path(self) -> str:
        """返回在 verification_uri 上附加 user_code 查询参数的授权相对路径。"""
        params = urlencode({"user_code": self.user_code})
        separator = "&" if "?" in self.verification_uri else "?"
        return f"{self.verification_uri}{separator}{params}"


class CopiaClawClient:
    """持有 remote 凭据的同步 HTTP 客户端，支持 with 语句关闭底层连接。"""
    def __init__(self, remote: Remote, timeout: float = 30.0):
        """绑定 remote 并创建默认超时为 timeout 秒的 httpx.Client。"""
        self.remote = remote
        self.client = httpx.Client(timeout=timeout)

    def close(self) -> None:
        """关闭底层 httpx.Client。"""
        self.client.close()

    def __enter__(self) -> CopiaClawClient:
        """进入 with 上下文时返回自身。"""
        return self

    def __exit__(self, *_exc) -> None:
        """退出 with 上下文时关闭底层 HTTP 连接。"""
        self.close()

    def health(self) -> dict:
        """读取服务端 /system/health，不携带认证头。"""
        return self._request("GET", "/system/health", auth=False)

    def discovery(self) -> dict:
        """读取服务端 /system/discovery 的版本与能力信息，不携带认证头。"""
        return self._request("GET", "/system/discovery", auth=False)

    def me(self, api_key: str | None = None) -> dict:
        """读取 /auth/me 当前用户信息；api_key 不为 None 时临时使用该 Key 认证。"""
        return self._request("GET", "/auth/me", api_key=api_key)

    def create_cli_session(self) -> CLIAuthSession:
        """创建 CLI 浏览器登录会话并解析为 CLIAuthSession（缺省有效期 600 秒、轮询间隔 2 秒）。"""
        data = self._request("POST", "/auth/cli/sessions", json={}, auth=False)
        return CLIAuthSession(
            device_code=data["device_code"],
            user_code=data["user_code"],
            verification_uri=data["verification_uri"],
            expires_in=int(data.get("expires_in") or 600),
            interval=int(data.get("interval") or 2),
        )

    def exchange_cli_token(self, device_code: str) -> dict:
        """用 device_code 轮询换取登录 token 与 API Key。"""
        return self._request("POST", "/auth/cli/sessions/token", json={"device_code": device_code}, auth=False)

    def delete_api_key(self, api_key_id: str) -> dict:
        """删除当前用户指定的 API Key。"""
        return self._request("DELETE", f"/user/apikey/{api_key_id}")

    def get_database(self, kb_id: str) -> dict:
        """读取指定知识库详情。"""
        return self._request("GET", f"/knowledge/databases/{kb_id}")

    def list_databases(self) -> dict:
        """查询当前用户可访问的知识库列表。"""
        return self._request("GET", "/knowledge/databases")

    def get_knowledge_base_types(self) -> dict:
        """读取服务端知识库类型及能力声明。"""
        return self._request("GET", "/knowledge/types")

    def get_supported_file_types(self) -> dict:
        """读取服务端支持的文件类型列表。"""
        return self._request("GET", "/knowledge/files/supported-types")

    def knowledge_document_exists(self, kb_id: str, filename: str) -> bool:
        """查询指定知识库中是否已存在指定文件名的文档。"""
        data = self._request(
            "GET",
            f"/knowledge/databases/{kb_id}/documents/exists",
            params={"filename": filename},
        )
        return bool(data.get("exists"))

    def upload_knowledge_file(self, kb_id: str, path: Path, *, timeout_seconds: float = 300) -> dict:
        """以 multipart 方式上传本地文件到知识库，默认超时 300 秒。"""
        with path.open("rb") as fp:
            return self._request(
                "POST",
                "/knowledge/files/upload",
                params={"kb_id": kb_id},
                files={"file": (path.name, fp, "application/octet-stream")},
                timeout=timeout_seconds,
            )

    def add_uploaded_documents(self, kb_id: str, items: list[str], params: dict) -> dict:
        """把已上传文件路径与元数据添加为知识库文档记录。"""
        return self._request(
            "POST",
            f"/knowledge/databases/{kb_id}/documents/add",
            json={"items": items, "params": params},
        )

    def list_external_databases(self) -> dict:
        """列出可检索的外部知识库。"""
        return self._request("GET", "/knowledge/databases/external")

    def list_agents(self) -> dict:
        """读取当前用户可调用的主 Agent。"""
        return self._request("GET", "/agent")

    def get_agent(self, agent_slug: str) -> dict:
        """按 slug 读取当前用户可见的 Agent 配置。"""
        return self._request("GET", f"/agent/{quote(agent_slug, safe='')}")

    def list_external_files(
        self,
        kb_id: str,
        *,
        query: str | None = None,
        offset: int = 0,
        limit: int = 100,
        status: str = "all",
    ) -> dict:
        """分页列出外部知识库文件，可按 query 与 status 过滤。"""
        params: dict[str, Any] = {"offset": offset, "limit": limit, "status": status}
        if query:
            params["query"] = query
        return self._request("GET", f"/knowledge/databases/external/{kb_id}/files", params=params)

    def retrieve_external(
        self,
        kb_id: str,
        *,
        query: str,
        file_name: str | None = None,
        options: dict | None = None,
    ) -> dict:
        """在外部知识库中检索内容，可选限定文件名并透传检索 options。"""
        return self._request(
            "POST",
            f"/knowledge/databases/external/{kb_id}/retrieve",
            json={"query": query, "file_name": file_name, "options": options or {}},
        )

    def open_external_file(self, kb_id: str, file_id: str, *, offset: int = 0, limit: int = 200) -> dict:
        """按行范围读取外部知识库文件内容。"""
        return self._request(
            "GET",
            f"/knowledge/databases/external/{kb_id}/files/{file_id}/open",
            params={"offset": offset, "limit": limit},
        )

    def find_external_file(
        self,
        kb_id: str,
        file_id: str,
        *,
        patterns: list[str],
        use_regex: bool = False,
        case_sensitive: bool = False,
        max_windows: int = 5,
        window_size: int = 80,
    ) -> dict:
        """在外部知识库文件中按 patterns 查找匹配窗口，支持正则与大小写选项。"""
        return self._request(
            "POST",
            f"/knowledge/databases/external/{kb_id}/files/{file_id}/find",
            json={
                "patterns": patterns,
                "use_regex": use_regex,
                "case_sensitive": case_sensitive,
                "max_windows": max_windows,
                "window_size": window_size,
            },
        )

    def run_agent_eval(
        self,
        *,
        query: str,
        agent_slug: str,
        evaluation: dict,
        meta: dict | None = None,
        image_content: str | None = None,
        model_spec: str | None = None,
        timeout_seconds: float = 900,
    ) -> dict:
        """调用远端 Agent eval run 接口，默认超时 900 秒。"""
        payload = {
            "query": query,
            "agent_slug": agent_slug,
            "evaluation": evaluation,
            "meta": meta or {},
            "image_content": image_content,
            "model_spec": model_spec,
        }
        return self._request("POST", "/agent-invocation/eval/runs", json=payload, timeout=timeout_seconds)

    def create_agent_chat_run(
        self,
        *,
        message: str,
        agent_slug: str,
        thread_id: str | None,
        request_id: str,
    ) -> dict:
        """通过纯文本 Channel 入口发送 CLI Chat 消息。"""
        return self._request(
            "POST",
            "/agent-invocation/channel/messages",
            json={
                "channel": "cli",
                "account_id": self.remote.name,
                "chat_id": "cli" if thread_id else request_id,
                "agent_slug": agent_slug,
                "thread_id": thread_id,
                "message_id": request_id,
                "request_id": request_id,
                "message": {"type": "text", "text": message},
            },
        )

    def stream_agent_run_events(self, run_id: str) -> Iterator[dict[str, str]]:
        """读取 Agent Run SSE，并逐条返回解析后的事件。"""
        yield from self._stream_events(f"/agent/runs/{run_id}/events", params={"verbose": "false"})

    def stream_agent_request_events(self, request_events_url: str) -> Iterator[dict[str, str]]:
        """读取 Agent Request SSE，直到请求派发或进入终态。"""
        path = request_events_url.strip()
        if not path:
            raise ClientError("request_events_url 不能为空")
        if path.startswith("http://") or path.startswith("https://"):
            raise ClientError("request_events_url 必须是相对路径")
        if path.startswith("/api/"):
            path = path[4:]
        yield from self._stream_events(path)

    def _stream_events(
        self,
        path: str,
        *,
        params: dict[str, str] | None = None,
    ) -> Iterator[dict[str, str]]:
        """连接远端 SSE 接口并返回解析后的事件。"""
        headers = {}
        if self.remote.api_key:
            headers["Authorization"] = f"Bearer {self.remote.api_key}"
        url = f"{self.remote.api_base_url}{path if path.startswith('/') else f'/{path}'}"

        try:
            with self.client.stream(
                "GET",
                url,
                headers=headers,
                params=params,
                timeout=None,
            ) as response:
                if response.status_code >= 400:
                    response.read()
                    error_code, error_message = _parse_http_error(response)
                    raise ClientError(
                        error_message,
                        error_code=error_code,
                        status_code=response.status_code,
                    )
                yield from _iter_sse_events(response.iter_lines())
        except ClientError:
            raise
        except httpx.HTTPError as exc:
            raise ClientError(f"运行事件流连接失败: {exc}") from exc

    def authorize_url(self, session: CLIAuthSession) -> str:
        """把授权会话的相对路径拼接为 remote 基址上的完整浏览器授权 URL。"""
        return build_url(self.remote.url, session.authorize_path)

    def _request(
        self,
        method: str,
        path: str,
        *,
        auth: bool = True,
        api_key: str | None = None,
        json: Any | None = None,
        params: dict | None = None,
        files: dict | None = None,
        data: dict | None = None,
        timeout: float | None = None,
    ) -> dict:
        """发送 HTTP 请求并返回 JSON 对象；网络错误、4xx/5xx 与非对象响应统一转为 ClientError，空响应返回空字典。"""
        headers = {}
        token = api_key if api_key is not None else self.remote.api_key
        if auth and token:
            headers["Authorization"] = f"Bearer {token}"

        url = f"{self.remote.api_base_url}{path if path.startswith('/') else f'/{path}'}"
        request_kwargs: dict[str, Any] = {"headers": headers}
        if params is not None:
            request_kwargs["params"] = params
        if files is not None:
            request_kwargs["files"] = files
        if data is not None:
            request_kwargs["data"] = data
        if json is not None:
            request_kwargs["json"] = json
        if timeout is not None:
            request_kwargs["timeout"] = timeout
        try:
            response = self.client.request(method, url, **request_kwargs)
        except httpx.HTTPError as exc:
            # 网络层错误（连接失败、超时等）没有 HTTP 状态码，视为可重试的瞬时错误。
            raise ClientError(f"请求远程失败: {exc}") from exc

        if response.status_code >= 400:
            error_code, error_message = _parse_http_error(response)
            raise ClientError(error_message, error_code=error_code, status_code=response.status_code)
        if not response.content:
            return {}
        try:
            data = response.json()
        except ValueError as exc:
            raise ClientError("远程响应不是 JSON") from exc
        if not isinstance(data, dict):
            raise ClientError("远程响应格式无效")
        return data


def _parse_http_error(response: httpx.Response) -> tuple[str | None, str]:
    """解析远程错误，返回 (机器可读 error code, 人类可读 message)。"""
    try:
        detail = response.json().get("detail")
    except ValueError:
        detail = response.text.strip()

    if isinstance(detail, dict):
        error = detail.get("error")
        message = detail.get("message")
        if error and message:
            return str(error), f"{error}: {message}"
        if error:
            return str(error), str(error)
        if message:
            return None, str(message)
    if detail:
        return None, str(detail)
    return None, f"HTTP {response.status_code}"


def _iter_sse_events(lines: Iterator[str]) -> Iterator[dict[str, str]]:
    """解析 SSE 文本行，忽略 heartbeat，并保留 event、data 与 id。"""
    event: dict[str, str] = {}
    data_lines: list[str] = []

    for line in lines:
        if not line:
            if data_lines:
                event["data"] = "\n".join(data_lines)
                yield event
            event = {}
            data_lines = []
            continue
        if line.startswith(":"):
            continue

        field, separator, value = line.partition(":")
        if not separator:
            value = ""
        elif value.startswith(" "):
            value = value[1:]
        if field == "data":
            data_lines.append(value)
        elif field in {"event", "id"}:
            event[field] = value

    if data_lines:
        event["data"] = "\n".join(data_lines)
        yield event
