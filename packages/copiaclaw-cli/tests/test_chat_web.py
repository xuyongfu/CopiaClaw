"""CLI 本地 Web Chat 服务与浏览器事件转换的单元测试。

覆盖事件映射、审批/排队/截断处理、本地 HTTP 鉴权与流式刷新，以及 run_web_chat 的浏览器打开和资源清理。"""
from __future__ import annotations

import http.client
import io
import json
import threading

import pytest
import copiaclaw_cli.chat_web as chat_web_module
from rich.console import Console
from copiaclaw_cli.chat_web import ChatWebError, ChatWebServer, _browser_events, run_web_chat
from copiaclaw_cli.config import ConfigStore


class FakeChatClient:
    """模拟创建 Run 并产生单条增量与完成事件的聊天客户端。"""
    def __init__(self):
        """初始化调用记录列表。"""
        self.calls = []

    def create_agent_chat_run(self, **kwargs):
        """记录建 Run 参数并返回固定的 run_id 与 thread_id。"""
        self.calls.append(kwargs)
        return {"run_id": "run-1", "thread_id": "thread-1"}

    def stream_agent_run_events(self, run_id):
        """断言 run_id 并依次产出 message_delta 与 completed 的 end 事件。"""
        assert run_id == "run-1"
        yield {
            "event": "messages",
            "data": json.dumps(
                {
                    "payload": {
                        "chunk": {
                            "status": "loading",
                            "stream_event": {
                                "type": "message_delta",
                                "message_id": "message-1",
                                "content": "你",
                            },
                        }
                    }
                }
            ),
        }
        yield {"event": "end", "data": json.dumps({"payload": {"status": "completed"}})}


class BlockingChatClient(FakeChatClient):
    """在首个增量后阻塞直到测试释放事件，用于验证服务端流式刷新。"""
    def __init__(self):
        """初始化父类状态并创建流释放事件。"""
        super().__init__()
        self.release_stream = threading.Event()

    def stream_agent_run_events(self, run_id):
        """产出首包增量后等待 release_stream，再产出 completed 事件。"""
        assert run_id == "run-1"
        yield {
            "event": "messages",
            "data": json.dumps(
                {
                    "thread_id": "thread-1",
                    "payload": {
                        "chunk": {
                            "stream_event": {
                                "type": "message_delta",
                                "content": "首包",
                            }
                        }
                    },
                }
            ),
        }
        self.release_stream.wait(timeout=5)
        yield {"event": "end", "data": json.dumps({"payload": {"status": "completed"}})}


class TruncatedChatClient(FakeChatClient):
    """只产出增量而不产出终态事件，模拟远端流被截断。"""
    def stream_agent_run_events(self, run_id):
        """产出单个 message_delta 后结束生成器。"""
        assert run_id == "run-1"
        yield {
            "event": "messages",
            "data": json.dumps(
                {
                    "payload": {
                        "chunk": {
                            "stream_event": {
                                "type": "message_delta",
                                "content": "未完成",
                            }
                        }
                    }
                }
            ),
        }


class StateChatClient(FakeChatClient):
    """返回不创建 Run 的 state command 响应。"""
    def create_agent_chat_run(self, **kwargs):
        """记录调用并返回 state command 与 agent_state。"""
        self.calls.append(kwargs)
        return {
            "kind": "command",
            "command": "state",
            "thread_id": "thread-1",
            "state": {"agent_state": {"todos": []}},
        }

    def stream_agent_run_events(self, _run_id):
        """若被调用则断言失败，确保 state 命令不打开 Run 流。"""
        raise AssertionError("state command must not open a Run stream")


class QueuedChatClient(FakeChatClient):
    """模拟请求排队后转为 Run 的建 Run 响应。"""
    def create_agent_chat_run(self, **kwargs):
        """记录调用并返回 queued 状态与请求事件 URL。"""
        self.calls.append(kwargs)
        return {
            "status": "queued",
            "thread_id": "thread-1",
            "request_events_url": "/api/agent/requests/request-1/events",
        }

    def stream_agent_request_events(self, request_events_url):
        """产出 queued 与 run_created 事件，暴露 Run id。"""
        assert request_events_url == "/api/agent/requests/request-1/events"
        yield {
            "event": "queued",
            "data": json.dumps({"request_id": "request-1", "queue_position": 1}),
        }
        yield {
            "event": "run_created",
            "data": json.dumps(
                {
                    "request_id": "request-1",
                    "run_id": "run-1",
                    "thread_id": "thread-1",
                }
            ),
        }


class ApprovalChatClient(FakeChatClient):
    """模拟需要工具审批的 interrupt 与终态事件。"""
    def stream_agent_run_events(self, run_id):
        """产出带 approval 信息的 interrupt 事件与 interrupted end 事件。"""
        assert run_id == "run-1"
        approval_chunk = {
            "status": "human_approval_required",
            "approval": {
                "action_requests": [{"name": "write_file"}],
                "review_configs": [{"allowed_decisions": ["approve", "reject"]}],
            },
        }
        yield {
            "event": "interrupt",
            "data": json.dumps({"payload": {"chunk": approval_chunk}}),
        }
        yield {
            "event": "end",
            "data": json.dumps(
                {"payload": {"status": "interrupted", "chunk": approval_chunk}}
            ),
        }


def test_browser_events_extracts_text_delta_and_terminal_status():
    """验证 _browser_events 将 message_delta 与 end 事件转为浏览器 delta/done 事件。"""
    client = FakeChatClient()

    assert list(_browser_events(client.stream_agent_run_events("run-1"))) == [
        {"type": "delta", "content": "你"},
        {"type": "done", "status": "completed"},
    ]


def test_browser_events_handles_retry_interrupt_and_child_thread():
    """验证可重试错误以 interrupted 报错结束，且忽略非当前 thread_id 的增量。"""
    events = iter(
        [
            {
                "event": "error",
                "data": json.dumps({"payload": {"chunk": {"retryable": True}}}),
            },
            {
                "event": "messages",
                "data": json.dumps(
                    {
                        "thread_id": "child-thread",
                        "payload": {
                            "chunk": {
                                "stream_event": {
                                    "type": "message_delta",
                                    "content": "子线程",
                                }
                            }
                        },
                    }
                ),
            },
            {
                "event": "end",
                "data": json.dumps(
                    {"thread_id": "thread-1", "payload": {"status": "interrupted"}}
                ),
            },
        ]
    )

    assert list(_browser_events(events, thread_id="thread-1")) == [
        {"type": "error", "message": "运行结束：interrupted"},
        {"type": "done", "status": "interrupted"},
    ]


def test_browser_events_maps_tool_approval_interrupt_to_waiting_state():
    """验证工具审批中断映射为 approval_required 与 waiting_approval 终态。"""
    events = ApprovalChatClient().stream_agent_run_events("run-1")

    assert list(_browser_events(events, thread_id="thread-1")) == [
        {
            "type": "approval_required",
            "message": "等待工具审批，请输入 /approve 继续",
        },
        {"type": "done", "status": "waiting_approval"},
    ]


def test_browser_events_rejects_eof_without_terminal_event():
    """验证远端流未给出终态即 EOF 时抛出断流错误。"""
    events = TruncatedChatClient().stream_agent_run_events("run-1")

    with pytest.raises(ChatWebError, match="终态前断开"):
        list(_browser_events(events))


def test_local_server_streams_chat_without_exposing_api_key():
    """验证本地服务提供页面、校验会话令牌、代理聊天流且页面不暴露 API Key。"""
    client = FakeChatClient()
    server = ChatWebServer(
        ("127.0.0.1", 0), client, "default-chatbot", "session-secret"
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    connection = http.client.HTTPConnection(*server.server_address, timeout=5)

    try:
        connection.request("GET", "/")
        page_response = connection.getresponse()
        page = page_response.read().decode()
        assert page_response.status == 200
        assert "session-secret" in page
        assert "yxkey_" not in page

        body = json.dumps({"message": "你好", "thread_id": None})
        connection.request(
            "POST",
            "/api/chat",
            body=body,
            headers={
                "Content-Type": "application/json",
                "Content-Length": str(len(body.encode())),
                "Origin": server.origin,
                "X-CopiaClaw-Chat-Token": "session-secret",
            },
        )
        stream_response = connection.getresponse()
        events = [
            json.loads(line) for line in stream_response.read().decode().splitlines()
        ]
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert stream_response.status == 200
    assert events == [
        {"type": "meta", "run_id": "run-1", "thread_id": "thread-1"},
        {"type": "delta", "content": "你"},
        {"type": "done", "status": "completed"},
    ]
    assert client.calls[0]["message"] == "你好"


def test_local_server_returns_state_command_without_run_stream():
    """验证 /state 命令直接返回 command 事件且不打开 Run 事件流。"""
    client = StateChatClient()
    server = ChatWebServer(
        ("127.0.0.1", 0), client, "default-chatbot", "session-secret"
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    connection = http.client.HTTPConnection(*server.server_address, timeout=5)
    body = json.dumps({"message": "/state", "thread_id": "thread-1"})

    try:
        connection.request(
            "POST",
            "/api/chat",
            body=body,
            headers={
                "Content-Type": "application/json",
                "Content-Length": str(len(body.encode())),
                "Origin": server.origin,
                "X-CopiaClaw-Chat-Token": "session-secret",
            },
        )
        response = connection.getresponse()
        events = [json.loads(line) for line in response.read().decode().splitlines()]
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert response.status == 200
    assert events == [
        {"type": "meta", "thread_id": "thread-1"},
        {
            "type": "command",
            "command": "state",
            "result": {"agent_state": {"todos": []}},
        },
        {"type": "done", "status": "completed"},
    ]


def test_local_server_waits_queued_request_before_run_stream():
    """验证排队请求经 request events 等待 run_created 后再订阅 Run 流。"""
    client = QueuedChatClient()
    server = ChatWebServer(
        ("127.0.0.1", 0), client, "default-chatbot", "session-secret"
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    connection = http.client.HTTPConnection(*server.server_address, timeout=5)
    body = json.dumps({"message": "排队消息", "thread_id": "thread-1"})

    try:
        connection.request(
            "POST",
            "/api/chat",
            body=body,
            headers={
                "Content-Type": "application/json",
                "Content-Length": str(len(body.encode())),
                "Origin": server.origin,
                "X-CopiaClaw-Chat-Token": "session-secret",
            },
        )
        response = connection.getresponse()
        events = [json.loads(line) for line in response.read().decode().splitlines()]
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert response.status == 200
    assert events == [
        {"type": "meta", "run_id": "run-1", "thread_id": "thread-1"},
        {"type": "delta", "content": "你"},
        {"type": "done", "status": "completed"},
    ]


def test_local_server_returns_approval_hint_without_error():
    """验证工具审批中断以正常 HTTP 200 返回审批提示而非错误。"""
    client = ApprovalChatClient()
    server = ChatWebServer(
        ("127.0.0.1", 0), client, "default-chatbot", "session-secret"
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    connection = http.client.HTTPConnection(*server.server_address, timeout=5)
    body = json.dumps({"message": "执行敏感操作", "thread_id": "thread-1"})

    try:
        connection.request(
            "POST",
            "/api/chat",
            body=body,
            headers={
                "Content-Type": "application/json",
                "Content-Length": str(len(body.encode())),
                "Origin": server.origin,
                "X-CopiaClaw-Chat-Token": "session-secret",
            },
        )
        response = connection.getresponse()
        events = [json.loads(line) for line in response.read().decode().splitlines()]
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert response.status == 200
    assert events == [
        {"type": "meta", "run_id": "run-1", "thread_id": "thread-1"},
        {
            "type": "approval_required",
            "message": "等待工具审批，请输入 /approve 继续",
        },
        {"type": "done", "status": "waiting_approval"},
    ]


def test_local_server_flushes_delta_before_remote_stream_ends():
    """验证首个增量在远端流结束前即刷出，证明响应采用流式输出。"""
    client = BlockingChatClient()
    server = ChatWebServer(
        ("127.0.0.1", 0), client, "default-chatbot", "session-secret"
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    connection = http.client.HTTPConnection(*server.server_address, timeout=5)
    body = json.dumps({"message": "流式测试", "thread_id": None})

    try:
        connection.request(
            "POST",
            "/api/chat",
            body=body,
            headers={
                "Content-Type": "application/json",
                "Origin": server.origin,
                "X-CopiaClaw-Chat-Token": "session-secret",
            },
        )
        response = connection.getresponse()
        meta = json.loads(response.readline())
        first_delta = json.loads(response.readline())

        assert response.status == 200
        assert meta["type"] == "meta"
        assert first_delta == {"type": "delta", "content": "首包"}
        assert client.release_stream.is_set() is False

        client.release_stream.set()
        remaining = [json.loads(line) for line in response.read().decode().splitlines()]
        assert remaining == [{"type": "done", "status": "completed"}]
    finally:
        client.release_stream.set()
        connection.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_local_server_reports_truncated_remote_stream():
    """验证远端流提前截断时向浏览器追加错误事件。"""
    client = TruncatedChatClient()
    server = ChatWebServer(
        ("127.0.0.1", 0), client, "default-chatbot", "session-secret"
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    connection = http.client.HTTPConnection(*server.server_address, timeout=5)
    body = json.dumps({"message": "截断测试", "thread_id": None})

    try:
        connection.request(
            "POST",
            "/api/chat",
            body=body,
            headers={
                "Content-Type": "application/json",
                "Origin": server.origin,
                "X-CopiaClaw-Chat-Token": "session-secret",
            },
        )
        response = connection.getresponse()
        events = [json.loads(line) for line in response.read().decode().splitlines()]
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert response.status == 200
    assert events[-2:] == [
        {"type": "delta", "content": "未完成"},
        {"type": "error", "message": "运行事件流在终态前断开，请重试"},
    ]


@pytest.mark.parametrize(
    ("headers", "expected_error"),
    [
        ({"Origin": "http://evil.example"}, "请求来源无效"),
        ({"X-CopiaClaw-Chat-Token": "wrong-token"}, "会话令牌无效"),
    ],
)
def test_local_server_rejects_untrusted_requests(headers, expected_error):
    """验证伪造 Origin 或错误会话令牌的请求返回 403 且不触发客户端调用。"""
    client = FakeChatClient()
    server = ChatWebServer(
        ("127.0.0.1", 0), client, "default-chatbot", "session-secret"
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    connection = http.client.HTTPConnection(*server.server_address, timeout=5)
    request_headers = {
        "Origin": server.origin,
        "X-CopiaClaw-Chat-Token": "session-secret",
        **headers,
    }

    try:
        connection.request("POST", "/api/chat", body="{}", headers=request_headers)
        response = connection.getresponse()
        payload = json.loads(response.read())
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert response.status == 403
    assert payload == {"error": expected_error}
    assert client.calls == []


def test_local_server_rejects_invalid_json():
    """验证非法 JSON 请求返回 400 且不触发客户端调用。"""
    client = FakeChatClient()
    server = ChatWebServer(
        ("127.0.0.1", 0), client, "default-chatbot", "session-secret"
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    connection = http.client.HTTPConnection(*server.server_address, timeout=5)

    try:
        connection.request(
            "POST",
            "/api/chat",
            body="not-json",
            headers={
                "Origin": server.origin,
                "X-CopiaClaw-Chat-Token": "session-secret",
            },
        )
        response = connection.getresponse()
        payload = json.loads(response.read())
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert response.status == 400
    assert payload["error"]
    assert client.calls == []


def test_run_web_chat_requires_login(tmp_path):
    """验证 run_web_chat 在 remote 未登录时抛出登录错误。"""
    store = ConfigStore(tmp_path / "config.toml")

    with pytest.raises(ChatWebError, match="尚未登录"):
        run_web_chat(store, None, "default-chatbot", console=None, no_open=True)


def test_run_web_chat_opens_browser_and_closes_resources(tmp_path, monkeypatch):
    """验证 run_web_chat 构造本地服务、打开浏览器并在退出后关闭服务与客户端。"""
    store = ConfigStore(tmp_path / "config.toml")
    config = store.load()
    config.get_remote("local").api_key = "yxkey_test"
    store.save(config)
    opened_urls = []
    fake_clients = []
    fake_servers = []

    class FakeClient:
        """记录 close 状态的最小假客户端。"""
        def __init__(self, remote):
            """保存 remote 并登记实例，标记为未关闭。"""
            self.remote = remote
            self.closed = False
            fake_clients.append(self)

        def close(self):
            """标记客户端已关闭。"""
            self.closed = True

    class FakeServer:
        """替代 ChatWebServer 的最小假服务，断言构造参数并在 serve_forever 时模拟中断。"""
        origin = "http://127.0.0.1:43210"

        def __init__(self, address, client, agent_slug, session_token):
            """校验监听地址、agent_slug 与会话令牌，登记实例并初始化关闭状态。"""
            assert address == ("127.0.0.1", 0)
            assert agent_slug == "default-chatbot"
            assert session_token
            self.client = client
            self.closed = False
            fake_servers.append(self)

        def serve_forever(self):
            """立即抛出 KeyboardInterrupt 以模拟用户中断并触发了清理路径。"""
            raise KeyboardInterrupt

        def server_close(self):
            """标记服务已关闭。"""
            self.closed = True

    monkeypatch.setattr(chat_web_module, "CopiaClawClient", FakeClient)
    monkeypatch.setattr(chat_web_module, "ChatWebServer", FakeServer)
    console = Console(file=io.StringIO(), force_terminal=False)

    run_web_chat(
        store,
        "local",
        "default-chatbot",
        console,
        open_browser=lambda url: opened_urls.append(url) or True,
    )

    assert opened_urls == ["http://127.0.0.1:43210"]
    assert fake_servers[0].closed is True
    assert fake_clients[0].closed is True
