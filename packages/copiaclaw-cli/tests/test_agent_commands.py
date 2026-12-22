"""CLI Agent 列表与详情命令的单元测试。

通过 FakeAgentClient 覆盖可见 Agent 渲染、JSON 输出、登录与能力校验、响应结构校验以及错误透传。"""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import ClassVar

import pytest
from rich.console import Console

from copiaclaw_cli.agent import AgentError, run_agent_list, run_agent_show
from copiaclaw_cli.client import ClientError
from copiaclaw_cli.config import ConfigStore
from copiaclaw_cli.discovery import MIN_SERVER_VERSION


class FakeAgentClient:
    """记录 Agent 查询并返回固定的可见配置。"""

    omit_caps: ClassVar[set[str]] = set()
    calls: ClassVar[list[tuple[str, tuple]]] = []

    def __init__(self, remote):
        """保存 remote，供上下文管理器模拟真实客户端。"""
        self.remote = remote

    def __enter__(self):
        """返回自身以支持 with 语句。"""
        return self

    def __exit__(self, *_exc):
        """退出上下文时不执行额外清理。"""
        return None

    @classmethod
    def reset(cls) -> None:
        """清空类级调用记录与能力省略配置。"""
        cls.omit_caps = set()
        cls.calls = []

    def discovery(self):
        """返回包含 Agent 能力的最小 discovery 载荷，并按 omit_caps 移除指定能力。"""
        capabilities = {"agent_list": True, "agent_show": True}
        for name in self.omit_caps:
            capabilities.pop(name, None)
        return {"version": MIN_SERVER_VERSION, "capabilities": {"cli": capabilities}}

    def list_agents(self):
        """记录调用并返回固定的两个 Agent 列表载荷。"""
        self.calls.append(("list_agents", ()))
        return {
            "agents": [
                {
                    "name": "默认助手",
                    "slug": "default-chatbot",
                    "description": "通用 Agent",
                    "is_default": True,
                },
                {
                    "name": "Research [red]Agent[/red]",
                    "slug": "research-agent",
                    "description": "深度研究",
                    "is_default": False,
                },
            ]
        }

    def get_agent(self, agent_slug):
        """记录 agent_slug 调用并返回固定 Agent 详情载荷。"""
        self.calls.append(("get_agent", (agent_slug,)))
        return {
            "agent": {
                "name": "研究助手",
                "slug": agent_slug,
                "description": "调研与核验",
                "backend_id": "ChatbotAgent",
                "is_default": False,
                "config_json": {
                    "context": {
                        "model": "openai:gpt-5",
                        "skills": ["deep-research"],
                        "tools": ["web_search", "read_file"],
                        "mcps": [],
                        "subagents": [],
                        "system_prompt": "先核验证据。\n再给结论。",
                        "max_execution_steps": 100,
                    }
                },
            }
        }


def _console(*, force_terminal: bool = False) -> Console:
    """创建写入内存缓冲区且关闭高亮的 Console 测试替身。

    `force_terminal` 用于模拟真实终端输出。"""
    return Console(
        file=io.StringIO(),
        force_terminal=force_terminal,
        width=140,
        highlight=False,
    )


def _store(tmp_path: Path, *, authenticated: bool = True) -> ConfigStore:
    """创建临时配置存储；authenticated 为真时写入 local remote 的测试 API Key。"""
    store = ConfigStore(tmp_path / "config.toml")
    if authenticated:
        config = store.load()
        config.get_remote("local").api_key = "yxkey_test"
        store.save(config)
    return store


def _output(console: Console) -> str:
    """返回 Console 绑定的内存输出缓冲区内容。"""
    return console.file.getvalue()


@pytest.fixture(autouse=True)
def _reset_fake():
    """在每个测试前后重置 FakeAgentClient 的类级状态。"""
    FakeAgentClient.reset()
    yield
    FakeAgentClient.reset()


def test_agent_list_renders_visible_agents_and_default_marker(tmp_path):
    """验证人类可读列表展示 Agent 字段、默认标记且方括号文本不被 Rich 误解析。"""
    console = _console()

    run_agent_list(_store(tmp_path), None, console, client_factory=FakeAgentClient)

    output = _output(console)
    assert "default-chatbot" in output
    assert "通用 Agent" in output
    assert "*" in output
    assert "Research [red]Agent[/red]" in output
    assert FakeAgentClient.calls == [("list_agents", ())]


def test_agent_list_json_outputs_server_payload(tmp_path):
    """验证 JSON 模式输出服务端原始载荷且不含终端转义。"""
    console = _console(force_terminal=True)

    run_agent_list(
        _store(tmp_path), None, console, as_json=True, client_factory=FakeAgentClient
    )

    output = _output(console)
    assert "\x1b" not in output
    assert json.loads(output)["agents"][0]["is_default"] is True


def test_agent_list_human_output_removes_terminal_control_sequences(tmp_path):
    """验证人类可读输出会移除服务端文本中的终端控制序列。"""
    class UnsafeClient(FakeAgentClient):
        """返回含终端控制序列的 Agent 字段，用于验证渲染净化。"""
        def list_agents(self):
            """返回名称和描述包含 ANSI/OSC 控制序列的列表载荷。"""
            return {
                "agents": [
                    {
                        "name": "\x1b]8;;https://example.test\x07Agent\x1b]8;;\x07",
                        "slug": "unsafe",
                        "description": "\x1b[31mred\x1b[0m",
                    }
                ]
            }

    console = _console()
    run_agent_list(_store(tmp_path), None, console, client_factory=UnsafeClient)

    output = _output(console)
    assert "\x1b" not in output
    assert "\x07" not in output
    assert "Agent" in output


def test_agent_list_reports_empty_result(tmp_path):
    """验证空 Agent 列表输出明确的空结果提示。"""
    class EmptyClient(FakeAgentClient):
        """返回空 Agent 列表的假客户端。"""
        def list_agents(self):
            """返回空的 agents 列表载荷。"""
            return {"agents": []}

    console = _console()
    run_agent_list(_store(tmp_path), None, console, client_factory=EmptyClient)

    assert "没有可调用的 Agent" in _output(console)


def test_agent_show_renders_key_and_remaining_configuration(tmp_path):
    """验证详情视图展示关键上下文字段，并用默认值区分未配置的子 Agent。"""
    console = _console()

    run_agent_show(
        _store(tmp_path),
        None,
        "research-agent",
        console,
        client_factory=FakeAgentClient,
    )

    output = _output(console)
    assert "openai:gpt-5" in output
    assert "deep-research" in output
    assert "web_search, read_file" in output
    mcp_line = next(line for line in output.splitlines() if "MCP servers" in line)
    subagents_line = next(line for line in output.splitlines() if "Subagents" in line)
    assert "无" in mcp_line
    assert "默认（全部可用）" in subagents_line
    assert "先核验证据。\n再给结论。" in output
    assert '"max_execution_steps": 100' in output
    assert FakeAgentClient.calls == [("get_agent", ("research-agent",))]


def test_agent_show_json_outputs_server_payload(tmp_path):
    """验证详情 JSON 模式保留 config_json 与 system_prompt。"""
    console = _console(force_terminal=True)

    run_agent_show(
        _store(tmp_path),
        None,
        "research-agent",
        console,
        as_json=True,
        client_factory=FakeAgentClient,
    )

    output = _output(console)
    assert "\x1b" not in output
    agent = json.loads(output)["agent"]
    assert "config_json" in agent
    assert "system_prompt" in agent["config_json"]["context"]


def test_agent_commands_require_login(tmp_path):
    """验证未登录 remote 调用 Agent 命令时抛出已登录错误。"""
    with pytest.raises(AgentError, match="尚未登录"):
        run_agent_list(
            _store(tmp_path, authenticated=False),
            None,
            _console(),
            client_factory=FakeAgentClient,
        )


@pytest.mark.parametrize(
    ("command", "capability"), [("list", "agent_list"), ("show", "agent_show")]
)
def test_agent_commands_reject_missing_server_capability(tmp_path, command, capability):
    """验证服务端缺少对应 CLI 能力时命令拒绝执行并点明能力名。"""
    FakeAgentClient.omit_caps = {capability}

    with pytest.raises(AgentError, match=f"cli.{capability}"):
        if command == "list":
            run_agent_list(
                _store(tmp_path), None, _console(), client_factory=FakeAgentClient
            )
        else:
            run_agent_show(
                _store(tmp_path),
                None,
                "research-agent",
                _console(),
                client_factory=FakeAgentClient,
            )


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"agent": []}, "详情响应格式无效"),
        ({"agent": {"config_json": []}}, "配置响应格式无效"),
        ({"agent": {"config_json": {"context": []}}}, "context 响应格式无效"),
    ],
)
def test_agent_show_rejects_malformed_payload(tmp_path, payload, message):
    """验证详情响应在 agent/config_json/context 层级畸形时给出对应错误。"""
    class InvalidClient(FakeAgentClient):
        """返回参数化畸形 Agent 详情的假客户端。"""
        def get_agent(self, _agent_slug):
            """忽略 slug 并原样返回参数化 payload。"""
            return payload

    with pytest.raises(AgentError, match=message):
        run_agent_show(
            _store(tmp_path),
            None,
            "research-agent",
            _console(),
            client_factory=InvalidClient,
        )


@pytest.mark.parametrize("as_json", [False, True])
def test_agent_list_rejects_malformed_payload_in_all_output_modes(tmp_path, as_json):
    """验证列表响应结构非法时人类与 JSON 模式都会拒绝。"""
    class InvalidClient(FakeAgentClient):
        """返回非列表 agents 字段的假客户端。"""
        def list_agents(self):
            """返回格式错误的 agents 字典。"""
            return {"agents": {"slug": "wrong"}}

    with pytest.raises(AgentError, match="列表响应格式无效"):
        run_agent_list(
            _store(tmp_path),
            None,
            _console(),
            as_json=as_json,
            client_factory=InvalidClient,
        )


def test_agent_show_json_rejects_malformed_payload(tmp_path):
    """验证详情 JSON 模式同样执行响应结构校验。"""
    class InvalidClient(FakeAgentClient):
        """返回 context 非法的 Agent 详情的假客户端。"""
        def get_agent(self, _agent_slug):
            """返回 context 为列表的详情载荷。"""
            return {"agent": {"config_json": {"context": []}}}

    with pytest.raises(AgentError, match="context 响应格式无效"):
        run_agent_show(
            _store(tmp_path),
            None,
            "research-agent",
            _console(),
            as_json=True,
            client_factory=InvalidClient,
        )


def test_agent_show_preserves_not_found_error(tmp_path):
    """验证远端 404 错误保持 ClientError 及状态码上抛，不被包装或吞掉。"""
    class MissingClient(FakeAgentClient):
        """模拟远端返回 404 的假客户端。"""
        def get_agent(self, _agent_slug):
            """抛出带 404 状态码的 ClientError。"""
            raise ClientError("智能体不存在", status_code=404)

    with pytest.raises(ClientError, match="智能体不存在") as exc_info:
        run_agent_show(
            _store(tmp_path),
            None,
            "hidden-agent",
            _console(),
            client_factory=MissingClient,
        )

    assert exc_info.value.status_code == 404
