"""CLI 顶层命令注册与上下文输出顺序的测试。

用 Typer CliRunner 验证版本选项、命令帮助注册、chat 转发与 remote 上下文打印。"""
from rich.text import Text
from typer.testing import CliRunner

from copiaclaw_cli import __version__
from copiaclaw_cli.config import ConfigStore
from copiaclaw_cli.main import app


def test_version_option_without_command():
    """验证无子命令时 --version 打印包版本并以 0 退出。"""
    result = CliRunner().invoke(app, ["--version"])

    assert result.exit_code == 0
    assert __version__ in Text.from_ansi(result.output).plain


def test_agent_eval_help_is_registered():
    """验证 agent eval 帮助暴露数据集参数且不包含已移除的选项。"""
    result = CliRunner().invoke(app, ["agent", "eval", "--help"])
    output = Text.from_ansi(result.output).plain

    assert result.exit_code == 0
    assert "--dataset-name" in output
    assert "--create-smoke-item" not in output
    assert "--auth-token" not in output


def test_agent_inspection_commands_are_registered():
    """验证 agent 子命令注册 list/show/eval，show 帮助包含 agent_slug 与 --json。"""
    result = CliRunner().invoke(app, ["agent", "--help"])
    output = Text.from_ansi(result.output).plain

    assert result.exit_code == 0
    assert "list" in output
    assert "show" in output
    assert "eval" in output

    show_help = CliRunner().invoke(app, ["agent", "show", "--help"])
    show_output = Text.from_ansi(show_help.output).plain
    assert show_help.exit_code == 0
    assert "agent_slug" in show_output
    assert "--json" in show_output


def test_kb_upload_help_is_registered():
    """验证 kb upload 帮助暴露并发与强制上传选项及并发上限说明。"""
    result = CliRunner().invoke(app, ["kb", "upload", "--help"])
    output = Text.from_ansi(result.output).plain

    assert result.exit_code == 0
    assert "--kb-id" in output
    assert "--concurrency" in output
    assert "--force-upload-file" in output
    assert "1-300" in output


def test_chat_command_starts_web_chat(tmp_path, monkeypatch):
    """验证 chat 命令把选项传给 run_web_chat 并支持 --no-open。"""
    store = ConfigStore(tmp_path / "config.toml")
    config = store.load()
    config.get_remote("local").api_key = "yxkey_test"
    store.save(config)
    calls = []

    def fake_run_web_chat(store_arg, remote, agent_slug, console, *, no_open):
        """记录 run_web_chat 收到的参数。"""
        calls.append((store_arg, remote, agent_slug, console, no_open))

    monkeypatch.setattr("copiaclaw_cli.main._store", lambda: store)
    monkeypatch.setattr("copiaclaw_cli.main.run_web_chat", fake_run_web_chat)

    result = CliRunner().invoke(
        app, ["chat", "--agent-slug", "debug-agent", "--no-open"]
    )

    assert result.exit_code == 0
    assert calls[0][0] is store
    assert calls[0][1:3] == (None, "debug-agent")
    assert calls[0][4] is True


def test_remote_command_prints_version_and_remote_context_first(tmp_path, monkeypatch):
    """验证 remote 命令先打印 CLI 版本与当前 remote，再执行具体动作。"""
    store = ConfigStore(tmp_path / "config.toml")
    config = store.load()
    remote = config.get_remote("local")
    remote.url = "https://example.com"
    store.save(config)

    def fake_remote_ping(store_arg, name, console):
        """断言传入的 store 与 remote 名称并向 console 输出 pong。"""
        assert store_arg is store
        assert name is None
        console.print("pong")

    monkeypatch.setattr("copiaclaw_cli.main._store", lambda: store)
    monkeypatch.setattr("copiaclaw_cli.main.remote_ping", fake_remote_ping)

    result = CliRunner().invoke(app, ["remote", "ping"])

    assert result.exit_code == 0
    output = Text.from_ansi(result.output).plain
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    assert lines[:3] == [f"CopiaClaw CLI {__version__}", "Remote: local https://example.com", "pong"]
