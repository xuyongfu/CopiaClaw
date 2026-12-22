"""CLI 登录与登出命令的单元测试。

用假客户端验证 API Key 导入、浏览器授权轮询、瞬时错误重试、终态错误中止、版本兼容检查与本地凭据清理。"""
from __future__ import annotations

import io

import pytest
from rich.console import Console

from copiaclaw_cli.client import CLIAuthSession, ClientError
from copiaclaw_cli.commands import CommandError, login_with_api_key, login_with_browser, logout
from copiaclaw_cli.config import ConfigStore, Remote


class FakeClient:
    """模拟 discovery、用户查询、CLI 授权会话与 API Key 删除的假客户端。"""
    def __init__(self, remote: Remote):
        """保存 remote，并初始化 token 交换次数与已删除的 API Key id。"""
        self.remote = remote
        self.exchanges = 0
        self.deleted_api_key_id = None

    def __enter__(self):
        """返回自身以支持 with 语句。"""
        return self

    def __exit__(self, *_exc):
        """退出上下文时不执行额外清理。"""
        return None

    def discovery(self):
        """返回满足最低 CLI 版本的 discovery 能力载荷。"""
        return {
            "version": "1.0.0",
            "capabilities": {
                "cli": {
                    "browser_login": True,
                    "api_key_auth": True,
                }
            },
        }

    def me(self, api_key=None):
        """断言使用预期 API Key 或已保存凭据，并返回固定管理员用户。"""
        assert api_key == "yxkey_existing" or self.remote.api_key
        return {
            "id": 1,
            "uid": "admin",
            "username": "Admin",
            "role": "superadmin",
        }

    def create_cli_session(self):
        """返回固定的设备码授权会话。"""
        return CLIAuthSession(
            device_code="yxcli_device",
            user_code="ABCD-EFGH",
            verification_uri="/auth/cli/authorize",
            expires_in=30,
            interval=1,
        )

    def authorize_url(self, session):
        """用 remote URL 拼接授权会话路径生成浏览器授权地址。"""
        return f"{self.remote.url}{session.authorize_path}"

    def exchange_cli_token(self, _device_code):
        """首次交换模拟 authorization_pending，随后返回凭据与用户信息。"""
        self.exchanges += 1
        if self.exchanges == 1:
            raise ClientError("authorization_pending: 等待浏览器授权")
        return {
            "secret": "yxkey_browser",
            "api_key": {"id": 42},
            "user": {"id": 1, "uid": "admin", "username": "Admin", "role": "superadmin"},
        }

    def delete_api_key(self, api_key_id):
        """记录被删除的 API Key id 并返回成功。"""
        self.deleted_api_key_id = api_key_id
        return {"success": True}


def _console():
    """创建写入内存缓冲区且非终端模式的 Console。"""
    return Console(file=io.StringIO(), force_terminal=False)


def test_login_with_api_key_saves_remote_credentials(tmp_path):
    """验证 API Key 登录校验用户后把凭据持久化到 remote。"""
    store = ConfigStore(tmp_path / "config.toml")

    remote = login_with_api_key(store, None, "yxkey_existing", _console(), client_factory=FakeClient)

    loaded = store.load().get_remote("local")
    assert remote.api_key == "yxkey_existing"
    assert loaded.api_key == "yxkey_existing"


def test_login_with_browser_polls_until_token_and_saves_credentials(tmp_path):
    """验证浏览器登录打开授权地址、轮询授权直到取得 token 并保存凭据，按 interval 睡眠。"""
    store = ConfigStore(tmp_path / "config.toml")
    opened = []
    sleeps = []
    clock = {"value": 0}

    def monotonic():
        """返回递增的假单调时钟值。"""
        clock["value"] += 1
        return clock["value"]

    remote = login_with_browser(
        store,
        None,
        no_open=False,
        console=_console(),
        client_factory=FakeClient,
        open_browser=lambda url: opened.append(url) or True,
        sleep=lambda seconds: sleeps.append(seconds),
        monotonic=monotonic,
    )

    assert opened == ["http://localhost:5173/auth/cli/authorize?user_code=ABCD-EFGH"]
    assert sleeps == [1]
    assert remote.api_key == "yxkey_browser"
    assert remote.api_key_id == "42"
    assert store.load().get_remote("local").api_key == "yxkey_browser"


def test_login_rejects_unsupported_server_version(tmp_path):
    """验证服务端版本低于 CLI 最低要求时登录被拒绝。"""
    class OldServerClient(FakeClient):
        """返回低于最低版本 discovery 的假客户端。"""
        def discovery(self):
            """返回 0.7.0 版本的 discovery 载荷。"""
            return {
                "version": "0.7.0",
                "capabilities": {
                    "cli": {
                        "browser_login": True,
                        "api_key_auth": True,
                    }
                },
            }

    store = ConfigStore(tmp_path / "config.toml")

    with pytest.raises(CommandError, match="低于 CLI 要求 1.0.0"):
        login_with_api_key(store, None, "yxkey_existing", _console(), client_factory=OldServerClient)


def test_login_with_browser_retries_transient_errors(tmp_path):
    """验证浏览器登录对网络错误与 5xx 瞬时错误重试，直到成功交换 token。"""
    store = ConfigStore(tmp_path / "config.toml")
    clock = {"value": 0}

    class FlakyClient(FakeClient):
        """在 token 交换阶段前两次失败、第三次成功的假客户端。"""
        def exchange_cli_token(self, _device_code):
            """前两次抛瞬时可重试的 ClientError，第三次返回成功凭据。"""
            self.exchanges += 1
            if self.exchanges == 1:
                raise ClientError("请求远程失败: 连接被重置")  # 网络层错误，status_code=None
            if self.exchanges == 2:
                raise ClientError("HTTP 503", status_code=503)  # 服务端瞬时错误
            return {
                "secret": "yxkey_browser",
                "api_key": {"id": 42},
                "user": {"id": 1, "uid": "admin", "username": "Admin", "role": "superadmin"},
            }

    remote = login_with_browser(
        store,
        None,
        no_open=True,
        console=_console(),
        client_factory=FlakyClient,
        open_browser=lambda url: True,
        sleep=lambda seconds: None,
        monotonic=lambda: clock.__setitem__("value", clock["value"] + 1) or clock["value"],
    )

    assert remote.api_key == "yxkey_browser"


def test_login_with_browser_aborts_on_terminal_error(tmp_path):
    """验证浏览器登录遇到 expired_token 终态错误立即中止。"""
    store = ConfigStore(tmp_path / "config.toml")
    clock = {"value": 0}

    class ExpiredClient(FakeClient):
        """token 交换固定返回 expired_token 终态错误的假客户端。"""
        def exchange_cli_token(self, _device_code):
            """抛出带 expired_token 错误码的 410 ClientError。"""
            raise ClientError("expired_token: 授权会话已过期", error_code="expired_token", status_code=410)

    with pytest.raises(ClientError, match="expired_token"):
        login_with_browser(
            store,
            None,
            no_open=True,
            console=_console(),
            client_factory=ExpiredClient,
            open_browser=lambda url: True,
            sleep=lambda seconds: None,
            monotonic=lambda: clock.__setitem__("value", clock["value"] + 1) or clock["value"],
        )


def test_logout_clears_local_credentials(tmp_path):
    """验证 local_only 登出清除已保存的本地 API Key 与 id。"""
    store = ConfigStore(tmp_path / "config.toml")
    config = store.load()
    remote = config.get_remote("local")
    remote.api_key = "yxkey_browser"
    remote.api_key_id = "42"
    store.save(config)

    logout(store, None, local_only=True, console=_console(), client_factory=FakeClient)

    loaded = store.load().get_remote("local")
    assert loaded.api_key == ""
    assert loaded.api_key_id == ""
