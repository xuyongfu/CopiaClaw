"""CLI 知识库命令的单元测试。

使用 `FakeKbClient` 验证表格/JSON 渲染、查询参数透传、登录/能力/版本检查、
输入校验以及命令帮助注册。"""
from __future__ import annotations

import io
from pathlib import Path

import pytest
from rich.console import Console
from rich.text import Text
from typer.testing import CliRunner

from copiaclaw_cli.config import ConfigStore
from copiaclaw_cli.discovery import MIN_SERVER_VERSION
from copiaclaw_cli.kb import (
    KbError,
    run_kb_files,
    run_kb_find,
    run_kb_list,
    run_kb_open,
    run_kb_query,
)
from copiaclaw_cli.main import app


class FakeKbClient:
    """记录调用并返回预置的外部 API 载荷。"""

    omit_caps: set[str] = set()
    calls: list[tuple[str, tuple, dict]] = []

    def __init__(self, remote):
        """保存用于模拟真实客户端实例的 `remote`。"""
        self.remote = remote

    def __enter__(self):
        """返回 `self`，以便该 fake 可当作上下文管理器使用。"""
        return self

    def __exit__(self, *_exc):
        """离开上下文时不做任何事。"""
        return None

    @classmethod
    def reset(cls) -> None:
        """清空已记录的调用与省略的能力。"""
        cls.omit_caps = set()
        cls.calls = []

    @classmethod
    def _record(cls, name, *args, **kwargs):
        """追加由名称、位置参数和关键字参数构成的调用元组。"""
        cls.calls.append((name, args, kwargs))

    def discovery(self):
        """返回包含所有 KB CLI 能力的 discovery 载荷，`omit_caps` 中的项除外。"""
        caps = {
            "kb_list": True,
            "kb_files": True,
            "kb_query": True,
            "kb_open": True,
            "kb_find": True,
            "kb_upload": True,
        }
        for key in self.omit_caps:
            caps.pop(key, None)
        return {"version": MIN_SERVER_VERSION, "capabilities": {"cli": caps}}

    def list_external_databases(self):
        """记录调用并返回两个具有不同 `kb_type` 与 `supports_documents` 的预置数据库。"""
        self._record("list_external_databases")
        return {
            "databases": [
                {"kb_id": "kb_1", "name": "Docs", "kb_type": "milvus", "supports_documents": True},
                {"kb_id": "dify_1", "name": "Dify", "kb_type": "dify", "supports_documents": False},
            ]
        }

    def list_external_files(self, kb_id, **kwargs):
        """记录调用并返回一个已索引文件，以及回显的分页字段。"""
        self._record("list_external_files", kb_id, **kwargs)
        return {
            "files": [
                {"file_id": "f1", "filename": "report.md", "file_type": "md", "status": "indexed", "file_size": 2048, "is_folder": False}
            ],
            "total": 1,
            "offset": kwargs.get("offset", 0),
            "limit": kwargs.get("limit", 100),
            "has_more": False,
        }

    def retrieve_external(self, kb_id, **kwargs):
        """记录调用并返回一个预置的检索分块。"""
        self._record("retrieve_external", kb_id, **kwargs)
        return {"kb_id": kb_id, "results": [{"content": "hello world", "file_id": "f1", "metadata": {"score": 0.9}}]}

    def open_external_file(self, kb_id, file_id, **kwargs):
        """记录调用并返回一个预置的两行内容窗口。"""
        self._record("open_external_file", kb_id, file_id, **kwargs)
        return {"start_line": 1, "end_line": 2, "total_lines": 2, "content": "     1\tline one\n     2\tline two"}

    def find_external_file(self, kb_id, file_id, **kwargs):
        """记录调用并返回一个预置的匹配窗口。"""
        self._record("find_external_file", kb_id, file_id, **kwargs)
        return {"total_matches": 1, "windows": [{"start_line": 1, "end_line": 1, "matched_lines": [1], "content": "     1\tfoo"}]}


def _console() -> Console:
    """创建一个写入内存缓冲区的 Console，宽度为 120 且不启用高亮。"""
    return Console(file=io.StringIO(), force_terminal=False, width=120, highlight=False)


def _store(tmp_path: Path) -> ConfigStore:
    """创建一个临时 ConfigStore，预置已认证的本地 remote。"""
    store = ConfigStore(tmp_path / "config.toml")
    config = store.load()
    remote = config.get_remote("local")
    remote.api_key = "yxkey_test"
    store.save(config)
    return store


def _output(console: Console) -> str:
    """返回内存 console 输出缓冲区的内容。"""
    return console.file.getvalue()


@pytest.fixture(autouse=True)
def _reset_fake():
    """在每个测试前后重置 FakeKbClient 的类级别状态。"""
    FakeKbClient.reset()
    yield
    FakeKbClient.reset()


def test_kb_list_renders_table(tmp_path):
    """验证 kb list 以表格渲染数据库名称和 ID。"""
    console = _console()
    run_kb_list(_store(tmp_path), None, console, client_factory=FakeKbClient)
    out = _output(console)
    assert "Docs" in out
    assert "kb_1" in out
    assert "Dify" in out


def test_kb_list_json_outputs_raw_json(tmp_path):
    """验证 kb list 的 JSON 模式输出原始服务器载荷。"""
    console = _console()
    run_kb_list(_store(tmp_path), None, console, as_json=True, client_factory=FakeKbClient)
    out = _output(console)
    assert '"databases"' in out
    assert '"kb_1"' in out


def test_kb_files_renders_table_and_propagates_query(tmp_path):
    """验证 kb files 渲染文件表格，并将 query/limit 参数透传给 API。"""
    console = _console()
    run_kb_files(
        _store(tmp_path),
        None,
        "kb_1",
        console,
        query="report",
        offset=0,
        limit=50,
        status="all",
        client_factory=FakeKbClient,
    )
    out = _output(console)
    assert "report.md" in out
    assert "f1" in out
    name, args, kwargs = FakeKbClient.calls[-1]
    assert name == "list_external_files"
    assert args[0] == "kb_1"
    assert kwargs["query"] == "report"
    assert kwargs["limit"] == 50


def test_kb_query_renders_chunks(tmp_path):
    """验证 kb query 渲染分块内容、文件 ID 和分数，并透传检索选项。"""
    console = _console()
    run_kb_query(
        _store(tmp_path),
        None,
        "kb_1",
        "what is copiaclaw",
        console,
        top_k=5,
        search_mode="hybrid",
        client_factory=FakeKbClient,
    )
    out = _output(console)
    assert "hello world" in out
    assert "file=f1" in out
    assert "score=0.9" in out
    name, args, kwargs = FakeKbClient.calls[-1]
    assert kwargs["options"] == {"final_top_k": 5, "search_mode": "hybrid"}


def test_kb_query_json_outputs_raw_json(tmp_path):
    """验证 kb query 的 JSON 模式输出原始结果载荷。"""
    console = _console()
    run_kb_query(_store(tmp_path), None, "kb_1", "q", console, as_json=True, client_factory=FakeKbClient)
    out = _output(console)
    assert '"results"' in out
    assert '"hello world"' in out


def test_kb_open_renders_window(tmp_path):
    """验证 kb open 渲染返回的行窗口，并带有行范围标题。"""
    console = _console()
    run_kb_open(_store(tmp_path), None, "kb_1", "f1", console, offset=0, limit=2, client_factory=FakeKbClient)
    out = _output(console)
    assert "行 1-2" in out
    assert "line one" in out


def test_kb_find_renders_windows(tmp_path):
    """验证 kb find 渲染匹配窗口，并透传正则/大小写标志。"""
    console = _console()
    run_kb_find(
        _store(tmp_path),
        None,
        "kb_1",
        "f1",
        ["foo"],
        console,
        use_regex=True,
        case_sensitive=True,
        max_windows=3,
        window_size=40,
        client_factory=FakeKbClient,
    )
    out = _output(console)
    assert "窗口 1" in out
    assert "foo" in out
    name, args, kwargs = FakeKbClient.calls[-1]
    assert kwargs["use_regex"] is True
    assert kwargs["case_sensitive"] is True


def test_kb_query_raises_when_capability_missing(tmp_path):
    """验证当服务器省略 kb_query 时，kb query 会失败并指出缺失的能力。"""
    FakeKbClient.omit_caps = {"kb_query"}
    with pytest.raises(KbError, match="kb_query"):
        run_kb_query(_store(tmp_path), None, "kb_1", "q", _console(), client_factory=FakeKbClient)


def test_kb_query_raises_when_server_version_too_old(tmp_path):
    """验证当服务器版本低于 CLI 最低要求时，kb query 会失败。"""
    class OldClient(FakeKbClient):
        """上报过时服务器版本的 fake 客户端。"""
        def discovery(self):
            """返回版本为 0.7.0 且包含 kb_query 能力的 discovery 载荷。"""
            return {"version": "0.7.0", "capabilities": {"cli": {"kb_query": True}}}

    with pytest.raises(KbError, match="低于 CLI 要求"):
        run_kb_query(_store(tmp_path), None, "kb_1", "q", _console(), client_factory=OldClient)


def test_kb_list_requires_login(tmp_path):
    """验证 kb list 拒绝未认证的 remote。"""
    store = ConfigStore(tmp_path / "config.toml")  # 未保存 api_key
    with pytest.raises(KbError, match="尚未登录"):
        run_kb_list(store, None, _console(), client_factory=FakeKbClient)


def test_kb_find_requires_pattern(tmp_path):
    """验证 kb find 在调用 API 前拒绝空的 pattern 列表。"""
    with pytest.raises(KbError, match="--pattern"):
        run_kb_find(_store(tmp_path), None, "kb_1", "f1", [], _console(), client_factory=FakeKbClient)


# --- CLI 命令注册与帮助 ---


def test_kb_subcommands_are_registered():
    """验证 kb 子命令已注册，同时已移除的 parse/index-pending 命令不存在。"""
    result = CliRunner().invoke(app, ["kb", "--help"])
    output = Text.from_ansi(result.output).plain
    assert result.exit_code == 0
    for command in ("list", "files", "query", "open", "find", "upload"):
        assert command in output
    for removed_command in ("parse-pending", "index-pending"):
        assert removed_command not in output


def test_kb_query_help_lists_key_options():
    """验证 kb query 帮助信息列出关键选项。"""
    result = CliRunner().invoke(app, ["kb", "query", "--help"])
    output = Text.from_ansi(result.output).plain
    assert result.exit_code == 0
    assert "--kb-id" in output
    assert "--top-k" in output
    assert "--search-mode" in output
    assert "--json" in output


def test_kb_find_help_lists_repeatable_pattern():
    """验证 kb find 帮助信息展示可重复的 pattern 及匹配标志。"""
    result = CliRunner().invoke(app, ["kb", "find", "--help"])
    output = Text.from_ansi(result.output).plain
    assert result.exit_code == 0
    assert "--pattern" in output
    assert "--regex" in output
    assert "--case-sensitive" in output
