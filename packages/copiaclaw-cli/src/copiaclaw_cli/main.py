"""CopiaClaw CLI 入口点。

构建 Typer 命令树（`remote`、`agent`、`kb` 及顶层认证/聊天命令），
打印选定的 remote 上下文，并将领域错误转换为红色控制台输出及退出码 1。"""
from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

from copiaclaw_cli import __version__
from copiaclaw_cli.agent import AgentError, run_agent_list, run_agent_show
from copiaclaw_cli.agent_eval import AgentEvalError, AgentEvalOptions, run_langfuse_agent_experiment
from copiaclaw_cli.chat_web import ChatWebError, run_web_chat
from copiaclaw_cli.client import ClientError
from copiaclaw_cli.commands import (
    CommandError,
    login_with_api_key,
    login_with_browser,
    logout as logout_command,
    remote_add,
    remote_list,
    remote_ping,
    remote_use,
    select_login_mode,
    status as status_command,
    whoami as whoami_command,
)
from copiaclaw_cli.config import ConfigError, ConfigStore
from copiaclaw_cli.kb import (
    KbError,
    run_kb_files,
    run_kb_find,
    run_kb_list,
    run_kb_open,
    run_kb_query,
)
from copiaclaw_cli.kb_upload import DEFAULT_CONCURRENCY, MAX_CONCURRENCY, KbUploadError, KbUploadOptions, run_kb_upload

console = Console()
app = typer.Typer(help="CopiaClaw command line client.", invoke_without_command=True)
remote_app = typer.Typer(help="Manage CopiaClaw remotes.")
agent_app = typer.Typer(help="Run and manage CopiaClaw agents.")
kb_app = typer.Typer(help="Manage and query knowledge bases (upload, list, files, query, open, find).")
app.add_typer(remote_app, name="remote")
app.add_typer(agent_app, name="agent")
app.add_typer(kb_app, name="kb")


def _store() -> ConfigStore:
    """返回使用默认配置路径的配置存储。"""
    return ConfigStore()


def _print_remote_context(store: ConfigStore, remote_name: str | None) -> None:
    """将 CLI 版本及解析出的 remote 名称与 URL 打印到控制台。

    `remote_name` 覆盖已配置的当前 remote；配置无效或 remote 不存在时
    抛出 `ConfigError`。"""
    remote = store.load().get_remote(remote_name)
    console.print(f"CopiaClaw CLI {__version__}")
    console.print(f"Remote: {remote.name} {remote.url}")


def _handle_error(exc: Exception) -> None:
    """以红色打印错误并以退出码 1 中止命令。"""
    console.print(f"[red]错误:[/red] {exc}")
    raise typer.Exit(1) from exc


@app.callback()
def main(
    version: bool = typer.Option(False, "--version", help="Show version and exit.", is_eager=True),
):
    """处理全局 CLI 选项；`--version` 打印版本并立即退出。"""
    if version:
        console.print(__version__)
        raise typer.Exit()


@remote_app.command("add")
def add_remote(name: str, url: str):
    """将指定名称的 remote URL 保存到本地 CLI 配置。"""
    try:
        remote = remote_add(_store(), name, url)
        console.print(f"已保存 remote {remote.name}: {remote.url}")
    except ConfigError as exc:
        _handle_error(exc)


@remote_app.command("use")
def use_remote(name: str):
    """将已存在的 remote 设为当前默认 remote。"""
    try:
        remote = remote_use(_store(), name)
        console.print(f"当前 remote: {remote.name}")
    except ConfigError as exc:
        _handle_error(exc)


@remote_app.command("list")
def list_remotes():
    """打印所有已配置的 remote。"""
    try:
        remote_list(_store(), console)
    except ConfigError as exc:
        _handle_error(exc)


@remote_app.command("ping")
def ping_remote(name: str | None = typer.Argument(None)):
    """打印 remote 上下文并 ping 解析出的 remote。

    省略 `name` 时默认使用当前 remote。"""
    store = _store()
    try:
        _print_remote_context(store, name)
        remote_ping(store, name, console)
    except (ConfigError, ClientError) as exc:
        _handle_error(exc)


@app.command()
def login(
    remote: str | None = typer.Option(None, "--remote", help="Remote name."),
    browser: bool = typer.Option(False, "--browser", help="Use browser login."),
    api_key: str | None = typer.Option(None, "--api-key", help="Import an existing API Key."),
    no_open: bool = typer.Option(False, "--no-open", help="Print browser URL without opening it."),
):
    """使用浏览器流程或现有 API Key 向 remote 认证。

    `--browser` 与 `--api-key` 互斥；两者都未提供时，交互式提示选择登录模式。"""
    if browser and api_key:
        _handle_error(CommandError("--browser 和 --api-key 不能同时使用"))
    store = _store()
    try:
        _print_remote_context(store, remote)
        if api_key:
            login_with_api_key(store, remote, api_key, console)
            return
        if browser:
            login_with_browser(store, remote, no_open, console)
            return

        mode = select_login_mode(console)
        if mode == "api_key":
            typed_key = typer.prompt("API Key", hide_input=True)
            login_with_api_key(store, remote, typed_key, console)
        else:
            login_with_browser(store, remote, no_open, console)
    except (ConfigError, ClientError, CommandError) as exc:
        _handle_error(exc)


@app.command()
def whoami(remote: str | None = typer.Option(None, "--remote", help="Remote name.")):
    """打印选定 remote 的已认证用户。"""
    store = _store()
    try:
        _print_remote_context(store, remote)
        whoami_command(store, remote, console)
    except (ConfigError, ClientError, CommandError) as exc:
        _handle_error(exc)


@app.command()
def status(remote: str | None = typer.Option(None, "--remote", help="Remote name.")):
    """打印选定 remote 的连接与凭据状态。"""
    store = _store()
    try:
        _print_remote_context(store, remote)
        status_command(store, remote, console)
    except (ConfigError, ClientError) as exc:
        _handle_error(exc)


@app.command()
def logout(
    remote: str | None = typer.Option(None, "--remote", help="Remote name."),
    local_only: bool = typer.Option(False, "--local-only", help="Only remove local credentials."),
):
    """从选定的 remote 登出。

    指定 `local_only` 时仅移除本地凭据，不吊销服务端 API Key。"""
    store = _store()
    try:
        _print_remote_context(store, remote)
        logout_command(store, remote, local_only, console)
    except (ConfigError, ClientError) as exc:
        _handle_error(exc)


@app.command()
def chat(
    remote: str | None = typer.Option(None, "--remote", help="Remote name."),
    agent_slug: str = typer.Option(
        "default-chatbot", "--agent-slug", help="CopiaClaw agent slug."
    ),
    no_open: bool = typer.Option(
        False, "--no-open", help="Print URL without opening a browser."
    ),
):
    """启动临时的本地 Web 聊天。"""
    store = _store()
    try:
        _print_remote_context(store, remote)
        run_web_chat(store, remote, agent_slug, console, no_open=no_open)
    except (ConfigError, ClientError, ChatWebError) as exc:
        _handle_error(exc)


@kb_app.command("upload")
def upload_knowledge_base_files(
    path: Path = typer.Argument(..., help="File or directory to upload."),
    kb_id: str | None = typer.Option(None, "--kb-id", help="Knowledge base ID. Prompt when omitted."),
    remote: str | None = typer.Option(None, "--remote", help="Remote name."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation."),
    concurrency: int = typer.Option(
        DEFAULT_CONCURRENCY,
        "--concurrency",
        help=f"Concurrent upload count, 1-{MAX_CONCURRENCY}.",
    ),
    include_ext: str | None = typer.Option(None, "--include-ext", help="Comma separated extension allowlist."),
    exclude_ext: str | None = typer.Option(None, "--exclude-ext", help="Comma separated extension denylist."),
    force_upload_file: bool = typer.Option(
        False,
        "--force-upload-file",
        help="Skip remote filename existence check before upload.",
    ),
):
    """将上传 CLI 参数收集到 `KbUploadOptions` 并委托给 `run_kb_upload`。"""
    options = KbUploadOptions(
        path=path,
        kb_id=kb_id,
        yes=yes,
        concurrency=concurrency,
        include_ext=include_ext,
        exclude_ext=exclude_ext,
        force_upload_file=force_upload_file,
    )
    store = _store()
    try:
        _print_remote_context(store, remote)
        run_kb_upload(store, remote, options, console)
    except (ConfigError, ClientError, KbUploadError) as exc:
        _handle_error(exc)


@kb_app.command("list")
def list_knowledge_bases(
    remote: str | None = typer.Option(None, "--remote", help="Remote name."),
    as_json: bool = typer.Option(False, "--json", help="Output raw JSON."),
):
    """列出当前用户可见的知识库。"""
    store = _store()
    try:
        if not as_json:
            _print_remote_context(store, remote)
        run_kb_list(store, remote, console, as_json=as_json)
    except (ConfigError, ClientError, KbError) as exc:
        _handle_error(exc)


@kb_app.command("files")
def list_kb_files(
    kb_id: str = typer.Option(..., "--kb-id", help="Knowledge base ID."),
    query: str | None = typer.Option(None, "--query", help="Filename keyword."),
    offset: int = typer.Option(0, "--offset", min=0, help="Offset from 0."),
    limit: int = typer.Option(100, "--limit", min=1, max=500, help="Page size."),
    status: str = typer.Option("all", "--status", help="File status filter."),
    remote: str | None = typer.Option(None, "--remote", help="Remote name."),
    as_json: bool = typer.Option(False, "--json", help="Output raw JSON."),
):
    """列出或搜索知识库中的文件。"""
    store = _store()
    try:
        if not as_json:
            _print_remote_context(store, remote)
        run_kb_files(
            store,
            remote,
            kb_id,
            console,
            query=query,
            offset=offset,
            limit=limit,
            status=status,
            as_json=as_json,
        )
    except (ConfigError, ClientError, KbError) as exc:
        _handle_error(exc)


@kb_app.command("query")
def query_kb(
    kb_id: str = typer.Option(..., "--kb-id", help="Knowledge base ID."),
    query: str = typer.Argument(..., help="Question or query text."),
    file_name: str | None = typer.Option(None, "--file-name", help="Restrict to a filename keyword."),
    top_k: int | None = typer.Option(None, "--top-k", min=1, help="Top K chunks to retrieve."),
    search_mode: str | None = typer.Option(None, "--search-mode", help="Retrieval mode, e.g. hybrid."),
    remote: str | None = typer.Option(None, "--remote", help="Remote name."),
    as_json: bool = typer.Option(False, "--json", help="Output raw JSON."),
):
    """从知识库检索分块。"""
    store = _store()
    try:
        if not as_json:
            _print_remote_context(store, remote)
        run_kb_query(
            store,
            remote,
            kb_id,
            query,
            console,
            file_name=file_name,
            top_k=top_k,
            search_mode=search_mode,
            as_json=as_json,
        )
    except (ConfigError, ClientError, KbError) as exc:
        _handle_error(exc)


@kb_app.command("open")
def open_kb_file(
    kb_id: str = typer.Option(..., "--kb-id", help="Knowledge base ID."),
    file_id: str = typer.Option(..., "--file-id", help="File ID to open."),
    offset: int = typer.Option(0, "--offset", min=0, help="Start line offset."),
    limit: int = typer.Option(200, "--limit", min=1, max=1800, help="Number of lines."),
    remote: str | None = typer.Option(None, "--remote", help="Remote name."),
    as_json: bool = typer.Option(False, "--json", help="Output raw JSON."),
):
    """打开已解析文件的内容窗口。"""
    store = _store()
    try:
        if not as_json:
            _print_remote_context(store, remote)
        run_kb_open(store, remote, kb_id, file_id, console, offset=offset, limit=limit, as_json=as_json)
    except (ConfigError, ClientError, KbError) as exc:
        _handle_error(exc)


@kb_app.command("find")
def find_in_kb_file(
    kb_id: str = typer.Option(..., "--kb-id", help="Knowledge base ID."),
    file_id: str = typer.Option(..., "--file-id", help="File ID to search in."),
    patterns: list[str] = typer.Option(..., "--pattern", "-p", help="Keyword or regex pattern (repeatable)."),
    regex: bool = typer.Option(False, "--regex", help="Treat patterns as regex."),
    case_sensitive: bool = typer.Option(False, "--case-sensitive", help="Case sensitive match."),
    max_windows: int = typer.Option(5, "--max-windows", min=1, max=20, help="Max match windows."),
    window_size: int = typer.Option(80, "--window-size", min=1, max=200, help="Lines per window."),
    remote: str | None = typer.Option(None, "--remote", help="Remote name."),
    as_json: bool = typer.Option(False, "--json", help="Output raw JSON."),
):
    """在文件内查找关键字或正则表达式匹配。"""
    store = _store()
    try:
        if not as_json:
            _print_remote_context(store, remote)
        run_kb_find(
            store,
            remote,
            kb_id,
            file_id,
            patterns,
            console,
            use_regex=regex,
            case_sensitive=case_sensitive,
            max_windows=max_windows,
            window_size=window_size,
            as_json=as_json,
        )
    except (ConfigError, ClientError, KbError) as exc:
        _handle_error(exc)


@agent_app.command("eval")
def eval_agent(
    dataset_name: str = typer.Option(..., "--dataset-name", help="Langfuse dataset name."),
    agent_slug: str = typer.Option(..., "--agent-slug", help="CopiaClaw agent slug."),
    experiment_name: str | None = typer.Option(None, "--experiment-name", help="Langfuse experiment name."),
    remote: str | None = typer.Option(None, "--remote", help="Remote name."),
    max_concurrency: int = typer.Option(1, "--max-concurrency", help="Langfuse experiment max concurrency."),
    timeout_seconds: float = typer.Option(900, "--timeout-seconds", help="Per item CopiaClaw API timeout."),
):
    """将评估 CLI 参数收集到 `AgentEvalOptions` 并启动 Langfuse 数据集实验。"""
    options = AgentEvalOptions(
        dataset_name=dataset_name,
        agent_slug=agent_slug,
        experiment_name=experiment_name,
        max_concurrency=max_concurrency,
        timeout_seconds=timeout_seconds,
    )
    store = _store()
    try:
        _print_remote_context(store, remote)
        run_langfuse_agent_experiment(store, remote, options, console)
    except (ConfigError, ClientError, AgentEvalError) as exc:
        _handle_error(exc)


@agent_app.command("list")
def list_agents(
    remote: str | None = typer.Option(None, "--remote", help="Remote name."),
    as_json: bool = typer.Option(False, "--json", help="Output raw JSON."),
):
    """列出当前用户可见的智能体。"""
    store = _store()
    try:
        if not as_json:
            _print_remote_context(store, remote)
        run_agent_list(store, remote, console, as_json=as_json)
    except (ConfigError, ClientError, AgentError) as exc:
        _handle_error(exc)


@agent_app.command("show")
def show_agent(
    agent_slug: str = typer.Argument(..., help="CopiaClaw agent slug."),
    remote: str | None = typer.Option(None, "--remote", help="Remote name."),
    as_json: bool = typer.Option(False, "--json", help="Output raw JSON."),
):
    """显示一个可见智能体及其配置。"""
    store = _store()
    try:
        if not as_json:
            _print_remote_context(store, remote)
        run_agent_show(store, remote, agent_slug, console, as_json=as_json)
    except (ConfigError, ClientError, AgentError) as exc:
        _handle_error(exc)
