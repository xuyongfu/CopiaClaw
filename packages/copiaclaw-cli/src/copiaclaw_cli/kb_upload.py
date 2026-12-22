"""CLI 知识库文档上传命令：扫描本地文件、选择扩展名、并发上传并添加文档记录。"""
from __future__ import annotations

import os
import sys
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import questionary
import typer
from questionary import Choice
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn

from copiaclaw_cli.client import ClientError, CopiaClawClient
from copiaclaw_cli.config import ConfigStore, Remote
from copiaclaw_cli.discovery import ServerCompatibilityError, ensure_server_compatible

ALREADY_UPLOADED_MESSAGE = "File with the same content already exists in this database"
ALREADY_EXISTS_MESSAGE = "File with the same filename already exists in this database"
DUPLICATE_CONTENT_ERROR_CODE = "duplicate_content"
DEFAULT_INCLUDE_EXTENSIONS = {".docx", ".html", ".htm", ".md", ".txt"}
DEFAULT_EXCLUDE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".pdf", ".png", ".tif", ".tiff"}
MAX_UPLOAD_SIZE_BYTES = 100 * 1024 * 1024
MAX_CONCURRENCY = 300
DEFAULT_CONCURRENCY = 10
UPLOAD_RETRY_ATTEMPTS = 2
PROMPT_STYLE = questionary.Style(
    [
        ("qmark", "fg:#5f6fff bold"),
        ("question", "bold"),
        ("pointer", "fg:#5f6fff bold"),
        ("highlighted", "fg:#5f6fff bold"),
        ("selected", "fg:#3a7d44"),
        ("instruction", "fg:#6b7280"),
        ("answer", "fg:#3a7d44 bold"),
    ]
)


class KbUploadError(Exception):
    """CLI 知识库文档上传错误。"""
    pass


@dataclass(frozen=True)
class KbUploadOptions:
    """知识库文档上传命令的输入选项。"""
    path: Path
    kb_id: str | None = None
    yes: bool = False
    concurrency: int = DEFAULT_CONCURRENCY
    include_ext: str | None = None
    exclude_ext: str | None = None
    force_upload_file: bool = False


@dataclass(frozen=True)
class LocalFile:
    """通过扫描与基础校验的待上传本地文件。"""
    path: Path
    relative_path: str
    extension: str
    size: int


@dataclass(frozen=True)
class SkippedFile:
    """被跳过扫描或筛选的文件及原因。"""
    path: Path
    relative_path: str
    reason: str


@dataclass(frozen=True)
class ExtensionOption:
    """可上传扩展名及其候选文件数量。"""
    extension: str
    count: int


@dataclass
class UploadResult:
    """单个文件的上传结果与元数据。"""
    local_file: LocalFile
    file_path: str | None = None
    content_hash: str | None = None
    size: int | None = None
    error: str | None = None
    already_uploaded: bool = False

    @property
    def success(self) -> bool:
        """是否上传成功（同时具备 file_path 与 content_hash）。"""
        return bool(self.file_path and self.content_hash)


@dataclass
class KbUploadSummary:
    """一次上传流程的扫描、选择、上传与添加结果汇总。"""
    scanned: int
    skipped: list[SkippedFile] = field(default_factory=list)
    selected: list[LocalFile] = field(default_factory=list)
    uploaded: list[UploadResult] = field(default_factory=list)
    upload_failed: list[UploadResult] = field(default_factory=list)
    add_response: dict | None = None

    @property
    def add_failed_count(self) -> int:
        """添加文档接口报告的失败数量；无添加响应时为 0。"""
        if not self.add_response:
            return 0
        return int(self.add_response.get("failed") or 0)

    @property
    def already_uploaded_count(self) -> int:
        """因远端已存在而跳过的文件数量。"""
        return sum(1 for result in self.upload_failed if result.already_uploaded)

    @property
    def real_upload_failed_count(self) -> int:
        """排除已存在后的真实上传失败数量。"""
        return len(self.upload_failed) - self.already_uploaded_count


def run_kb_upload(
    store: ConfigStore,
    remote_name: str | None,
    options: KbUploadOptions,
    console: Console,
    *,
    client_factory=CopiaClawClient,
) -> KbUploadSummary:
    """执行文档上传全流程：校验参数与登录态、解析知识库、扫描并选择文件、确认后并发上传与添加；存在真实上传失败或添加失败时在输出摘要后抛出 KbUploadError。"""
    if options.concurrency < 1 or options.concurrency > MAX_CONCURRENCY:
        raise KbUploadError(f"--concurrency 必须在 1 到 {MAX_CONCURRENCY} 之间")

    config = store.load()
    remote = config.get_remote(remote_name)
    if not remote.api_key:
        raise KbUploadError(f"remote 尚未登录: {remote.name}")

    with client_factory(remote) as client:
        _ensure_kb_upload_supported(client)
        kb_types = _load_kb_types(client)
        database = _resolve_database(client, options.kb_id, kb_types, console)
        kb_id = str(database.get("kb_id") or "")
        if not kb_id:
            raise KbUploadError("知识库详情缺少 kb_id")
        supported_extensions = _load_supported_extensions(client)

    scanned_files, initial_skipped = scan_local_files(options.path)
    selected_extensions = None
    if not options.yes:
        selected_extensions = _prompt_select_extensions(
            scanned_files,
            supported_extensions=supported_extensions,
            include_ext=options.include_ext,
            exclude_ext=options.exclude_ext,
        )
    selected, skipped_by_type = select_upload_files(
        scanned_files,
        supported_extensions=supported_extensions,
        include_ext=options.include_ext,
        exclude_ext=options.exclude_ext,
        selected_extensions=selected_extensions,
    )
    summary = KbUploadSummary(
        scanned=len(scanned_files) + len(initial_skipped),
        skipped=[*initial_skipped, *skipped_by_type],
        selected=selected,
    )

    if not selected:
        _print_selection_summary(summary, console)
        raise KbUploadError("没有可上传的文件")

    _print_selection_summary(summary, console)
    if not options.yes and not typer.confirm("确认上传?", default=True):
        raise KbUploadError("已取消")

    uploaded, failed, add_response = upload_files(
        remote,
        client_factory,
        kb_id,
        selected,
        concurrency=options.concurrency,
        console=console,
        force_upload_file=options.force_upload_file,
    )
    summary.uploaded = uploaded
    summary.upload_failed = failed
    summary.add_response = add_response

    if not uploaded and not summary.already_uploaded_count:
        _print_final_summary(summary, console)
        raise KbUploadError("所有文件上传失败，未添加文档记录")

    _print_final_summary(summary, console)
    if any(not result.already_uploaded for result in failed) or summary.add_failed_count:
        raise KbUploadError("部分文件处理失败，请查看摘要")
    return summary


def scan_local_files(path: Path) -> tuple[list[LocalFile], list[SkippedFile]]:
    """扫描文件或目录，返回可上传的 LocalFile 与跳过项；目录按相对路径排序递归扫描并跳过隐藏路径，路径不存在或类型不支持时抛出 KbUploadError。"""
    root = path.expanduser()
    if not root.exists():
        raise KbUploadError(f"路径不存在: {path}")

    if root.is_file():
        return _local_file_from_path(root, root.name)

    if not root.is_dir():
        raise KbUploadError(f"路径不是文件或目录: {path}")

    files: list[LocalFile] = []
    skipped: list[SkippedFile] = []
    for current in sorted((p for p in root.rglob("*") if p.is_file()), key=lambda p: p.relative_to(root).as_posix()):
        relative_path = current.relative_to(root).as_posix()
        if _has_hidden_part(relative_path):
            skipped.append(SkippedFile(current, relative_path, "hidden"))
            continue
        item_files, item_skipped = _local_file_from_path(current, relative_path)
        files.extend(item_files)
        skipped.extend(item_skipped)
    return files, skipped


def _has_hidden_part(relative_path: str) -> bool:
    """相对路径任一路径段以 "." 开头时视为隐藏。"""
    return any(part.startswith(".") for part in Path(relative_path).parts)


def select_upload_files(
    files: list[LocalFile],
    *,
    supported_extensions: set[str],
    include_ext: str | None,
    exclude_ext: str | None,
    selected_extensions: set[str] | None = None,
) -> tuple[list[LocalFile], list[SkippedFile]]:
    """按支持类型与 include/exclude 或交互选择结果筛选文件，返回选中项和带原因的跳过项。"""
    if selected_extensions is None:
        include_extensions = parse_extension_list(include_ext) if include_ext else set(DEFAULT_INCLUDE_EXTENSIONS)
        exclude_extensions = (
            parse_extension_list(exclude_ext)
            if exclude_ext
            else (set() if include_ext else set(DEFAULT_EXCLUDE_EXTENSIONS))
        )
    else:
        include_extensions = selected_extensions
        exclude_extensions = set()

    selected: list[LocalFile] = []
    skipped: list[SkippedFile] = []
    for item in files:
        if item.extension not in supported_extensions:
            skipped.append(SkippedFile(item.path, item.relative_path, "unsupported"))
            continue
        if item.extension not in include_extensions:
            reason = "not-selected" if selected_extensions is not None else "not-included"
            skipped.append(SkippedFile(item.path, item.relative_path, reason))
            continue
        if item.extension in exclude_extensions:
            skipped.append(SkippedFile(item.path, item.relative_path, "excluded"))
            continue
        selected.append(item)
    return selected, skipped


def parse_extension_list(raw: str | None) -> set[str]:
    """解析逗号分隔的扩展名列表，统一小写并补前导点。"""
    if not raw:
        return set()
    extensions = set()
    for part in raw.split(","):
        value = part.strip().lower()
        if not value:
            continue
        if not value.startswith("."):
            value = f".{value}"
        extensions.add(value)
    return extensions


def _prompt_select_extensions(
    files: list[LocalFile],
    *,
    supported_extensions: set[str],
    include_ext: str | None,
    exclude_ext: str | None,
) -> set[str]:
    """交互选择要上传的扩展名集合；无可选类型返回空集，非 TTY 时抛出 KbUploadError。"""
    options = _extension_options(files, supported_extensions)
    if not options:
        return set()
    if not sys.stdin.isatty():
        raise KbUploadError("非交互环境请传 --yes 或 --include-ext")

    selected_extensions = _initial_selected_extensions(
        {option.extension for option in options},
        include_ext=include_ext,
        exclude_ext=exclude_ext,
    )
    selected = _ask_question(
        questionary.checkbox(
            "选择要上传的文件类型",
            choices=_extension_choices(options, selected_extensions),
            pointer="›",
            instruction="↑/↓ 移动 · Space 选择/取消 · Enter 确认",
            style=PROMPT_STYLE,
        )
    )
    if selected is None:
        raise KbUploadError("已取消")
    return set(selected)


def _extension_options(files: list[LocalFile], supported_extensions: set[str]) -> list[ExtensionOption]:
    """统计支持类型中各扩展名的候选文件数量并排序。"""
    counts = Counter(item.extension for item in files if item.extension in supported_extensions)
    return [ExtensionOption(extension, count) for extension, count in sorted(counts.items())]


def _initial_selected_extensions(
    available_extensions: set[str], *, include_ext: str | None, exclude_ext: str | None
) -> set[str]:
    """根据 include/exclude 规则计算交互选择框的初始勾选扩展名。"""
    selected = parse_extension_list(include_ext) if include_ext else set(DEFAULT_INCLUDE_EXTENSIONS)
    if exclude_ext:
        selected -= parse_extension_list(exclude_ext)
    return selected & available_extensions


def upload_files(
    remote: Remote,
    client_factory,
    kb_id: str,
    files: list[LocalFile],
    *,
    concurrency: int,
    console: Console,
    force_upload_file: bool = False,
) -> tuple[list[UploadResult], list[UploadResult], dict | None]:
    """并发执行存在性检查、上传与添加文档，返回 (已上传结果, 失败结果, 合并后的添加响应)；结果按相对路径排序，中断时抛出 KbUploadError。"""
    uploaded: list[UploadResult] = []
    failed: list[UploadResult] = []
    add_response: dict | None = None

    def upload_and_add_one(item: LocalFile) -> tuple[UploadResult, dict | None]:
        """处理单个文件：按需检查同名文档是否存在，上传成功后立即添加到知识库。"""
        if not force_upload_file and _remote_document_exists(remote, client_factory, kb_id, item):
            return UploadResult(item, error=ALREADY_EXISTS_MESSAGE, already_uploaded=True), None

        result = _upload_one_with_retry(remote, client_factory, kb_id, item)
        if not result.success:
            return result, None
        with client_factory(remote) as client:
            response = add_uploaded_documents(client, kb_id, [result])
        return result, response

    def record_result(result: UploadResult, response: dict | None, completed: int) -> None:
        """归档单个完成结果、打印对应命中或错误行，并合并添加响应。"""
        nonlocal add_response
        if result.success:
            uploaded.append(result)
            if response:
                add_response = _merge_add_response(add_response, response)
            return
        failed.append(result)
        if result.already_uploaded:
            console.print(
                f"[yellow]-[/yellow] {result.local_file.relative_path} ({completed}/{len(files)}): 已上传过，跳过"
            )
            return
        console.print(f"[red]✗[/red] {result.local_file.relative_path} ({completed}/{len(files)}): {result.error}")

    console.print(f"开始上传并添加: {len(files)} 个文件，并发 {concurrency}")
    executor = ThreadPoolExecutor(max_workers=concurrency)
    pending: set[Future] = set()
    interrupted = False
    try:
        file_iter = iter(files)

        def submit_next() -> None:
            """从文件迭代器取下一个任务提交到线程池。"""
            try:
                item = next(file_iter)
            except StopIteration:
                return
            pending.add(executor.submit(upload_and_add_one, item))

        for _ in range(min(concurrency, len(files))):
            submit_next()

        def completed_results():
            """按完成顺序产出 (上传结果, 添加响应)，并在每个完成后补投下一个任务。"""
            while pending:
                done, still_pending = wait(pending, return_when=FIRST_COMPLETED)
                pending.clear()
                pending.update(still_pending)
                for future in done:
                    yield future.result()
                    submit_next()

        if console.is_terminal:
            progress = Progress(
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                MofNCompleteColumn(),
                TextColumn("{task.percentage:>3.0f}%"),
                TimeElapsedColumn(),
                console=console,
            )
            completed = 0
            with progress:
                task_id = progress.add_task("处理进度", total=len(files))
                for result, response in completed_results():
                    completed += 1
                    record_result(result, response, completed)
                    progress.advance(task_id)
        else:
            completed = 0
            progress_step = max(1, len(files) // 10)
            for result, response in completed_results():
                completed += 1
                record_result(result, response, completed)
                if completed == len(files) or completed % progress_step == 0:
                    console.print(f"处理进度: {completed}/{len(files)}")
    except KeyboardInterrupt as exc:
        interrupted = True
        for future in pending:
            future.cancel()
        executor.shutdown(wait=False, cancel_futures=True)
        raise KbUploadError("已取消上传队列，请查看已完成的文档记录") from exc
    finally:
        if not interrupted:
            executor.shutdown(wait=True)

    uploaded.sort(key=lambda item: item.local_file.relative_path)
    failed.sort(key=lambda item: item.local_file.relative_path)
    return uploaded, failed, add_response


def _remote_document_exists(remote: Remote, client_factory, kb_id: str, item: LocalFile) -> bool:
    """查询远端是否已存在同相对路径文档；检查失败时返回 False 以继续上传流程。"""
    try:
        with client_factory(remote) as client:
            return client.knowledge_document_exists(kb_id, item.relative_path)
    except Exception:
        # 存在性检查只是上传前优化；失败时保留原上传路径的行为。
        return False


def add_uploaded_documents(client: CopiaClawClient, kb_id: str, uploaded: list[UploadResult]) -> dict:
    """把上传结果整理为 items 及 content_hashes/file_sizes/source_paths 参数并调用添加文档接口。"""
    items = [result.file_path for result in uploaded if result.file_path]
    params = {
        "content_type": "file",
        "content_hashes": {result.file_path: result.content_hash for result in uploaded if result.file_path},
        "file_sizes": {result.file_path: result.size for result in uploaded if result.file_path},
        "source_paths": {result.file_path: result.local_file.relative_path for result in uploaded if result.file_path},
    }
    return client.add_uploaded_documents(kb_id, items, params)


def _merge_add_response(current: dict | None, response: dict) -> dict:
    """把单次添加响应累计合并到摘要结构，并重算 status 与 message。"""
    if current is None:
        current = {"items": [], "failed_items": [], "added": 0, "failed": 0}

    current["items"].extend(response.get("items") or [])
    current["failed_items"].extend(response.get("failed_items") or [])
    current["added"] += int(response.get("added") or 0)
    current["failed"] += int(response.get("failed") or 0)

    added = int(current["added"])
    failed = int(current["failed"])
    if failed == 0:
        current["status"] = "success"
        current["message"] = f"已添加 {added} 个文件"
    elif added == 0:
        current["status"] = "failed"
        current["message"] = f"文件添加失败，失败 {failed} 个"
    else:
        current["status"] = "partial_failed"
        current["message"] = f"已添加 {added} 个文件，失败 {failed} 个"
    return current


def _local_file_from_path(path: Path, relative_path: str) -> tuple[list[LocalFile], list[SkippedFile]]:
    """把单个路径转为 LocalFile，或在 symlink、stat 失败、空文件、过大、不可读、无扩展名时返回跳过项。"""
    if path.is_symlink():
        return [], [SkippedFile(path, relative_path, "symlink")]
    try:
        stat = path.stat()
    except OSError as exc:
        return [], [SkippedFile(path, relative_path, f"stat-failed: {exc}")]
    if stat.st_size == 0:
        return [], [SkippedFile(path, relative_path, "empty")]
    if stat.st_size > MAX_UPLOAD_SIZE_BYTES:
        return [], [SkippedFile(path, relative_path, "too-large")]
    if not os.access(path, os.R_OK):
        return [], [SkippedFile(path, relative_path, "unreadable")]
    extension = path.suffix.lower()
    if not extension:
        return [], [SkippedFile(path, relative_path, "no-extension")]
    local_file = LocalFile(
        path=path,
        relative_path=relative_path.replace("\\", "/"),
        extension=extension,
        size=stat.st_size,
    )
    return [local_file], []


def _ensure_kb_upload_supported(client: CopiaClawClient) -> None:
    """校验服务端声明 cli.kb_upload 能力，失败转为 KbUploadError。"""
    try:
        ensure_server_compatible(client.discovery(), "cli.kb_upload")
    except ServerCompatibilityError as exc:
        raise KbUploadError(str(exc)) from exc


def _load_kb_types(client: CopiaClawClient) -> dict:
    """读取并校验服务端知识库类型映射，格式无效时抛出 KbUploadError。"""
    payload = client.get_knowledge_base_types()
    kb_types = payload.get("kb_types")
    if not isinstance(kb_types, dict):
        raise KbUploadError("服务端知识库类型响应格式无效")
    return kb_types


def _resolve_database(client: CopiaClawClient, kb_id: str | None, kb_types: dict, console: Console) -> dict:
    """按 kb_id 或交互选择解析目标知识库，返回知识库详情；非交互且有多个候选时要求显式传 kb_id。"""
    if kb_id and kb_id.strip():
        database = client.get_database(kb_id.strip())
        _ensure_database_supports_documents(database, kb_types)
        return database

    databases = _list_uploadable_databases(client, kb_types)
    if not databases:
        raise KbUploadError("当前 remote 没有可用于文档上传的知识库")
    if len(databases) == 1:
        database = databases[0]
        console.print(f"已选择唯一可用知识库: {database.get('name') or database.get('kb_id')}")
        return database
    if not sys.stdin.isatty():
        raise KbUploadError("非交互环境必须显式传入 --kb-id")

    return _prompt_select_database(databases)


def _prompt_select_database(databases: list[dict]) -> dict:
    """交互选择知识库并返回对应详情，取消时抛出 KbUploadError。"""
    selected_index = _ask_question(
        questionary.select(
            "选择知识库",
            choices=_database_choices(databases),
            pointer="›",
            instruction="↑/↓ 移动 · Enter 确认",
            style=PROMPT_STYLE,
        )
    )
    if selected_index is None:
        raise KbUploadError("已取消")
    return databases[int(selected_index)]


def _ask_question(question) -> Any:
    """执行 questionary 问题，将 EOF/KeyboardInterrupt 转为 KbUploadError。"""
    try:
        return question.ask()
    except (EOFError, KeyboardInterrupt) as exc:
        raise KbUploadError("已取消") from exc


def _database_choices(databases: list[dict]) -> list[Choice]:
    """生成带索引值的知识库选择项。"""
    return [Choice(title=_database_option_label(database), value=index) for index, database in enumerate(databases)]


def _database_option_label(database: dict) -> str:
    """渲染知识库选项标签（名称、类型与 kb_id）。"""
    name = str(database.get("name") or database.get("database_name") or "-")
    kb_id = str(database.get("kb_id") or "-")
    kb_type = str(database.get("kb_type") or "-")
    return f"{name}  [{kb_type}]  {kb_id}"


def _extension_choices(options: list[ExtensionOption], selected_extensions: set[str]) -> list[Choice]:
    """生成带初始勾选状态的扩展名选择项。"""
    return [
        Choice(
            title=_extension_option_label(option),
            value=option.extension,
            checked=option.extension in selected_extensions,
        )
        for option in options
    ]


def _extension_option_label(option: ExtensionOption) -> str:
    """渲染扩展名选项标签（去点扩展名与文件数量）。"""
    return f"{option.extension.lstrip('.')} ({option.count})"


def _format_unsupported_summary(unsupported_counts: Counter[str]) -> str:
    """汇总不支持类型的总数与最多 8 类扩展名。"""
    total = sum(unsupported_counts.values())
    extensions = [extension for extension, _count in unsupported_counts.most_common()]
    visible = extensions[:8]
    remaining = len(extensions) - len(visible)
    suffix = f", 等 {remaining} 类" if remaining else ""
    return f"不支持: {total} ({', '.join(visible)}{suffix})"


def _list_uploadable_databases(client: CopiaClawClient, kb_types: dict) -> list[dict]:
    """读取知识库列表并筛选支持文档上传的项，按名称与 kb_id 排序。"""
    payload = client.list_databases()
    databases = payload.get("databases")
    if not isinstance(databases, list):
        raise KbUploadError("服务端知识库列表响应格式无效")
    uploadable = []
    for database in databases:
        if not isinstance(database, dict):
            continue
        if _database_supports_documents(database, kb_types):
            uploadable.append(database)
    uploadable.sort(key=lambda item: (str(item.get("name") or ""), str(item.get("kb_id") or "")))
    return uploadable


def _ensure_database_supports_documents(database: dict, kb_types: dict) -> None:
    """校验知识库类型信息存在且未明确声明不支持文档上传，否则抛出 KbUploadError。"""
    kb_type = str(database.get("kb_type") or "")
    if not kb_type:
        raise KbUploadError("知识库详情缺少 kb_type，无法确认是否支持文档上传")

    type_info = kb_types.get(kb_type)
    if not isinstance(type_info, dict):
        raise KbUploadError(f"服务端未返回知识库类型信息: {kb_type}")
    if type_info.get("supports_documents") is False:
        raise KbUploadError(f"{database.get('name') or kb_type} 只支持检索，不支持文档上传")


def _database_supports_documents(database: dict, kb_types: dict) -> bool:
    """判断知识库对应类型是否明确声明 supports_documents=True。"""
    kb_type = str(database.get("kb_type") or "")
    type_info = kb_types.get(kb_type)
    return isinstance(type_info, dict) and type_info.get("supports_documents") is True


def _load_supported_extensions(client: CopiaClawClient) -> set[str]:
    """读取并规范化服务端支持的扩展名集合，格式无效时抛出 KbUploadError。"""
    payload = client.get_supported_file_types()
    raw_file_types = payload.get("file_types")
    if not isinstance(raw_file_types, list) or not raw_file_types:
        raise KbUploadError("服务端支持文件类型响应格式无效")
    return {str(item).lower() if str(item).startswith(".") else f".{str(item).lower()}" for item in raw_file_types}


def _upload_one_with_retry(remote: Remote, client_factory, kb_id: str, item: LocalFile) -> UploadResult:
    """上传单个文件，对可重试错误按指数退避重试至 UPLOAD_RETRY_ATTEMPTS 次，并识别同内容文件已存在的错误。"""
    last_error: Exception | None = None
    for attempt in range(UPLOAD_RETRY_ATTEMPTS + 1):
        try:
            with client_factory(remote) as client:
                data = client.upload_knowledge_file(kb_id, item.path)
            file_path = str(data.get("file_path") or data.get("minio_path") or "")
            content_hash = str(data.get("content_hash") or "")
            size = int(data.get("size") or item.size)
            if not file_path or not content_hash:
                return UploadResult(item, error="上传响应缺少 file_path 或 content_hash")
            return UploadResult(item, file_path=file_path, content_hash=content_hash, size=size)
        except ClientError as exc:
            last_error = exc
            if _is_already_uploaded(exc):
                return UploadResult(item, error=ALREADY_UPLOADED_MESSAGE, already_uploaded=True)
            if not _is_retryable(exc) or attempt >= UPLOAD_RETRY_ATTEMPTS:
                break
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            break
        time.sleep(2**attempt)
    return UploadResult(item, error=str(last_error) if last_error else "上传失败")


def _is_retryable(exc: ClientError) -> bool:
    """判断 ClientError 是否可重试：网络层错误、HTTP 429 或 5xx。"""
    return exc.status_code is None or exc.status_code == 429 or exc.status_code >= 500


def _is_already_uploaded(exc: ClientError) -> bool:
    """按服务端稳定错误码判断是否同内容文件已存在。"""
    return exc.error_code == DUPLICATE_CONTENT_ERROR_CODE


def _print_selection_summary(summary: KbUploadSummary, console: Console) -> None:
    """打印扫描与选择预览：待上传数量及未选、不支持、其他跳过统计。"""
    selected_extensions = sorted({item.extension for item in summary.selected})
    selected_extension_text = f" ({', '.join(selected_extensions)})" if selected_extensions else ""
    not_selected = sum(1 for item in summary.skipped if item.reason in {"not-selected", "not-included", "excluded"})
    unsupported_counts = _unsupported_counts_from_skipped(summary.skipped)
    unsupported_total = sum(unsupported_counts.values())
    other_skipped = len(summary.skipped) - not_selected - unsupported_total

    console.print("上传预览")
    console.print(f"  扫描文件: {summary.scanned}")
    console.print(f"  将上传: {len(summary.selected)}{selected_extension_text}")
    if not_selected:
        console.print(f"  未选择: {not_selected}")
    if unsupported_counts:
        console.print(f"  {_format_unsupported_summary(unsupported_counts)}", markup=False)
    if other_skipped:
        console.print(f"  其他跳过: {other_skipped}")


def _unsupported_counts_from_skipped(skipped: list[SkippedFile]) -> Counter[str]:
    """按扩展名统计不支持类型文件数，无扩展名归入“无扩展名”。"""
    counts = Counter()
    for item in skipped:
        if item.reason == "unsupported":
            counts[item.path.suffix.lower() or "无扩展名"] += 1
        elif item.reason == "no-extension":
            counts["无扩展名"] += 1
    return counts


def _print_final_summary(summary: KbUploadSummary, console: Console) -> None:
    """打印上传与添加结果统计及添加失败明细。"""
    added = int((summary.add_response or {}).get("added") or 0)
    add_failed = int((summary.add_response or {}).get("failed") or 0)

    console.print("上传结果")
    console.print(f"  上传成功: {len(summary.uploaded)}")
    if summary.already_uploaded_count:
        console.print(f"  已上传过: {summary.already_uploaded_count}")
    console.print(f"  上传失败: {summary.real_upload_failed_count}")
    console.print(f"  添加成功: {added}")
    console.print(f"  添加失败: {add_failed}")

    failed_items = (summary.add_response or {}).get("failed_items") or []
    if failed_items:
        for item in failed_items:
            console.print(f"[red]添加失败:[/red] {item.get('item')} - {item.get('error')}")
