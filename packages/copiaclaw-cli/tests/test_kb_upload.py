"""CLI 知识库批量上传流程的单元测试。

用 FakeKbClient 覆盖默认扩展名筛选、并发上限与提交节流、相对源路径保留、存在性检查回退/强制上传、重复内容归类、逐文件入库、进度输出以及选择摘要格式化。"""
from __future__ import annotations

import io
import threading
import time
from collections import Counter
from concurrent.futures import Future
from pathlib import Path

import pytest
from rich.console import Console

import copiaclaw_cli.kb_upload as kb_upload_module
from copiaclaw_cli.client import ClientError
from copiaclaw_cli.config import ConfigStore, Remote
from copiaclaw_cli.kb_upload import (
    ALREADY_EXISTS_MESSAGE,
    ALREADY_UPLOADED_MESSAGE,
    DEFAULT_CONCURRENCY,
    DUPLICATE_CONTENT_ERROR_CODE,
    ExtensionOption,
    KbUploadOptions,
    KbUploadError,
    KbUploadSummary,
    LocalFile,
    MAX_CONCURRENCY,
    SkippedFile,
    _database_choices,
    _format_unsupported_summary,
    _extension_choices,
    _extension_option_label,
    _print_selection_summary,
    run_kb_upload,
    upload_files,
)


class FakeKbClient:
    """记录上传、存在性检查和入库调用，并统计最大并发上传数的假客户端。"""
    uploaded: list[str] = []
    add_payload: dict | None = None
    add_payloads: list[dict] = []
    events: list[tuple[str, str | list[str]]] = []
    exists_checks: list[str] = []
    existing_files: set[str] = set()
    active_uploads = 0
    max_active_uploads = 0
    lock = threading.Lock()

    def __init__(self, remote: Remote):
        """保存 remote，模拟真实客户端构造签名。"""
        self.remote = remote

    def __enter__(self):
        """返回自身以支持 with 语句。"""
        return self

    def __exit__(self, *_exc):
        """退出上下文时不执行额外清理。"""
        return None

    @classmethod
    def reset(cls) -> None:
        """重置类级上传记录、事件、存在性检查与并发统计。"""
        cls.uploaded = []
        cls.add_payload = None
        cls.add_payloads = []
        cls.events = []
        cls.exists_checks = []
        cls.existing_files = set()
        cls.active_uploads = 0
        cls.max_active_uploads = 0

    def discovery(self):
        """返回声明 kb_upload 能力且版本满足要求的最小 discovery 载荷。"""
        return {
            "version": "1.0.0",
            "capabilities": {"cli": {"kb_upload": True}},
        }

    def get_database(self, kb_id: str):
        """返回固定 Milvus 类型知识库元数据。"""
        return {"kb_id": kb_id, "name": "Test KB", "kb_type": "milvus"}

    def list_databases(self):
        """返回 Milvus 与 Dify 两个知识库，用于验证可上传筛选。"""
        return {
            "databases": [
                {"kb_id": "kb_1", "name": "Milvus KB", "kb_type": "milvus"},
                {"kb_id": "dify_1", "name": "Dify KB", "kb_type": "dify"},
            ]
        }

    def get_knowledge_base_types(self):
        """返回 milvus 支持文档、dify 不支持文档的类型能力表。"""
        return {
            "kb_types": {
                "milvus": {"supports_documents": True},
                "dify": {"supports_documents": False},
            }
        }

    def get_supported_file_types(self):
        """返回包含常见文档与图片扩展名的受支持类型列表。"""
        return {
            "file_types": [
                ".bmp",
                ".csv",
                ".docx",
                ".html",
                ".htm",
                ".jpeg",
                ".jpg",
                ".json",
                ".md",
                ".pdf",
                ".png",
                ".pptx",
                ".tif",
                ".tiff",
                ".txt",
                ".xls",
                ".xlsx",
            ]
        }

    def knowledge_document_exists(self, kb_id: str, filename: str) -> bool:
        """记录检查及事件后返回文件名是否位于 existing_files。"""
        with self.lock:
            type(self).exists_checks.append(filename)
            type(self).events.append(("exists", filename))
        return filename in type(self).existing_files

    def upload_knowledge_file(self, kb_id: str, path: Path):
        """在锁内统计并发峰值，短暂休眠后记录上传事件并返回对象 URL、hash 与大小。"""
        with self.lock:
            type(self).active_uploads += 1
            type(self).max_active_uploads = max(type(self).max_active_uploads, type(self).active_uploads)
        try:
            time.sleep(0.02)
            with self.lock:
                type(self).uploaded.append(path.name)
                type(self).events.append(("upload", path.name))
            return {
                "file_path": f"minio://knowledgebases/{kb_id}/upload/{path.name}",
                "content_hash": f"hash-{path.name}",
                "size": path.stat().st_size,
            }
        finally:
            with self.lock:
                type(self).active_uploads -= 1

    def add_uploaded_documents(self, kb_id: str, items: list[str], params: dict):
        """记录每次入库载荷与事件，合并 items 及 hash/大小/源路径参数并返回成功。"""
        payload = {"kb_id": kb_id, "items": list(items), "params": params}
        item_names = [item.rsplit("/", 1)[-1] for item in items]
        with self.lock:
            type(self).add_payloads.append(payload)
            type(self).events.append(("add", item_names))
            if type(self).add_payload is None:
                type(self).add_payload = {
                    "kb_id": kb_id,
                    "items": list(items),
                    "params": {
                        "content_type": params.get("content_type"),
                        "content_hashes": dict(params.get("content_hashes") or {}),
                        "file_sizes": dict(params.get("file_sizes") or {}),
                        "source_paths": dict(params.get("source_paths") or {}),
                    },
                }
            else:
                type(self).add_payload["items"].extend(items)
                type(self).add_payload["params"]["content_hashes"].update(params.get("content_hashes") or {})
                type(self).add_payload["params"]["file_sizes"].update(params.get("file_sizes") or {})
                type(self).add_payload["params"]["source_paths"].update(params.get("source_paths") or {})
        return {"status": "success", "added": len(items), "failed": 0, "items": [], "failed_items": []}


def _console():
    """创建写入内存缓冲区且非终端模式的 Console。"""
    return Console(file=io.StringIO(), force_terminal=False)


def _store(tmp_path: Path) -> ConfigStore:
    """创建临时配置存储并写入已登录 local remote 的测试 API Key。"""
    store = ConfigStore(tmp_path / "config.toml")
    config = store.load()
    remote = config.get_remote("local")
    remote.api_key = "yxkey_test"
    store.save(config)
    return store


def test_kb_upload_default_include_excludes_structured_and_presentation_files(tmp_path):
    """验证默认仅上传 md/txt/docx/html/htm，排除结构化表格、幻灯片与 PDF 文件。"""
    FakeKbClient.reset()
    for name in [
        "a.md",
        "b.txt",
        "c.docx",
        "d.html",
        "e.htm",
        "f.json",
        "g.csv",
        "h.xls",
        "i.xlsx",
        "j.pptx",
        "k.pdf",
    ]:
        (tmp_path / name).write_text("demo", encoding="utf-8")

    run_kb_upload(
        _store(tmp_path),
        None,
        KbUploadOptions(path=tmp_path, kb_id="kb_1", yes=True, concurrency=2),
        _console(),
        client_factory=FakeKbClient,
    )

    assert sorted(FakeKbClient.uploaded) == ["a.md", "b.txt", "c.docx", "d.html", "e.htm"]
    assert FakeKbClient.add_payload is not None
    assert len(FakeKbClient.add_payload["items"]) == 5


def test_kb_upload_default_concurrency_is_10():
    """验证 KbUploadOptions 默认并发为 10。"""
    assert KbUploadOptions(path=Path(".")).concurrency == DEFAULT_CONCURRENCY == 10


def test_kb_upload_allows_concurrency_300(tmp_path):
    """验证并发达到上限 300 时上传仍正常完成。"""
    FakeKbClient.reset()
    (tmp_path / "note.md").write_text("demo", encoding="utf-8")

    run_kb_upload(
        _store(tmp_path),
        None,
        KbUploadOptions(path=tmp_path, kb_id="kb_1", yes=True, concurrency=MAX_CONCURRENCY),
        _console(),
        client_factory=FakeKbClient,
    )

    assert FakeKbClient.uploaded == ["note.md"]


def test_kb_upload_rejects_concurrency_above_300(tmp_path):
    """验证并发超过 300 时抛出带范围提示的 KbUploadError。"""
    (tmp_path / "note.md").write_text("demo", encoding="utf-8")

    with pytest.raises(KbUploadError, match="1 到 300"):
        run_kb_upload(
            _store(tmp_path),
            None,
            KbUploadOptions(path=tmp_path, kb_id="kb_1", yes=True, concurrency=MAX_CONCURRENCY + 1),
            _console(),
            client_factory=FakeKbClient,
        )


def test_kb_upload_preserves_relative_source_paths(tmp_path):
    """验证上传后入库参数保留相对源路径映射。"""
    FakeKbClient.reset()
    docs_dir = tmp_path / "docs" / "guide"
    docs_dir.mkdir(parents=True)
    (docs_dir / "intro.md").write_text("intro", encoding="utf-8")
    (tmp_path / "root.txt").write_text("root", encoding="utf-8")

    run_kb_upload(
        _store(tmp_path),
        None,
        KbUploadOptions(path=tmp_path, kb_id="kb_1", yes=True, concurrency=2),
        _console(),
        client_factory=FakeKbClient,
    )

    assert FakeKbClient.add_payload is not None
    source_paths = FakeKbClient.add_payload["params"]["source_paths"]
    assert source_paths == {
        "minio://knowledgebases/kb_1/upload/intro.md": "docs/guide/intro.md",
        "minio://knowledgebases/kb_1/upload/root.txt": "root.txt",
    }


def test_kb_upload_without_kb_id_selects_only_uploadable_database(tmp_path):
    """验证省略 kb_id 时只选择支持文档上传的知识库。"""
    FakeKbClient.reset()
    (tmp_path / "note.md").write_text("demo", encoding="utf-8")

    run_kb_upload(
        _store(tmp_path),
        None,
        KbUploadOptions(path=tmp_path, yes=True, concurrency=2),
        _console(),
        client_factory=FakeKbClient,
    )

    assert FakeKbClient.add_payload is not None
    assert FakeKbClient.add_payload["kb_id"] == "kb_1"
    assert FakeKbClient.add_payload["items"] == ["minio://knowledgebases/kb_1/upload/note.md"]


def test_kb_upload_include_ext_allows_non_default_supported_types(tmp_path):
    """验证 --include-ext 可上传默认排除但服务端支持的 xlsx/pptx。"""
    FakeKbClient.reset()
    (tmp_path / "data.xlsx").write_text("demo", encoding="utf-8")
    (tmp_path / "slides.pptx").write_text("demo", encoding="utf-8")
    (tmp_path / "note.md").write_text("demo", encoding="utf-8")

    run_kb_upload(
        _store(tmp_path),
        None,
        KbUploadOptions(path=tmp_path, kb_id="kb_1", yes=True, concurrency=2, include_ext="xlsx,pptx"),
        _console(),
        client_factory=FakeKbClient,
    )

    assert sorted(FakeKbClient.uploaded) == ["data.xlsx", "slides.pptx"]


def test_kb_upload_limits_upload_concurrency(tmp_path):
    """验证并发上传实际同时活跃数不超过配置值且确实并行。"""
    FakeKbClient.reset()
    for index in range(6):
        (tmp_path / f"{index}.md").write_text("demo", encoding="utf-8")

    run_kb_upload(
        _store(tmp_path),
        None,
        KbUploadOptions(path=tmp_path, kb_id="kb_1", yes=True, concurrency=2),
        _console(),
        client_factory=FakeKbClient,
    )

    assert FakeKbClient.max_active_uploads <= 2
    assert FakeKbClient.max_active_uploads > 1


def test_upload_files_limits_pending_submissions(monkeypatch, tmp_path):
    """验证上传调度在等待前最多只提交 concurrency 个任务。"""
    FakeKbClient.reset()
    files = []
    for index in range(5):
        path = tmp_path / f"{index}.md"
        path.write_text("demo", encoding="utf-8")
        files.append(LocalFile(path, path.name, ".md", path.stat().st_size))

    state = {"wait_started": False, "submitted_before_wait": 0}

    class TrackingExecutor:
        """用同步 Future 记录 submit 时机的假线程池执行器。"""
        def __init__(self, max_workers: int):
            """保存 max_workers。"""
            self.max_workers = max_workers

        def __enter__(self):
            """返回自身以支持 with 语句。"""
            return self

        def __exit__(self, *_exc):
            """退出上下文时不执行额外清理。"""
            return None

        def submit(self, fn, item):
            """在首次 wait 前统计提交数，并立即用 fn(item) 结果完成 Future。"""
            if not state["wait_started"]:
                state["submitted_before_wait"] += 1
            future = Future()
            future.set_result(fn(item))
            return future

        def shutdown(self, wait=True, cancel_futures=False):
            """接受显式 shutdown 调用，记录参数以满足执行器清理契约。"""
            del wait, cancel_futures

    def tracking_wait(pending, *, return_when):
        """断言 return_when 为 FIRST_COMPLETED，标记已进入等待并返回一个已完成任务。"""
        assert return_when == kb_upload_module.FIRST_COMPLETED
        state["wait_started"] = True
        completed = {next(iter(pending))}
        return completed, set(pending) - completed

    monkeypatch.setattr(kb_upload_module, "ThreadPoolExecutor", TrackingExecutor)
    monkeypatch.setattr(kb_upload_module, "wait", tracking_wait)

    uploaded, failed, add_response = upload_files(
        Remote(name="local", url="http://localhost", api_key="yxkey_test"),
        FakeKbClient,
        "kb_1",
        files,
        concurrency=2,
        console=_console(),
    )

    assert len(uploaded) == 5
    assert failed == []
    assert add_response is not None
    assert state["submitted_before_wait"] == 2


def test_kb_upload_treats_duplicate_content_as_already_uploaded(tmp_path):
    """验证远端返回重复内容错误时归类为已上传过而非真实上传失败。"""
    class DuplicateContentClient(FakeKbClient):
        """上传固定抛出重复内容 ClientError 的假客户端。"""
        def upload_knowledge_file(self, kb_id: str, path: Path):
            """抛出带稳定 duplicate_content 错误码的 409 ClientError。"""
            raise ClientError(ALREADY_UPLOADED_MESSAGE, error_code=DUPLICATE_CONTENT_ERROR_CODE, status_code=409)

    FakeKbClient.reset()
    (tmp_path / "note.md").write_text("demo", encoding="utf-8")
    buffer = io.StringIO()
    console = Console(file=buffer, force_terminal=False)

    summary = run_kb_upload(
        _store(tmp_path),
        None,
        KbUploadOptions(path=tmp_path, kb_id="kb_1", yes=True, concurrency=2),
        console,
        client_factory=DuplicateContentClient,
    )

    assert summary.uploaded == []
    assert summary.already_uploaded_count == 1
    assert summary.real_upload_failed_count == 0
    assert summary.add_failed_count == 0
    output = buffer.getvalue()
    assert "已上传过: 1" in output
    assert "上传失败: 0" in output


def test_kb_upload_skips_existing_relative_path_before_upload(tmp_path):
    """验证存在性检查命中相对路径时在上传前跳过，并计入已上传过且记录原因。"""
    FakeKbClient.reset()
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "existing.md").write_text("existing", encoding="utf-8")
    (docs_dir / "new.md").write_text("new", encoding="utf-8")
    FakeKbClient.existing_files = {"docs/existing.md"}

    summary = run_kb_upload(
        _store(tmp_path),
        None,
        KbUploadOptions(path=tmp_path, kb_id="kb_1", yes=True, concurrency=2),
        _console(),
        client_factory=FakeKbClient,
    )

    assert sorted(FakeKbClient.exists_checks) == ["docs/existing.md", "docs/new.md"]
    assert FakeKbClient.uploaded == ["new.md"]
    assert FakeKbClient.add_payload is not None
    assert FakeKbClient.add_payload["params"]["source_paths"] == {
        "minio://knowledgebases/kb_1/upload/new.md": "docs/new.md"
    }
    assert summary.already_uploaded_count == 1
    assert summary.upload_failed[0].error == ALREADY_EXISTS_MESSAGE
    assert ("upload", "existing.md") not in FakeKbClient.events


def test_kb_upload_falls_back_to_upload_when_exists_check_fails(tmp_path):
    """验证存在性检查请求失败时回退为直接上传而不是中断整个批次。"""
    class ExistsCheckFailedClient(FakeKbClient):
        """存在性检查固定抛出 404 ClientError 的假客户端。"""
        def knowledge_document_exists(self, kb_id: str, filename: str) -> bool:
            """记录检查事件后抛出 404 ClientError。"""
            with self.lock:
                type(self).exists_checks.append(filename)
                type(self).events.append(("exists-error", filename))
            raise ClientError("exists endpoint unavailable", status_code=404)

    FakeKbClient.reset()
    (tmp_path / "note.md").write_text("demo", encoding="utf-8")

    summary = run_kb_upload(
        _store(tmp_path),
        None,
        KbUploadOptions(path=tmp_path, kb_id="kb_1", yes=True, concurrency=2),
        _console(),
        client_factory=ExistsCheckFailedClient,
    )

    assert FakeKbClient.exists_checks == ["note.md"]
    assert FakeKbClient.uploaded == ["note.md"]
    assert summary.already_uploaded_count == 0
    assert summary.add_response is not None
    assert summary.add_response["added"] == 1


def test_kb_upload_force_upload_file_skips_exists_check(tmp_path):
    """验证 force_upload_file 跳过存在性检查并直接上传同名文件。"""
    FakeKbClient.reset()
    (tmp_path / "note.md").write_text("demo", encoding="utf-8")
    FakeKbClient.existing_files = {"note.md"}

    summary = run_kb_upload(
        _store(tmp_path),
        None,
        KbUploadOptions(path=tmp_path, kb_id="kb_1", yes=True, concurrency=2, force_upload_file=True),
        _console(),
        client_factory=FakeKbClient,
    )

    assert FakeKbClient.exists_checks == []
    assert FakeKbClient.uploaded == ["note.md"]
    assert summary.already_uploaded_count == 0
    assert summary.add_response is not None
    assert summary.add_response["added"] == 1


def test_kb_upload_adds_each_document_after_its_upload(tmp_path):
    """验证每个文件上传后立即单独入库，且上传先于对应入库事件。"""
    FakeKbClient.reset()
    for index in range(5):
        (tmp_path / f"{index}.md").write_text("demo", encoding="utf-8")

    summary = run_kb_upload(
        _store(tmp_path),
        None,
        KbUploadOptions(path=tmp_path, kb_id="kb_1", yes=True, concurrency=2),
        _console(),
        client_factory=FakeKbClient,
    )

    added_names = [[item.rsplit("/", 1)[-1] for item in payload["items"]] for payload in FakeKbClient.add_payloads]
    assert all(len(items) == 1 for items in added_names)
    assert sorted(item for items in added_names for item in items) == [f"{index}.md" for index in range(5)]
    for index in range(5):
        name = f"{index}.md"
        upload_index = FakeKbClient.events.index(("upload", name))
        add_index = FakeKbClient.events.index(("add", [name]))
        assert upload_index < add_index
    assert summary.add_response is not None
    assert summary.add_response["added"] == 5


def test_upload_files_uses_log_progress_for_non_tty_console(tmp_path):
    """验证非 TTY Console 使用日志式进度行且不含勾选符号。"""
    FakeKbClient.reset()
    files = []
    for index in range(3):
        path = tmp_path / f"{index}.md"
        path.write_text("demo", encoding="utf-8")
        files.append(LocalFile(path, path.name, ".md", path.stat().st_size))
    buffer = io.StringIO()
    console = Console(file=buffer, force_terminal=False)

    uploaded, failed, add_response = upload_files(
        Remote(name="local", url="http://localhost", api_key="yxkey_test"),
        FakeKbClient,
        "kb_1",
        files,
        concurrency=2,
        console=console,
    )

    output = buffer.getvalue()
    assert len(uploaded) == 3
    assert failed == []
    assert add_response is not None
    assert add_response["added"] == 3
    assert "处理进度: 3/3" in output
    assert "✓" not in output


def test_upload_files_uses_progress_bar_for_tty_console(tmp_path):
    """验证 TTY Console 使用进度条而不是逐行日志且不泄露文件名。"""
    FakeKbClient.reset()
    files = []
    for index in range(3):
        path = tmp_path / f"{index}.md"
        path.write_text("demo", encoding="utf-8")
        files.append(LocalFile(path, path.name, ".md", path.stat().st_size))
    buffer = io.StringIO()
    console = Console(file=buffer, force_terminal=True, color_system=None, width=100)

    uploaded, failed, add_response = upload_files(
        Remote(name="local", url="http://localhost", api_key="yxkey_test"),
        FakeKbClient,
        "kb_1",
        files,
        concurrency=2,
        console=console,
    )

    output = buffer.getvalue()
    assert len(uploaded) == 3
    assert failed == []
    assert add_response is not None
    assert add_response["added"] == 3
    assert "处理进度" in output
    assert "处理进度:" not in output
    assert "0.md" not in output


def test_database_choices_use_labels_without_numbering():
    """验证数据库选项标题为标签式展示而非编号，value 为索引。"""
    choices = _database_choices(
        [
            {"kb_id": "kb_1", "name": "Alpha", "kb_type": "milvus"},
            {"kb_id": "kb_2", "name": "Beta", "kb_type": "milvus"},
        ]
    )

    assert choices[0].title == "Alpha  [milvus]  kb_1"
    assert choices[0].value == 0
    assert choices[1].title == "Beta  [milvus]  kb_2"
    assert choices[1].value == 1
    assert "1" not in str(choices[0].title).split("Alpha", 1)[0]


def test_extension_choices_show_counts_and_default_selection():
    """验证扩展名选项展示计数、勾选状态与默认选中集合，标签省略前导点。"""
    choices = _extension_choices(
        [
            ExtensionOption(".html", 101),
            ExtensionOption(".md", 165),
            ExtensionOption(".txt", 2),
            ExtensionOption(".json", 9),
        ],
        selected_extensions={".html", ".md", ".txt"},
    )

    assert [choice.title for choice in choices] == ["html (101)", "md (165)", "txt (2)", "json (9)"]
    assert [choice.value for choice in choices] == [".html", ".md", ".txt", ".json"]
    assert [choice.checked for choice in choices] == [True, True, True, False]
    assert _extension_option_label(ExtensionOption(".tar.gz", 3)) == "tar.gz (3)"


def test_unsupported_summary_truncates_extensions_without_per_extension_counts():
    """验证不支持扩展名摘要按数量降序截断并聚合总数，不逐类列出计数。"""
    summary = _format_unsupported_summary(
        Counter(
            {
                ".py": 100,
                ".json": 90,
                ".js": 80,
                ".ts": 70,
                ".map": 60,
                ".css": 50,
                ".yaml": 40,
                ".lock": 30,
                ".mjs": 20,
                ".cjs": 10,
            }
        )
    )

    assert summary == "不支持: 550 (.py, .json, .js, .ts, .map, .css, .yaml, .lock, 等 2 类)"
    assert ".py 100" not in summary
    assert ".json 90" not in summary


def test_selection_summary_shows_compact_selected_type_summary(tmp_path):
    """验证选择摘要只展示紧凑的数量与类型概览，不输出逐文件勾选清单。"""
    selected = [LocalFile(tmp_path / "a.md", "a.md", ".md", 4)]
    skipped = [
        SkippedFile(tmp_path / "b.json", "b.json", "not-included"),
        SkippedFile(tmp_path / "c.py", "c.py", "unsupported"),
    ]
    buffer = io.StringIO()
    console = Console(file=buffer, force_terminal=False)

    _print_selection_summary(KbUploadSummary(scanned=3, selected=selected, skipped=skipped), console)

    output = buffer.getvalue()
    assert "  扫描文件: 3" in output
    assert "  将上传: 1 (.md)" in output
    assert "  未选择: 1" in output
    assert "  不支持: 1 (.py)" in output
    assert "文件类型:" not in output
    assert "[x]" not in output
    assert "[ ]" not in output

def test_kb_upload_does_not_classify_legacy_message_without_error_code(tmp_path):
    """仅有旧英文文案而缺少稳定错误码时，不误判为重复上传成功。"""
    class LegacyMessageClient(FakeKbClient):
        """上传固定抛出无 error_code 的旧文案 ClientError。"""
        def upload_knowledge_file(self, kb_id: str, path: Path):
            """抛出仅含英文文案的 400 错误。"""
            raise ClientError(ALREADY_UPLOADED_MESSAGE, status_code=400)

    path = tmp_path / "note.md"
    path.write_text("demo", encoding="utf-8")
    local_file = LocalFile(path, path.name, ".md", path.stat().st_size)

    uploaded, failed, add_response = upload_files(
        Remote(name="local", url="http://localhost", api_key="yxkey_test"),
        LegacyMessageClient,
        "kb_1",
        [local_file],
        concurrency=1,
        console=_console(),
    )

    assert uploaded == []
    assert len(failed) == 1
    assert failed[0].already_uploaded is False
    assert add_response is None


def test_upload_files_cancellation_does_not_wait_for_inflight_tasks(monkeypatch, tmp_path):
    """验证 KeyboardInterrupt 会取消排队任务并以 wait=False 关闭线程池，避免阻塞返回。"""
    shutdown_calls = []

    class BlockingExecutor:
        """提交未完成 Future 并在 shutdown 时记录参数的假执行器。"""
        def __init__(self, max_workers: int):
            """保存并发上限。"""
            self.max_workers = max_workers

        def submit(self, fn, item):
            """返回未完成 Future，模拟在途上传。"""
            del fn, item
            return Future()

        def shutdown(self, wait=True, cancel_futures=False):
            """记录关闭参数而不等待线程。"""
            shutdown_calls.append((wait, cancel_futures))

    def raise_interrupt(*_args, **_kwargs):
        """模拟用户 Ctrl+C 中断等待。"""
        raise KeyboardInterrupt

    monkeypatch.setattr(kb_upload_module, "ThreadPoolExecutor", BlockingExecutor)
    monkeypatch.setattr(kb_upload_module, "wait", raise_interrupt)
    path = tmp_path / "note.md"
    path.write_text("demo", encoding="utf-8")
    local_file = LocalFile(path, path.name, ".md", path.stat().st_size)

    with pytest.raises(KbUploadError, match="已取消上传队列"):
        upload_files(
            Remote(name="local", url="http://localhost", api_key="yxkey_test"),
            FakeKbClient,
            "kb_1",
            [local_file],
            concurrency=1,
            console=_console(),
        )

    assert shutdown_calls == [(False, True)]
