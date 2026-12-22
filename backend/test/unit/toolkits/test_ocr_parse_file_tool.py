"""ocr_parse_file 内置工具的单元契约测试。覆盖沙盒文件解析并写出 Markdown 到 outputs、默认/显式/disable OCR 引擎解析、输入路径边界与目录拒绝，以及预览截断与返回摘要字段。"""
from __future__ import annotations

from types import SimpleNamespace
from pathlib import Path

import pytest

from copiaclaw.services import ocr_service
from copiaclaw.agents.toolkits.buildin import tools as buildin_tools
from copiaclaw.agents.toolkits.buildin.tools import ocr_parse_file

pytestmark = pytest.mark.unit


def _patch_sandbox_backend(monkeypatch: pytest.MonkeyPatch, files: dict[str, bytes]):
    """将内置工具使用的 ProvisionerSandboxBackend 替换为基于内存文件表的 fake，并返回该文件表。"""
    class FakeBackend:
        """内存态沙盒后端替身，模拟授权文件下载、存在性检查与上传。"""
        def __init__(self, **kwargs):
            """断言按缺少工作目录时自动创建的方式构造，并保存 scope 参数。"""
            assert kwargs["create_if_missing"] is True
            self.scope = kwargs

        def download_authorized_file_to_path(self, path, target_path, max_bytes):
            """按内存路径查找文件、检查大小上限并写入目标临时路径。"""
            if path not in files:
                raise ValueError("not a regular file")
            content = files[path]
            assert len(content) <= max_bytes
            Path(target_path).write_bytes(content)
            return len(content)

        def regular_file_exists(self, path):
            """按内存文件表判断路径是否存在。"""
            return path in files

        def upload_authorized_file_from_path(self, path, source_path):
            """读取本地文件字节写入内存路径表。"""
            files[path] = Path(source_path).read_bytes()

    monkeypatch.setattr(buildin_tools, "ProvisionerSandboxBackend", FakeBackend, raising=False)
    return files


def _runtime(
    *,
    thread_id: str = "thread-1",
    uid: str = "user-1",
) -> SimpleNamespace:
    """构造带 configurable、context 与 state 的 ToolRuntime 替身，提供线程、用户与 Workdir 字段。"""
    configurable = {
        "thread_id": thread_id,
        "runtime_scope_id": thread_id,
        "workdir_relative_path": "projects/11111111-1111-4111-8111-111111111111",
        "workdir_path": "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111",
        "uid": uid,
    }
    return SimpleNamespace(
        config={"configurable": configurable},
        context=SimpleNamespace(
            thread_id=thread_id,
            runtime_scope_id=thread_id,
            workdir_relative_path="projects/11111111-1111-4111-8111-111111111111",
            workdir_path="/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111",
            uid=uid,
        ),
        state={},
    )


@pytest.mark.asyncio
async def test_ocr_parse_file_writes_markdown_to_outputs(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """解析沙盒图片后将 Markdown 写入 outputs/ocr/scan.md，返回路径、字符数、截断预览，并以临时文件传递源文件。"""
    monkeypatch.setenv("COPIACLAW_USER_DATA_DIR", str(tmp_path / "threads"))
    _mock_system_options(monkeypatch)

    def resolve_engine(engine_id, default_engine):
        """忽略默认值直接返回显式引擎 ID。"""
        del default_engine
        return engine_id

    monkeypatch.setattr(ocr_service, "resolve_ocr_engine_id", resolve_engine)
    thread_id = "thread-1"
    uid = "user-1"
    source_virtual_path = "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/scan.png"
    sandbox_files = _patch_sandbox_backend(monkeypatch, {source_virtual_path: b"fake image"})
    captured: dict[str, object] = {}

    async def fake_parse_document(source: str, params: dict | None = None, db=None) -> str:
        """记录解析源路径与参数并返回超长 OCR 文本以触发预览截断。"""
        del db
        captured["source"] = source
        captured["params"] = params
        return "识别结果\n" + ("长文本" * 500)

    monkeypatch.setattr(ocr_service, "parse_document", fake_parse_document)

    result = await ocr_parse_file.coroutine(
        file_path=source_virtual_path,
        ocr_engine="mineru_ocr",
        runtime=_runtime(thread_id=thread_id, uid=uid),
    )

    output_virtual_path = "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/outputs/ocr/scan.md"
    assert sandbox_files[output_virtual_path].decode("utf-8").startswith("识别结果")
    assert result["source_path"] == source_virtual_path
    assert result["parsed_path"] == output_virtual_path
    assert result["ocr_engine"] == "mineru_ocr"
    assert result["char_count"] == len(sandbox_files[output_virtual_path].decode("utf-8"))
    assert result["truncated"] is True
    assert len(result["preview"]) <= 1200
    assert Path(str(captured["source"])).suffix == ".png"
    assert captured["params"] == {"ocr_engine": "mineru_ocr"}


@pytest.mark.asyncio
async def test_ocr_parse_file_uses_default_engine(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """未指定 ocr_engine 时读取系统默认引擎并传给解析服务。"""
    monkeypatch.setenv("COPIACLAW_USER_DATA_DIR", str(tmp_path / "threads"))
    _mock_system_options(monkeypatch)

    def resolve_engine(engine_id, default_engine):
        """断言引擎为空并验证默认引擎为 rapid_ocr。"""
        assert engine_id is None
        assert default_engine == "rapid_ocr"
        return "rapid_ocr"

    monkeypatch.setattr(ocr_service, "resolve_ocr_engine_id", resolve_engine)
    thread_id = "thread-1"
    uid = "user-1"
    source_virtual_path = "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/uploads/upload.pdf"
    _patch_sandbox_backend(monkeypatch, {source_virtual_path: b"fake pdf"})
    captured: dict[str, object] = {}

    async def fake_parse_document(source: str, params: dict | None = None, db=None) -> str:
        """记录解析参数并返回固定 OCR 内容。"""
        del source, db
        captured["params"] = params
        return "OCR content"

    monkeypatch.setattr(ocr_service, "parse_document", fake_parse_document)

    result = await ocr_parse_file.coroutine(
        file_path=source_virtual_path,
        runtime=_runtime(thread_id=thread_id, uid=uid),
    )

    assert result["ocr_engine"] == "rapid_ocr"
    assert captured["params"] == {"ocr_engine": "rapid_ocr"}


@pytest.mark.asyncio
async def test_ocr_parse_file_accepts_disable_for_pdf(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """PDF 显式指定 disable 时保留该值并透传给解析服务。"""
    monkeypatch.setenv("COPIACLAW_USER_DATA_DIR", str(tmp_path / "threads"))
    _mock_system_options(monkeypatch)
    thread_id = "thread-1"
    uid = "user-1"
    source_virtual_path = "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/uploads/text-layer.pdf"
    _patch_sandbox_backend(monkeypatch, {source_virtual_path: b"fake pdf"})
    captured: dict[str, object] = {}

    async def fake_parse_document(source: str, params: dict | None = None, db=None) -> str:
        """记录解析参数并返回固定文本层内容。"""
        del source, db
        captured["params"] = params
        return "PDF text layer"

    monkeypatch.setattr(ocr_service, "parse_document", fake_parse_document)

    result = await ocr_parse_file.coroutine(
        file_path=source_virtual_path,
        ocr_engine="disable",
        runtime=_runtime(thread_id=thread_id, uid=uid),
    )

    assert result["ocr_engine"] == "disable"
    assert captured["params"] == {"ocr_engine": "disable"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "file_path",
    [
        "/etc/passwd",
        "/home/gem/user-data/../secrets.png",
    ],
)
async def test_ocr_parse_file_rejects_path_outside_user_data(
    tmp_path, monkeypatch: pytest.MonkeyPatch, file_path: str
) -> None:
    """不在用户可见范围或含 .. 穿越的路径被拒绝并抛出 ValueError。"""
    monkeypatch.setenv("COPIACLAW_USER_DATA_DIR", str(tmp_path / "threads"))
    _mock_system_options(monkeypatch)

    with pytest.raises(ValueError, match="只允许解析"):
        await ocr_parse_file.coroutine(file_path=file_path, runtime=_runtime())


@pytest.mark.asyncio
async def test_ocr_parse_file_rejects_directory(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """目标路径不是普通文件时抛出不存在或非普通文件错误。"""
    monkeypatch.setenv("COPIACLAW_USER_DATA_DIR", str(tmp_path / "threads"))
    _mock_system_options(monkeypatch)
    thread_id = "thread-1"
    uid = "user-1"
    dir_virtual_path = "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/directory"
    _patch_sandbox_backend(monkeypatch, {})

    with pytest.raises(ValueError, match="不存在或不是普通文件"):
        await ocr_parse_file.coroutine(file_path=dir_virtual_path, runtime=_runtime(thread_id=thread_id, uid=uid))


def _mock_system_options(monkeypatch: pytest.MonkeyPatch) -> None:
    """patch Option.get 返回默认 OCR 引擎配置，隔离系统选项数据库读取。"""
    from copiaclaw.config.options import Option, system_options

    async def get_options(option, _db=None):
        """校验请求的选项为 system_options 并返回默认引擎字典。"""
        assert option is system_options
        return {"default_ocr_engine": "rapid_ocr"}

    monkeypatch.setattr(Option, "get", get_options)
