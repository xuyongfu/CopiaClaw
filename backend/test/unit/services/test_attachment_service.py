"""附件服务单元测试：覆盖临时附件上传与过期清理、解析方式校验、临时附件解析与确认落盘、元数据与工作区事务回滚、重名隔离及删除占用约束。"""
from __future__ import annotations

import io
import os
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
import pytest

os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ.setdefault(
    "COPIACLAW_RUNTIME_DIR", os.path.join(os.environ.get("CLAUDE_JOB_DIR", tempfile.gettempdir()), "copiaclaw-test-saves")
)

from copiaclaw.agents.backends.paths import workdir_scope_from_runtime_path
from copiaclaw.services import attachment_service as service
from copiaclaw.services import workdir_service

pytestmark = pytest.mark.unit


class FakeUpload:
    """最小上传文件替身：支持 seek/read 分块读取内存字节。"""
    def __init__(self, filename: str, content: bytes, content_type: str | None = None):
        """保存文件名、内容类型与字节内容并初始化读取偏移。"""
        self.filename = filename
        self.content_type = content_type
        self._content = content
        self._offset = 0

    async def seek(self, offset: int) -> None:
        """设置当前读取偏移。"""
        self._offset = offset

    async def read(self, size: int = -1) -> bytes:
        """从当前偏移读取指定大小字节，支持负值读取剩余内容。"""
        if self._offset >= len(self._content):
            return b""
        end = len(self._content) if size < 0 else min(len(self._content), self._offset + size)
        chunk = self._content[self._offset : end]
        self._offset = end
        return chunk


class FakeMinioClient:
    """内存 MinIO 客户端替身：记录对象、上传、删除与元数据查询结果，供附件服务测试使用。"""
    KB_BUCKETS = {"documents": "knowledgebases"}

    def __init__(self):
        """初始化对象存储、上传记录、删除记录与元数据列表。"""
        self.objects: dict[tuple[str, str], bytes] = {}
        self.uploads: list[dict] = []
        self.deleted: list[tuple[str, str]] = []
        self.deleted_prefixes: list[tuple[str, str]] = []
        self.object_metadata: list[dict] = []

    async def aupload_file(self, bucket_name: str, object_name: str, data: bytes, content_type: str | None = None):
        """保存对象字节并记录上传参数，返回含访问地址的对象描述。"""
        self.objects[(bucket_name, object_name)] = data
        self.uploads.append(
            {
                "bucket_name": bucket_name,
                "object_name": object_name,
                "data": data,
                "content_type": content_type,
            }
        )
        return SimpleNamespace(
            bucket_name=bucket_name,
            object_name=object_name,
            url=f"http://minio:9000/{bucket_name}/{object_name}",
        )

    async def adownload_file(self, bucket_name: str, object_name: str) -> bytes:
        """读取指定对象字节；对象缺失时抛出服务层 StorageError。"""
        try:
            return self.objects[(bucket_name, object_name)]
        except KeyError as exc:
            raise service.StorageError("missing object") from exc

    async def adownload_response(self, bucket_name: str, object_name: str):
        """返回支持 read/close/release_conn 的响应包装，缺失对象时抛出 StorageError。"""
        try:
            content = self.objects[(bucket_name, object_name)]
        except KeyError as exc:
            raise service.StorageError("missing object") from exc

        class Response:
            """内存对象下载响应替身，模拟底层连接的流式读取与释放接口。"""
            def __init__(self):
                """基于对象字节创建内存字节流。"""
                self.stream = io.BytesIO(content)

            def read(self, size):
                """从响应流读取指定大小字节。"""
                return self.stream.read(size)

            def close(self):
                """空实现，模拟关闭下载响应。"""
                return None

            def release_conn(self):
                """空实现，模拟归还连接。"""
                return None

        return Response()

    async def adelete_file(self, bucket_name: str, object_name: str) -> bool:
        """删除指定对象并记录删除调用。"""
        self.objects.pop((bucket_name, object_name), None)
        self.deleted.append((bucket_name, object_name))
        return True

    async def adelete_objects_by_prefix(self, bucket_name: str, prefix: str) -> int:
        """按前缀批量删除对象并记录前缀清理调用，返回删除数量。"""
        keys = [key for key in self.objects if key[0] == bucket_name and key[1].startswith(prefix)]
        for key in keys:
            self.objects.pop(key)
        self.deleted_prefixes.append((bucket_name, prefix))
        return len(keys)

    async def alist_object_metadata(self, bucket_name: str, prefix: str) -> list[dict]:
        """返回预置的对象元数据列表，忽略入参过滤条件。"""
        del bucket_name, prefix
        return list(self.object_metadata)


@dataclass
class FakeConversation:
    """会话数据模型替身，提供附件流程所需的默认字段。"""
    id: int = 1
    uid: str = "user-1"
    agent_id: str = "agent-1"
    status: str = "active"
    extra_metadata: dict | None = None


class FakeConversationRepository:
    """内存会话仓库替身：保存会话与附件列表，支持添加、查询、锁定和移除附件。"""
    def __init__(self, db):
        """创建默认会话并初始化附件列表。"""
        self.conversation = FakeConversation()
        self.attachments: list[dict] = []

    async def get_conversation_by_thread_id(self, thread_id: str):
        """返回预置会话，忽略线程标识。"""
        return self.conversation

    async def add_attachment(self, conversation_id: int, attachment_info: dict):
        """追加单条附件记录并返回该记录。"""
        self.attachments.append(attachment_info)
        return attachment_info

    async def add_attachments(self, conversation_id: int, attachment_infos: list[dict]):
        """批量追加附件记录并返回列表。"""
        self.attachments.extend(attachment_infos)
        return attachment_infos

    async def get_attachments(self, conversation_id: int):
        """返回附件列表的浅拷贝。"""
        return list(self.attachments)

    async def lock_attachments(self, conversation_id: int):
        """返回当前附件列表，模拟锁定读取。"""
        return list(self.attachments)

    async def remove_attachment(self, conversation_id: int, file_id: str):
        """按 file_id 移除附件并返回是否实际删除。"""
        before = len(self.attachments)
        self.attachments = [item for item in self.attachments if item.get("file_id") != file_id]
        return len(self.attachments) != before


class FakeDB:
    """事务会话替身：仅统计 commit 与 rollback 调用次数。"""
    def __init__(self):
        """初始化提交与回滚计数。"""
        self.commit_count = 0
        self.rollback_count = 0

    async def commit(self):
        """记录一次提交。"""
        self.commit_count += 1

    async def rollback(self):
        """记录一次回滚。"""
        self.rollback_count += 1


class FailingCommitDB(FakeDB):
    """提交必失败的会话替身，用于验证回滚与补偿清理。"""
    async def commit(self):
        """记录提交尝试后抛出异常以模拟提交失败。"""
        self.commit_count += 1
        raise RuntimeError("commit failed")


class EmptyAgentRunRequestRepository:
    """默认的 AgentRunRequest 仓库替身：查询请求返回不存在。"""
    def __init__(self, db):
        """接收并忽略数据库会话。"""
        del db

    async def get_by_request_id(self, request_id: str):
        """返回 None，表示无排队或关联请求。"""
        del request_id
        return None


class EmptyAgentRunRepository:
    """默认的 AgentRun 仓库替身：查询线程活动 Run 返回不存在。"""
    def __init__(self, db):
        """接收并忽略数据库会话。"""
        del db

    async def get_active_run_by_thread_for_user(self, **kwargs):
        """返回 None，表示线程无活动 Run。"""
        del kwargs
        return None


@pytest.fixture(autouse=True)
def stub_attachment_usage_checks(monkeypatch: pytest.MonkeyPatch):
    """自动替换附件使用检查相关仓库，避免单测访问真实数据库。"""
    monkeypatch.setattr(service, "AgentRunRequestRepository", EmptyAgentRunRequestRepository)
    monkeypatch.setattr(service, "AgentRunRepository", EmptyAgentRunRepository)


WORKDIR_RELATIVE_PATH = "projects/11111111-1111-4111-8111-111111111111"


def _scope_path(runtime_path: str) -> str:
    """把运行时路径转换为测试 Workdir 内的相对 scope 路径。"""
    return workdir_scope_from_runtime_path(WORKDIR_RELATIVE_PATH, runtime_path)


class FakeWorkdirStorage:
    """内存工作区存储：按 scope 保存文件字节。"""
    def __init__(self):
        """初始化按 scope 索引的文件字典。"""
        self.files: dict[str, bytes] = {}


class FakeWorkdir:
    """只向附件用例暴露 Workdir scope，运行时路径仅用于核对持久记录。"""

    relative_path = WORKDIR_RELATIVE_PATH

    def __init__(self, storage: FakeWorkdirStorage):
        """绑定内存存储并设置固定项目相对路径。"""
        self.storage = storage

    def copy_file_from_path(self, scope: str, source_path: str, *, overwrite: bool = True):
        """将宿主机源文件字节复制到指定 scope。"""
        del overwrite
        self.storage.files[scope] = Path(source_path).read_bytes()

    def delete(self, scope: str) -> None:
        """删除指定 scope 文件；不存在时抛出 FileNotFoundError。"""
        if self.storage.files.pop(scope, None) is None:
            raise FileNotFoundError(scope)


class QueuedAgentRunRequestRepository(EmptyAgentRunRequestRepository):
    """请求状态为 queued 的仓库替身，用于验证删除附件时的占用冲突。"""
    async def get_by_request_id(self, request_id: str):
        """返回 queued 状态的请求记录替身。"""
        del request_id
        return SimpleNamespace(status="queued")


class ActiveAgentRunRepository(EmptyAgentRunRepository):
    """返回活动 AgentRun 的仓库替身，用于验证线程执行期间的删除限制。"""
    async def get_active_run_by_thread_for_user(self, **kwargs):
        """返回预设活动 Run 对象。"""
        del kwargs
        return SimpleNamespace(id="active-run")


@pytest.mark.asyncio
async def test_upload_tmp_attachment_writes_user_scoped_minio_object(monkeypatch):
    """验证临时附件上传写入按用户隔离的 MinIO 临时前缀，并默认标记为不解析。"""
    fake_minio = FakeMinioClient()
    monkeypatch.setattr(service, "get_minio_client", lambda: fake_minio)

    response = await service.upload_tmp_attachment_view(
        file=FakeUpload("demo.pdf", b"pdf-bytes", "application/pdf"),
        current_uid="user-1",
    )

    assert response["object_name"].startswith("tmp/chat_attachments/user-1/")
    assert response["parse_methods"][0] == "disable"
    assert fake_minio.objects[("knowledgebases", response["object_name"])] == b"pdf-bytes"


@pytest.mark.asyncio
async def test_upload_tmp_attachment_cleans_only_expired_user_tmp_groups(monkeypatch):
    """验证上传前的清理只删除当前用户已过期的临时附件组，不影响近期或其他用户对象。"""
    fake_minio = FakeMinioClient()
    now = datetime.now(UTC)
    fake_minio.object_metadata = [
        {
            "object_name": "tmp/chat_attachments/user-1/expired/original/old.pdf",
            "last_modified": now - service.TMP_ATTACHMENT_TTL - timedelta(seconds=1),
        },
        {
            "object_name": "tmp/chat_attachments/user-1/recent/original/new.pdf",
            "last_modified": now,
        },
        {
            "object_name": "tmp/chat_attachments/user-2/foreign/original/no.pdf",
            "last_modified": now - service.TMP_ATTACHMENT_TTL - timedelta(seconds=1),
        },
    ]
    monkeypatch.setattr(service, "get_minio_client", lambda: fake_minio)

    await service.upload_tmp_attachment_view(
        file=FakeUpload("demo.txt", b"text", "text/plain"),
        current_uid="user-1",
    )

    assert fake_minio.deleted_prefixes == [("knowledgebases", "tmp/chat_attachments/user-1/expired/")]


def test_webp_attachment_requires_an_explicit_capable_ocr_engine():
    """验证 WebP 附件必须显式选择具备 OCR 能力的具体引擎，否则拒绝解析配置。"""
    with pytest.raises(service.HTTPException, match="deepseek_ocr"):
        service._normalize_parse_method("scan.webp", None, "disable")

    assert service._normalize_parse_method("scan.webp", "deepseek_ocr", "disable") == "deepseek_ocr"


@pytest.mark.asyncio
async def test_parse_tmp_attachment_uses_selected_method_and_uploads_markdown(monkeypatch):
    """验证按所选解析方式调用文档解析器，并把 Markdown 结果写回同组 parsed 对象。"""
    fake_minio = FakeMinioClient()
    object_name = "tmp/chat_attachments/user-1/tmp-1/original/demo.pdf"
    fake_minio.objects[("knowledgebases", object_name)] = b"pdf-bytes"
    monkeypatch.setattr(service, "get_minio_client", lambda: fake_minio)

    parse_calls = []

    async def fake_parse(source: str, params: dict | None = None) -> str:
        """记录解析源与参数并返回固定 Markdown 内容。"""
        parse_calls.append({"source": source, "params": params})
        return "# parsed"

    from copiaclaw.services import ocr_service

    monkeypatch.setattr(ocr_service, "parse_document", fake_parse)

    response = await service.parse_tmp_attachment_view(
        object_name=object_name,
        parse_method="disable",
        current_uid="user-1",
    )

    assert parse_calls == [
        {
            "source": f"minio://knowledgebases/{object_name}",
            "params": {"ocr_engine": "disable"},
        }
    ]
    assert response["parsed_object_name"] == "tmp/chat_attachments/user-1/tmp-1/parsed/demo.md"
    assert fake_minio.objects[("knowledgebases", response["parsed_object_name"])] == b"# parsed"


@pytest.fixture
def confirm_attachment_env(monkeypatch: pytest.MonkeyPatch):
    """构造 confirm 流程所需的 MinIO 与仓库假实现，并挂载到 service 模块。"""
    fake_minio = FakeMinioClient()
    fake_repo = FakeConversationRepository(db=None)
    backend = FakeWorkdirStorage()

    monkeypatch.setattr(service, "get_minio_client", lambda: fake_minio)
    monkeypatch.setattr(service, "ConversationRepository", lambda db: fake_repo)

    async def resolve_binding(**kwargs):
        """返回绑定假 Workdir 的会话工作目录解析结果。"""
        del kwargs
        return SimpleNamespace(workdir=FakeWorkdir(backend))

    monkeypatch.setattr(workdir_service, "resolve_authorized_conversation_workdir", resolve_binding)
    fake_repo.workdir_backend = backend

    return fake_minio, fake_repo


@pytest.mark.asyncio
async def test_confirm_tmp_thread_attachments_writes_realtime_workdir(confirm_attachment_env):
    """验证确认临时附件后将原始与解析文件写入实时工作区、登记元数据并清理临时对象前缀。"""
    fake_minio, fake_repo = confirm_attachment_env
    original_object = "tmp/chat_attachments/user-1/tmp-1/original/demo.pdf"
    parsed_object = "tmp/chat_attachments/user-1/tmp-1/parsed/demo.md"
    fake_minio.objects[("knowledgebases", original_object)] = b"pdf-bytes"
    fake_minio.objects[("knowledgebases", parsed_object)] = b"# parsed"

    response = await service.confirm_tmp_thread_attachments_view(
        thread_id="thread-1",
        attachments=[
            {
                "file_type": "application/pdf",
                "object_name": original_object,
                "parsed_object_name": parsed_object,
            }
        ],
        db=FakeDB(),
        current_uid="user-1",
    )

    [attachment] = response["attachments"]
    assert attachment["status"] == "parsed"
    stored = fake_repo.attachments[0]
    assert set(stored) == {
        "file_id",
        "file_name",
        "file_type",
        "file_size",
        "status",
        "uploaded_at",
        "path",
        "original_path",
    }
    assert stored["original_path"].startswith(
        "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/uploads/"
    )
    assert stored["path"].startswith(
        "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/uploads/attachments/"
    )
    assert fake_repo.workdir_backend.files[_scope_path(stored["original_path"])] == b"pdf-bytes"
    assert fake_repo.workdir_backend.files[_scope_path(stored["path"])] == b"# parsed"
    assert fake_minio.deleted_prefixes == [("knowledgebases", "tmp/chat_attachments/user-1/tmp-1/")]


@pytest.mark.asyncio
async def test_parse_tmp_attachment_uses_object_name_for_type_validation(monkeypatch):
    """验证临时附件解析按对象名扩展名校验文件类型，非 PDF/图片返回 400。"""
    fake_minio = FakeMinioClient()
    object_name = "tmp/chat_attachments/user-1/tmp-1/original/demo.docx"
    fake_minio.objects[("knowledgebases", object_name)] = b"docx-bytes"
    monkeypatch.setattr(service, "get_minio_client", lambda: fake_minio)

    with pytest.raises(service.HTTPException) as exc_info:
        await service.parse_tmp_attachment_view(
            object_name=object_name,
            parse_method="disable",
            current_uid="user-1",
        )

    assert exc_info.value.status_code == 400
    assert "PDF 和图片" in exc_info.value.detail


@pytest.mark.asyncio
async def test_parse_tmp_attachment_handles_url_metacharacters(monkeypatch):
    """验证包含 URL 元字符的对象名在传给解析器时被转义，而解析输出对象名保持原名。"""
    fake_minio = FakeMinioClient()
    object_name = "tmp/chat_attachments/user-1/tmp-1/original/q1?.pdf"
    fake_minio.objects[("knowledgebases", object_name)] = b"pdf-bytes"
    monkeypatch.setattr(service, "get_minio_client", lambda: fake_minio)

    parse_calls = []

    async def fake_parse(source: str, params: dict | None = None) -> str:
        """记录解析器收到的 MinIO 源 URL 并返回固定 Markdown。"""
        parse_calls.append(source)
        return "# parsed"

    from copiaclaw.services import ocr_service

    monkeypatch.setattr(ocr_service, "parse_document", fake_parse)

    response = await service.parse_tmp_attachment_view(
        object_name=object_name,
        parse_method="disable",
        current_uid="user-1",
    )

    assert parse_calls == ["minio://knowledgebases/tmp/chat_attachments/user-1/tmp-1/original/q1%3F.pdf"]
    assert response["parsed_object_name"] == "tmp/chat_attachments/user-1/tmp-1/parsed/q1?.md"


@pytest.mark.asyncio
async def test_confirm_tmp_thread_attachments_rejects_non_parsed_object(confirm_attachment_env):
    """验证确认请求中解析对象未指向 parsed 产物时返回 400，且不写入仓库或工作区。"""
    fake_minio, fake_repo = confirm_attachment_env
    original_object = "tmp/chat_attachments/user-1/tmp-1/original/demo.pdf"
    fake_minio.objects[("knowledgebases", original_object)] = b"pdf-bytes"

    with pytest.raises(service.HTTPException) as exc_info:
        await service.confirm_tmp_thread_attachments_view(
            thread_id="thread-1",
            attachments=[
                {
                    "file_type": "application/pdf",
                    "object_name": original_object,
                    "parsed_object_name": original_object,
                }
            ],
            db=None,
            current_uid="user-1",
        )

    assert exc_info.value.status_code == 400
    assert fake_repo.attachments == []
    assert fake_repo.workdir_backend.files == {}


@pytest.mark.asyncio
async def test_confirm_tmp_thread_attachments_rolls_back_workdir_on_commit_failure(confirm_attachment_env):
    """验证元数据提交失败时回滚事务、清理已写入工作区文件且不删除 MinIO 临时对象。"""
    fake_minio, fake_repo = confirm_attachment_env
    original_object = "tmp/chat_attachments/user-1/tmp-1/original/demo.pdf"
    parsed_object = "tmp/chat_attachments/user-1/tmp-1/parsed/demo.md"
    fake_minio.objects[("knowledgebases", original_object)] = b"pdf-bytes"
    fake_minio.objects[("knowledgebases", parsed_object)] = b"# parsed"
    db = FailingCommitDB()

    with pytest.raises(RuntimeError, match="commit failed"):
        await service.confirm_tmp_thread_attachments_view(
            thread_id="thread-1",
            attachments=[{"object_name": original_object, "parsed_object_name": parsed_object}],
            db=db,
            current_uid="user-1",
        )

    assert db.commit_count == 1
    assert db.rollback_count == 1
    assert fake_repo.workdir_backend.files == {}
    assert fake_minio.deleted_prefixes == []


@pytest.mark.asyncio
async def test_confirm_tmp_thread_attachments_validates_batch_before_commit(confirm_attachment_env):
    """验证批次中任一对象缺失时整批拒绝并返回 400，避免部分确认。"""
    fake_minio, fake_repo = confirm_attachment_env
    valid_object = "tmp/chat_attachments/user-1/tmp-1/original/valid.pdf"
    missing_object = "tmp/chat_attachments/user-1/tmp-2/original/missing.pdf"
    fake_minio.objects[("knowledgebases", valid_object)] = b"pdf-bytes"

    with pytest.raises(service.HTTPException) as exc_info:
        await service.confirm_tmp_thread_attachments_view(
            thread_id="thread-1",
            attachments=[
                {"object_name": valid_object},
                {"object_name": missing_object},
            ],
            db=None,
            current_uid="user-1",
        )

    assert exc_info.value.status_code == 400
    assert fake_repo.attachments == []


@pytest.mark.asyncio
async def test_confirm_tmp_thread_attachments_keeps_duplicate_names_separate(confirm_attachment_env):
    """验证不同临时组的同名附件在确认后仍保留不同存储路径与各自内容。"""
    fake_minio, fake_repo = confirm_attachment_env
    first_object = "tmp/chat_attachments/user-1/tmp-1/original/report.pdf"
    second_object = "tmp/chat_attachments/user-1/tmp-2/original/report.pdf"
    fake_minio.objects[("knowledgebases", first_object)] = b"first"
    fake_minio.objects[("knowledgebases", second_object)] = b"second"

    response = await service.confirm_tmp_thread_attachments_view(
        thread_id="thread-1",
        attachments=[
            {"object_name": first_object},
            {"object_name": second_object},
        ],
        db=FakeDB(),
        current_uid="user-1",
    )

    first, second = response["attachments"]
    assert first["original_path"] != second["original_path"]
    first_record, second_record = fake_repo.attachments
    assert fake_repo.workdir_backend.files[_scope_path(first_record["original_path"])] == b"first"
    assert fake_repo.workdir_backend.files[_scope_path(second_record["original_path"])] == b"second"


@pytest.mark.asyncio
async def test_store_attachment_normalizes_persisted_file_name(monkeypatch):
    """验证存储附件时清洗文件名首尾空白，并按 file_id 前缀生成持久路径。"""
    del monkeypatch
    backend = FakeWorkdirStorage()

    record = await service._store_attachment(
        workdir=FakeWorkdir(backend),
        file_id="file-1",
        file_name=" report.txt",
        file_type="text/plain",
        file_content=b"content",
    )

    assert record["file_name"] == "report.txt"
    assert (
        record["original_path"]
        == "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/uploads/file-1_report.txt"
    )
    assert backend.files[_scope_path(record["original_path"])] == b"content"


@pytest.mark.asyncio
async def test_delete_thread_attachment_updates_live_workdir_even_during_runtime(monkeypatch):
    """验证删除附件会同时移除元数据与实时工作区中的原始/解析文件。"""
    fake_repo = FakeConversationRepository(db=None)
    backend = FakeWorkdirStorage()
    original = "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/uploads/file-1_demo.pdf"
    parsed = "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/uploads/attachments/file-1_demo.md"
    backend.files = {_scope_path(original): b"pdf", _scope_path(parsed): b"markdown"}
    fake_repo.attachments = [{"file_id": "file-1", "file_name": "demo.pdf", "original_path": original, "path": parsed}]

    async def resolve_binding(**kwargs):
        """返回绑定假 Workdir 的会话工作目录解析结果。"""
        del kwargs
        return SimpleNamespace(workdir=FakeWorkdir(backend))

    monkeypatch.setattr(service, "ConversationRepository", lambda _db: fake_repo)
    monkeypatch.setattr(workdir_service, "resolve_authorized_conversation_workdir", resolve_binding)
    result = await service.delete_thread_attachment_view(
        thread_id="thread-1", file_id="file-1", db=FakeDB(), current_uid="user-1"
    )

    assert result == {"message": "附件已删除"}
    assert fake_repo.attachments == []
    assert backend.files == {}


@pytest.mark.asyncio
async def test_delete_thread_attachment_rejects_queued_request_use(monkeypatch):
    """验证附件仍被 queued 请求引用时拒绝删除并返回 409，保留元数据与文件。"""
    fake_repo = FakeConversationRepository(db=None)
    backend = FakeWorkdirStorage()
    original = "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/uploads/file-1_demo.pdf"
    backend.files = {_scope_path(original): b"pdf"}
    attachment = {
        "file_id": "file-1",
        "file_name": "demo.pdf",
        "original_path": original,
        "path": original,
        "request_id": "request-1",
    }
    fake_repo.attachments = [attachment]

    async def resolve_binding(**kwargs):
        """返回绑定假 Workdir 的会话工作目录解析结果。"""
        del kwargs
        return SimpleNamespace(workdir=FakeWorkdir(backend))

    monkeypatch.setattr(service, "ConversationRepository", lambda _db: fake_repo)
    monkeypatch.setattr(workdir_service, "resolve_authorized_conversation_workdir", resolve_binding)
    monkeypatch.setattr(service, "AgentRunRequestRepository", QueuedAgentRunRequestRepository)

    with pytest.raises(service.HTTPException) as exc_info:
        await service.delete_thread_attachment_view(
            thread_id="thread-1", file_id="file-1", db=FakeDB(), current_uid="user-1"
        )

    assert exc_info.value.status_code == 409
    assert fake_repo.attachments == [attachment]
    assert backend.files == {_scope_path(original): b"pdf"}


@pytest.mark.asyncio
async def test_delete_thread_attachment_rejects_active_thread_run(monkeypatch):
    """验证线程存在活动 AgentRun 时拒绝删除附件并返回 409，保留元数据与文件。"""
    fake_repo = FakeConversationRepository(db=None)
    backend = FakeWorkdirStorage()
    original = "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/uploads/file-1_demo.pdf"
    backend.files = {_scope_path(original): b"pdf"}
    attachment = {"file_id": "file-1", "file_name": "demo.pdf", "original_path": original, "path": original}
    fake_repo.attachments = [attachment]

    async def resolve_binding(**kwargs):
        """返回绑定假 Workdir 的会话工作目录解析结果。"""
        del kwargs
        return SimpleNamespace(workdir=FakeWorkdir(backend))

    monkeypatch.setattr(service, "ConversationRepository", lambda _db: fake_repo)
    monkeypatch.setattr(workdir_service, "resolve_authorized_conversation_workdir", resolve_binding)
    monkeypatch.setattr(service, "AgentRunRepository", ActiveAgentRunRepository)

    with pytest.raises(service.HTTPException) as exc_info:
        await service.delete_thread_attachment_view(
            thread_id="thread-1", file_id="file-1", db=FakeDB(), current_uid="user-1"
        )

    assert exc_info.value.status_code == 409
    assert fake_repo.attachments == [attachment]
    assert backend.files == {_scope_path(original): b"pdf"}


@pytest.mark.asyncio
async def test_delete_thread_attachment_does_not_delete_bytes_before_metadata_commit(monkeypatch):
    """验证元数据移除失败时不会预先删除工作区文件字节。"""
    fake_repo = FakeConversationRepository(db=None)
    backend = FakeWorkdirStorage()
    original = "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/uploads/file-1_demo.pdf"
    backend.files = {_scope_path(original): b"pdf"}
    fake_repo.attachments = [
        {"file_id": "file-1", "file_name": "demo.pdf", "original_path": original, "path": original}
    ]

    async def fail_remove(_conversation_id: int, _file_id: str):
        """模拟元数据移除时数据库不可用并抛出异常。"""
        raise RuntimeError("database unavailable")

    fake_repo.remove_attachment = fail_remove

    async def resolve_binding(**kwargs):
        """返回绑定假 Workdir 的会话工作目录解析结果。"""
        del kwargs
        return SimpleNamespace(workdir=FakeWorkdir(backend))

    monkeypatch.setattr(service, "ConversationRepository", lambda _db: fake_repo)
    monkeypatch.setattr(workdir_service, "resolve_authorized_conversation_workdir", resolve_binding)

    with pytest.raises(RuntimeError, match="database unavailable"):
        await service.delete_thread_attachment_view(
            thread_id="thread-1",
            file_id="file-1",
            db=FakeDB(),
            current_uid="user-1",
        )

    assert backend.files == {_scope_path(original): b"pdf"}
