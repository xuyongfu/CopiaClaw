"""覆盖知识库清理相关路由契约：文档存在性检查、上传校验、解析与入库任务派发、图谱修复、上传记录创建与虚拟文件夹迁移。"""
from io import BytesIO
from types import SimpleNamespace

import pytest
from fastapi import HTTPException, UploadFile

from server.routers import knowledge_router
from copiaclaw.knowledge.read_models import KnowledgeBaseDetail
from copiaclaw.services import knowledge_task_service
from copiaclaw.services.task_registry import get_task_definition

pytestmark = pytest.mark.asyncio


def _database_detail(**stats) -> KnowledgeBaseDetail:
    """构造供路由测试使用的 KnowledgeBaseDetail 默认对象，并允许按需覆盖统计字段。"""
    return KnowledgeBaseDetail(
        kb_id="kb_1",
        name="测试知识库",
        description=None,
        kb_type="milvus",
        embedding_model_spec=None,
        llm_model_spec=None,
        query_params={},
        additional_params={},
        share_config={"version": 2, "read_scope": None, "manage_scope": None},
        created_by=None,
        created_at=None,
        **stats,
    )


class FakeTaskContext:
    """模拟任务上下文的最小实现，记录 result 以便断言任务处理器输出。"""
    def __init__(self, payload: dict | None = None):
        """初始化任务上下文标识、负载、工作区状态与结果槽。"""
        self.task_id = "task_1"
        self.worker_id = "worker_1"
        self.payload = payload or {}
        self.result = None

    async def set_message(self, message: str) -> None:
        """忽略任务消息更新。"""
        return None

    async def set_progress(self, progress: float, message: str | None = None) -> None:
        """忽略任务进度更新。"""
        return None

    async def set_result(self, result: dict) -> None:
        """记录任务最终结果。"""
        self.result = result

    async def raise_if_cancelled(self) -> None:
        """任务取消检查的测试桩，始终不抛出异常。"""
        return None


async def test_document_file_exists_returns_boolean_for_relative_path(monkeypatch):
    """验证文档存在性路由会校验文档能力、裁剪文件名首尾空白，并把相对路径原样传给底层查询后返回存在性结果。"""
    captured = {}

    async def fake_ensure_database_supports_documents(kb_id: str, operation: str) -> None:
        """测试桩：记录文档能力校验的 kb_id 与操作名称。"""
        captured["ensure"] = (kb_id, operation)

    async def fake_document_file_exists(kb_id: str, filename: str) -> bool:
        """测试桩：记录查询参数并固定返回文件存在。"""
        captured["exists"] = (kb_id, filename)
        return True

    monkeypatch.setattr(
        knowledge_router,
        "_ensure_database_supports_documents",
        fake_ensure_database_supports_documents,
    )
    monkeypatch.setattr(knowledge_router.knowledge_base, "document_file_exists", fake_document_file_exists)

    result = await knowledge_router.document_file_exists(
        "kb_1",
        filename=" google_drive/shared_drives/engineering/playbook.txt ",
        current_user=SimpleNamespace(uid="user_1"),
    )

    assert result == {
        "kb_id": "kb_1",
        "filename": "google_drive/shared_drives/engineering/playbook.txt",
        "exists": True,
    }
    assert captured == {
        "ensure": ("kb_1", "文档存在性检查"),
        "exists": ("kb_1", "google_drive/shared_drives/engineering/playbook.txt"),
    }


async def test_document_file_exists_rejects_blank_filename(monkeypatch):
    """验证空白文件名在查询前被拒绝并返回 400。"""
    async def fake_ensure_database_supports_documents(kb_id: str, operation: str) -> None:
        """测试桩：跳过文档能力校验。"""
        return None

    monkeypatch.setattr(
        knowledge_router,
        "_ensure_database_supports_documents",
        fake_ensure_database_supports_documents,
    )

    with pytest.raises(HTTPException) as exc_info:
        await knowledge_router.document_file_exists(
            "kb_1",
            filename="   ",
            current_user=SimpleNamespace(uid="user_1"),
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == "filename is required"


async def test_upload_file_rejects_jsonl_uploads():
    """验证上传接口拒绝 .jsonl 文件并返回 400。"""
    upload = UploadFile(filename="dataset.jsonl", file=BytesIO(b'{"query":"hello"}\n'))

    with pytest.raises(HTTPException) as exc_info:
        await knowledge_router.upload_file(upload, kb_id=None, current_user=SimpleNamespace(uid="user_1"))

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == "Unsupported file type: .jsonl"


@pytest.mark.parametrize(
    "call_upload",
    [
        lambda upload: knowledge_router.upload_file(upload, kb_id="kb_1", current_user=SimpleNamespace(uid="user_1")),
        lambda upload: knowledge_router.mark_it_down(upload, current_user=SimpleNamespace(uid="user_1")),
    ],
    ids=["upload_file", "mark_it_down"],
)
async def test_rejects_oversized_file(monkeypatch, call_upload):
    """验证 upload_file 与 mark_it_down 在文件超过 MAX_UPLOAD_SIZE_BYTES 时均返回 400。"""
    monkeypatch.setattr(knowledge_router, "MAX_UPLOAD_SIZE_BYTES", 5)

    async def fake_ensure_database_supports_documents(kb_id: str, operation: str) -> None:
        """测试桩：跳过文档能力校验。"""
        return None

    monkeypatch.setattr(
        knowledge_router,
        "_ensure_database_supports_documents",
        fake_ensure_database_supports_documents,
    )

    upload = UploadFile(filename="demo.txt", file=BytesIO(b"123456"))

    with pytest.raises(HTTPException) as exc_info:
        await call_upload(upload)

    assert exc_info.value.status_code == 400
    assert "100 MB" in exc_info.value.detail


@pytest.mark.parametrize(
    ("kb_id", "status_code", "error_detail"),
    [
        ("missing", 404, "知识库 missing 不存在"),
        ("readonly", 400, "只支持检索，不支持文档上传"),
    ],
)
async def test_upload_file_fails_before_read_or_minio(monkeypatch, kb_id, status_code, error_detail):
    """验证知识库不存在或只读时上传接口在读取文件和写入 MinIO 之前就失败。"""
    calls = {"read": 0, "upload": 0}

    async def fake_ensure_database_supports_documents(kb_id: str, operation: str) -> None:
        """测试桩：按参数抛出指定状态码与错误信息的能力校验异常。"""
        raise HTTPException(status_code=status_code, detail=error_detail)

    async def fake_read_upload_with_limit(*_args, **_kwargs) -> bytes:
        """测试桩：记录调用并返回示例文件字节。"""
        calls["read"] += 1
        return b"demo"

    async def fake_upload_to_minio(*_args, **_kwargs) -> str:
        """测试桩：记录调用并返回示例 MinIO 路径。"""
        calls["upload"] += 1
        return "minio://knowledgebases/kb_1/upload/demo.txt"

    monkeypatch.setattr(
        knowledge_router,
        "_ensure_database_supports_documents",
        fake_ensure_database_supports_documents,
    )
    monkeypatch.setattr(knowledge_router, "read_upload_with_limit", fake_read_upload_with_limit)
    monkeypatch.setattr(knowledge_router, "aupload_file_to_minio", fake_upload_to_minio)

    upload = UploadFile(filename="demo.txt", file=BytesIO(b"demo"))

    with pytest.raises(HTTPException) as exc_info:
        await knowledge_router.upload_file(upload, kb_id=kb_id, current_user=SimpleNamespace(uid="user_1"))

    assert exc_info.value.status_code == status_code
    assert calls == {"read": 0, "upload": 0}


async def test_index_documents_uses_uid_for_operator(monkeypatch):
    """验证入库路由把当前用户的 uid 而非数字 id 作为 operator_id 传给索引逻辑，并返回排队状态。"""
    captured = {}

    async def fake_get_database_info(kb_id: str) -> KnowledgeBaseDetail:
        """测试桩：返回默认知识库详情。"""
        return _database_detail()

    async def fake_ensure_database_supports_documents(kb_id: str, operation: str) -> dict:
        """测试桩：委托返回默认知识库详情，模拟能力校验通过。"""
        return await fake_get_database_info(kb_id)

    async def fake_index_file(
        kb_id: str, file_id: str, operator_id: str | None = None, params: dict | None = None, **_kwargs
    ):
        """测试桩：记录 operator_id 并返回已索引结果。"""
        captured["operator_id"] = operator_id
        return {"file_id": file_id, "status": "indexed"}

    async def fake_enqueue(name: str, task_type: str, payload: dict):
        """测试桩：直接同步执行知识入库任务并返回任务对象。"""
        await knowledge_task_service.run_knowledge_index(FakeTaskContext(payload))
        return SimpleNamespace(id="task_1")

    monkeypatch.setattr(
        knowledge_router,
        "_ensure_database_supports_documents",
        fake_ensure_database_supports_documents,
    )
    monkeypatch.setattr(knowledge_router.knowledge_base, "get_database_info", fake_get_database_info)
    monkeypatch.setattr(knowledge_router.knowledge_base, "index_file", fake_index_file)
    monkeypatch.setattr(knowledge_router.tasker, "enqueue", fake_enqueue)

    result = await knowledge_router.index_documents(
        "kb_1",
        ["file_1"],
        params={},
        current_user=SimpleNamespace(id="numeric-id", uid="uid-user"),
    )

    assert result["status"] == "queued"
    assert captured["operator_id"] == "uid-user"


async def test_parse_documents_rejects_oversized_direct_batch():
    """验证直接批量解析的文件数量超过上限时返回 400 并在错误信息中提示上限。"""
    file_ids = [f"file_{index}" for index in range(knowledge_router.MAX_DIRECT_DOCUMENT_ACTION_FILE_IDS + 1)]

    with pytest.raises(HTTPException) as exc_info:
        await knowledge_router.parse_documents(
            "kb_1",
            file_ids,
            current_user=SimpleNamespace(uid="uid-user"),
        )

    assert exc_info.value.status_code == 400
    assert str(knowledge_router.MAX_DIRECT_DOCUMENT_ACTION_FILE_IDS) in exc_info.value.detail


async def test_parse_pending_documents_enqueues_status_scoped_task(monkeypatch):
    """验证解析待处理文档路由以 pending 范围去重入队任务，分页拉取待解析文件并按 uid 作为操作人执行解析。"""
    captured = {"list_calls": [], "parsed": []}

    async def fake_ensure_database_supports_documents(kb_id: str, operation: str) -> dict:
        """测试桩：记录能力校验参数并返回默认知识库详情。"""
        captured["ensure"] = (kb_id, operation)
        return await fake_get_database_info(kb_id)

    async def fake_get_database_info(kb_id: str) -> KnowledgeBaseDetail:
        """测试桩：返回待解析数量为 2 的知识库详情。"""
        return _database_detail(pending_parse_count=2)

    async def fake_list_document_file_ids_by_statuses(kb_id: str, *, statuses, after_file_id, limit):
        """测试桩：记录分页参数，首页返回两个文件、后续页返回空。"""
        captured["list_calls"].append(
            {"kb_id": kb_id, "statuses": statuses, "after_file_id": after_file_id, "limit": limit}
        )
        return ["file_1", "file_2"] if after_file_id is None else []

    async def fake_parse_file(kb_id: str, file_id: str, operator_id: str | None = None, **_kwargs):
        """测试桩：记录解析调用参数并返回已解析结果。"""
        captured["parsed"].append({"kb_id": kb_id, "file_id": file_id, "operator_id": operator_id})
        return {"file_id": file_id, "status": "parsed"}

    async def fake_enqueue_unique_by_payload(**kwargs):
        """测试桩：记录去重负载与匹配条件，并同步执行知识解析任务。"""
        captured["payload"] = kwargs["payload"]
        captured["payload_match"] = kwargs["payload_match"]
        await knowledge_task_service.run_knowledge_parse(FakeTaskContext(kwargs["payload"]))
        return SimpleNamespace(id="task_1"), True

    monkeypatch.setattr(
        knowledge_router,
        "_ensure_database_supports_documents",
        fake_ensure_database_supports_documents,
    )
    monkeypatch.setattr(knowledge_router.knowledge_base, "get_database_info", fake_get_database_info)
    monkeypatch.setattr(
        knowledge_router.knowledge_base,
        "list_document_file_ids_by_statuses",
        fake_list_document_file_ids_by_statuses,
    )
    monkeypatch.setattr(knowledge_router.knowledge_base, "parse_file", fake_parse_file)
    monkeypatch.setattr(knowledge_router.tasker, "enqueue_unique_by_payload", fake_enqueue_unique_by_payload)

    result = await knowledge_router.parse_pending_documents(
        "kb_1",
        current_user=SimpleNamespace(uid="uid-user"),
    )

    assert result["status"] == "queued"
    assert result["task_id"] == "task_1"
    assert captured["ensure"] == ("kb_1", "文档解析")
    assert captured["payload_match"] == {"kb_id": "kb_1", "scope": "pending", "action": "parse"}
    assert captured["payload"]["statuses"] == knowledge_router.PENDING_PARSE_STATUSES
    assert captured["list_calls"] == [
        {
            "kb_id": "kb_1",
            "statuses": knowledge_router.PENDING_PARSE_STATUSES,
            "after_file_id": None,
            "limit": knowledge_task_service.DOCUMENT_ACTION_BATCH_SIZE,
        },
        {
            "kb_id": "kb_1",
            "statuses": knowledge_router.PENDING_PARSE_STATUSES,
            "after_file_id": "file_2",
            "limit": knowledge_task_service.DOCUMENT_ACTION_BATCH_SIZE,
        },
    ]
    assert captured["parsed"] == [
        {"kb_id": "kb_1", "file_id": "file_1", "operator_id": "uid-user"},
        {"kb_id": "kb_1", "file_id": "file_2", "operator_id": "uid-user"},
    ]


async def test_reconcile_graph_build_mutates_state_only_after_unique_task_is_created(monkeypatch):
    """验证图谱修复路由先创建去重任务，只有任务处理器执行时才对图谱服务做实际状态变更并记录结果。"""
    captured = {}

    class FakeGraphService:
        """替换 MilvusGraphService 的桩，记录修复与构建调用参数。"""
        async def reconcile_vectors(self, kb_id: str, *, all_vectors: bool):
            """测试桩：记录 kb_id 与 all_vectors 参数并返回重置记录数。"""
            captured["reconcile"] = (kb_id, all_vectors)
            return {"kb_id": kb_id, "mode": "all_vectors", "reset_records": 2}

        async def build_pending_chunks(self, kb_id: str, *, context):
            """测试桩：记录 kb_id 并返回构建成功数量。"""
            captured["build"] = kb_id
            return {"kb_id": kb_id, "success": 1}

    async def fake_has_running_graph_build_task(kb_id: str) -> bool:
        """测试桩：声明当前没有运行中的图谱构建任务。"""
        return False

    async def fake_get_database_info(kb_id: str) -> KnowledgeBaseDetail:
        """测试桩：返回默认知识库详情。"""
        return _database_detail()

    async def fake_enqueue_unique_by_payload(**kwargs):
        """测试桩：记录任务负载，并断言入队阶段尚未触发图谱修复。"""
        captured["payload"] = kwargs["payload"]
        assert "reconcile" not in captured
        return SimpleNamespace(id="task_1"), True

    monkeypatch.setattr(knowledge_router, "_has_running_graph_build_task", fake_has_running_graph_build_task)
    monkeypatch.setattr(knowledge_router.knowledge_base, "get_database_info", fake_get_database_info)
    monkeypatch.setattr(knowledge_router, "MilvusGraphService", FakeGraphService)
    monkeypatch.setattr(knowledge_task_service, "MilvusGraphService", FakeGraphService)
    monkeypatch.setattr(knowledge_router.tasker, "enqueue_unique_by_payload", fake_enqueue_unique_by_payload)

    result = await knowledge_router.reconcile_graph_build(
        "kb_1",
        data={"mode": "all_vectors"},
        current_user=SimpleNamespace(uid="uid-user"),
    )

    assert result == {
        "message": "图谱向量索引修复任务已提交",
        "status": "queued",
        "task_id": "task_1",
        "mode": "all_vectors",
    }
    assert "reconcile" not in captured

    context = FakeTaskContext(captured["payload"])
    task_result = await knowledge_task_service.run_knowledge_graph(context)

    assert captured["reconcile"] == ("kb_1", True)
    assert captured["build"] == "kb_1"
    assert task_result["reconcile"]["reset_records"] == 2
    assert context.result == task_result


async def test_index_pending_documents_uses_pending_statuses_and_params(monkeypatch):
    """验证入库待处理文档路由以 pending 状态与给定参数去重入队，先逐文件更新参数再按 uid 执行入库。"""
    captured = {"list_calls": [], "updated": [], "indexed": []}

    async def fake_ensure_database_supports_documents(kb_id: str, operation: str) -> dict:
        """测试桩：记录能力校验参数并返回待入库数量为 2 的知识库详情。"""
        captured["ensure"] = (kb_id, operation)
        return await fake_get_database_info(kb_id)

    async def fake_get_database_info(kb_id: str) -> KnowledgeBaseDetail:
        """测试桩：返回待入库数量为 2 的知识库详情。"""
        return _database_detail(pending_index_count=2)

    async def fake_list_document_file_ids_by_statuses(kb_id: str, *, statuses, after_file_id, limit):
        """测试桩：记录分页参数，首页返回两个文件、后续页返回空。"""
        captured["list_calls"].append(
            {"kb_id": kb_id, "statuses": statuses, "after_file_id": after_file_id, "limit": limit}
        )
        return ["file_1", "file_2"] if after_file_id is None else []

    async def fake_update_file_params(kb_id: str, file_id: str, params: dict, operator_id: str | None = None):
        """测试桩：记录文件参数更新调用。"""
        captured["updated"].append({"kb_id": kb_id, "file_id": file_id, "params": params, "operator_id": operator_id})

    async def fake_index_file(
        kb_id: str, file_id: str, operator_id: str | None = None, params: dict | None = None, **_kwargs
    ):
        """测试桩：记录入库调用参数并返回已索引结果。"""
        captured["indexed"].append({"kb_id": kb_id, "file_id": file_id, "operator_id": operator_id, "params": params})
        return {"file_id": file_id, "status": "indexed"}

    async def fake_enqueue_unique_by_payload(**kwargs):
        """测试桩：记录去重负载与匹配条件，并同步执行知识入库任务。"""
        captured["payload"] = kwargs["payload"]
        captured["payload_match"] = kwargs["payload_match"]
        await knowledge_task_service.run_knowledge_index(FakeTaskContext(kwargs["payload"]))
        return SimpleNamespace(id="task_1"), True

    monkeypatch.setattr(
        knowledge_router,
        "_ensure_database_supports_documents",
        fake_ensure_database_supports_documents,
    )
    monkeypatch.setattr(knowledge_router.knowledge_base, "get_database_info", fake_get_database_info)
    monkeypatch.setattr(
        knowledge_router.knowledge_base,
        "list_document_file_ids_by_statuses",
        fake_list_document_file_ids_by_statuses,
    )
    monkeypatch.setattr(knowledge_router.knowledge_base, "update_file_params", fake_update_file_params)
    monkeypatch.setattr(knowledge_router.knowledge_base, "index_file", fake_index_file)
    monkeypatch.setattr(knowledge_router.tasker, "enqueue_unique_by_payload", fake_enqueue_unique_by_payload)

    params = {"chunk_preset_id": "general"}
    result = await knowledge_router.index_pending_documents(
        "kb_1",
        payload=knowledge_router.PendingIndexDocumentsRequest(params=params),
        current_user=SimpleNamespace(uid="uid-user"),
    )

    assert result["status"] == "queued"
    assert captured["ensure"] == ("kb_1", "文档入库")
    assert captured["payload_match"] == {"kb_id": "kb_1", "scope": "pending", "action": "index"}
    assert captured["payload"]["statuses"] == knowledge_router.PENDING_INDEX_STATUSES
    assert captured["payload"]["params"] == params
    assert captured["list_calls"][0]["statuses"] == knowledge_router.PENDING_INDEX_STATUSES
    assert captured["updated"] == [
        {"kb_id": "kb_1", "file_id": "file_1", "params": params, "operator_id": "uid-user"},
        {"kb_id": "kb_1", "file_id": "file_2", "params": params, "operator_id": "uid-user"},
    ]
    assert captured["indexed"] == [
        {"kb_id": "kb_1", "file_id": "file_1", "operator_id": "uid-user", "params": params},
        {"kb_id": "kb_1", "file_id": "file_2", "operator_id": "uid-user", "params": params},
    ]


async def test_add_documents_auto_index_returns_one_final_result_per_item(monkeypatch):
    """成功入库的文件元数据会携带 error=None，不应被统计为失败 (#793)。"""
    context = FakeTaskContext()
    item = "minio://knowledgebases/kb_1/upload/demo.txt"

    async def fake_ensure_database_supports_documents(kb_id: str, operation: str) -> None:
        """测试桩：跳过文档能力校验。"""
        return None

    async def fake_get_database_info(kb_id: str) -> KnowledgeBaseDetail:
        """测试桩：返回默认知识库详情。"""
        return _database_detail()

    async def fake_add_file_record(kb_id: str, item_path: str, params: dict, operator_id: str | None = None):
        """测试桩：返回新文件记录。"""
        return {"file_id": "file_1", "status": "indexing"}

    async def fake_parse_file(kb_id: str, file_id: str, operator_id: str | None = None, **_kwargs):
        """测试桩：返回解析成功且 error 为空的结果。"""
        return {"file_id": file_id, "status": "parsed", "error": None}

    async def fake_update_file_params(kb_id: str, file_id: str, params: dict, operator_id: str | None = None):
        """测试桩：忽略文件参数更新。"""
        return None

    async def fake_index_file(
        kb_id: str, file_id: str, operator_id: str | None = None, params: dict | None = None, **_kwargs
    ):
        """测试桩：返回入库成功且 error 为空的结果。"""
        return {"file_id": file_id, "status": "indexed", "error": None}

    async def fake_enqueue(name: str, task_type: str, payload: dict):
        """测试桩：捕获任务负载并同步执行知识入库任务。"""
        context.payload = payload
        await knowledge_task_service.run_knowledge_ingest(context)
        return SimpleNamespace(id="task_1")

    monkeypatch.setattr(
        knowledge_router,
        "_ensure_database_supports_documents",
        fake_ensure_database_supports_documents,
    )
    monkeypatch.setattr(knowledge_router.knowledge_base, "get_database_info", fake_get_database_info)
    monkeypatch.setattr(knowledge_router.knowledge_base, "add_file_record", fake_add_file_record)
    monkeypatch.setattr(knowledge_router.knowledge_base, "parse_file", fake_parse_file)
    monkeypatch.setattr(knowledge_router.knowledge_base, "update_file_params", fake_update_file_params)
    monkeypatch.setattr(knowledge_router.knowledge_base, "index_file", fake_index_file)
    monkeypatch.setattr(knowledge_router.tasker, "enqueue", fake_enqueue)

    result = await knowledge_router.add_documents(
        "kb_1",
        [item],
        params={"content_type": "file", "auto_index": True, "content_hashes": {item: "hash_1"}},
        current_user=SimpleNamespace(uid="uid-user"),
    )

    assert result["status"] == "queued"
    assert context.result["submitted"] == 1
    assert context.result["failed"] == 0
    assert context.result["items"] == [{"file_id": "file_1", "status": "indexed", "error": None}]


async def test_add_documents_passes_source_path_to_file_record(monkeypatch):
    """验证包含 source_paths 的批量上传会将单文件 source_path 传递给 add_file_record。"""
    context = FakeTaskContext()
    item1 = "minio://knowledgebases/kb_1/upload/doc1.txt"
    item2 = "minio://knowledgebases/kb_1/upload/doc2.txt"
    captured_records = []

    async def fake_ensure_database_supports_documents(kb_id: str, operation: str) -> None:
        """测试桩：跳过文档能力校验。"""
        return None

    async def fake_get_database_info(kb_id: str) -> KnowledgeBaseDetail:
        """测试桩：返回默认知识库详情。"""
        return _database_detail()

    async def fake_add_file_record(kb_id: str, item_path: str, params: dict, operator_id: str | None = None):
        """测试桩：记录每个文件的入库记录参数并生成递增 file_id。"""
        captured_records.append({"kb_id": kb_id, "item": item_path, "params": params, "operator_id": operator_id})
        return {"file_id": f"file_{len(captured_records)}", "status": "uploaded"}

    async def fake_parse_file(kb_id: str, file_id: str, operator_id: str | None = None, **_kwargs):
        """测试桩：返回解析成功结果。"""
        return {"file_id": file_id, "status": "parsed", "error": None}

    async def fake_enqueue(name: str, task_type: str, payload: dict):
        """测试桩：捕获任务负载并同步执行知识入库任务。"""
        context.payload = payload
        await knowledge_task_service.run_knowledge_ingest(context)
        return SimpleNamespace(id="task_1")

    monkeypatch.setattr(
        knowledge_router,
        "_ensure_database_supports_documents",
        fake_ensure_database_supports_documents,
    )
    monkeypatch.setattr(knowledge_router.knowledge_base, "get_database_info", fake_get_database_info)
    monkeypatch.setattr(knowledge_router.knowledge_base, "add_file_record", fake_add_file_record)
    monkeypatch.setattr(knowledge_router.knowledge_base, "parse_file", fake_parse_file)
    monkeypatch.setattr(knowledge_router.tasker, "enqueue", fake_enqueue)

    await knowledge_router.add_documents(
        "kb_1",
        [item1, item2],
        params={
            "content_type": "file",
            "content_hashes": {item1: "hash_1", item2: "hash_2"},
            "source_paths": {item1: "folder_a/sub/doc1.txt", item2: "folder_a/doc2.txt"},
        },
        current_user=SimpleNamespace(uid="uid-user"),
    )

    assert len(captured_records) == 2
    assert captured_records[0]["params"]["source_path"] == "folder_a/sub/doc1.txt"
    assert "source_paths" not in captured_records[0]["params"]
    assert captured_records[1]["params"]["source_path"] == "folder_a/doc2.txt"
    assert "source_paths" not in captured_records[1]["params"]


@pytest.mark.parametrize(
    ("payload", "error_detail"),
    [
        (knowledge_router.AddUploadedDocumentsRequest(items=[], params={}), "items must not be empty"),
        (
            knowledge_router.AddUploadedDocumentsRequest(
                items=["https://example.com/demo.txt"],
                params={"content_hashes": {"https://example.com/demo.txt": "hash_1"}},
            ),
            "File source must be a MinIO URL",
        ),
        (
            knowledge_router.AddUploadedDocumentsRequest(
                items=["minio://knowledgebases/kb_1/upload/demo.txt"],
                params={},
            ),
            "Missing content_hash for file: minio://knowledgebases/kb_1/upload/demo.txt",
        ),
    ],
)
async def test_add_uploaded_documents_rejects_invalid_payload(monkeypatch, payload, error_detail):
    """验证 add_uploaded_documents 拒绝空 items、非 MinIO 来源及缺少 content_hash 的请求并返回 400。"""
    async def fake_ensure_database_supports_documents(kb_id: str, operation: str) -> None:
        """测试桩：跳过文档能力校验。"""
        return None

    monkeypatch.setattr(
        knowledge_router,
        "_ensure_database_supports_documents",
        fake_ensure_database_supports_documents,
    )

    with pytest.raises(HTTPException) as exc_info:
        await knowledge_router.add_uploaded_documents(
            "kb_1",
            payload,
            current_user=SimpleNamespace(uid="uid-user"),
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == error_detail


async def test_add_uploaded_documents_creates_records_without_task(monkeypatch):
    """验证 add_uploaded_documents 直接创建上传记录并把 source_paths 拆成单文件 source_path，且不向 tasker 入队任务。"""
    item = "minio://knowledgebases/kb_1/upload/demo.txt"
    captured = {}

    async def fake_ensure_database_supports_documents(kb_id: str, operation: str) -> None:
        """测试桩：跳过文档能力校验。"""
        return None

    async def fake_add_file_record(kb_id: str, item_path: str, params: dict, operator_id: str | None = None):
        """测试桩：捕获创建记录参数并返回新文件元数据。"""
        captured["kb_id"] = kb_id
        captured["item"] = item_path
        captured["params"] = params
        captured["operator_id"] = operator_id
        return {"file_id": "file_1", "status": "uploaded", "filename": "demo.txt"}

    async def fail_enqueue(*_args, **_kwargs):
        """测试桩：一旦被调用即失败，断言上传记录路由不会派发后台任务。"""
        raise AssertionError("documents/add must not enqueue tasker work")

    monkeypatch.setattr(
        knowledge_router,
        "_ensure_database_supports_documents",
        fake_ensure_database_supports_documents,
    )
    monkeypatch.setattr(knowledge_router.knowledge_base, "add_file_record", fake_add_file_record)
    monkeypatch.setattr(knowledge_router.tasker, "enqueue", fail_enqueue)

    result = await knowledge_router.add_uploaded_documents(
        "kb_1",
        knowledge_router.AddUploadedDocumentsRequest(
            items=[item],
            params={
                "content_hashes": {item: "hash_1"},
                "file_sizes": {item: 4},
                "source_paths": {item: "docs/demo.txt"},
            },
        ),
        current_user=SimpleNamespace(uid="uid-user"),
    )

    assert result["status"] == "success"
    assert result["added"] == 1
    assert result["failed"] == 0
    assert result["items"][0]["file_id"] == "file_1"
    assert captured == {
        "kb_id": "kb_1",
        "item": item,
        "params": {
            "content_hashes": {item: "hash_1"},
            "file_sizes": {item: 4},
            "source_path": "docs/demo.txt",
        },
        "operator_id": "uid-user",
    }


async def test_virtual_folder_migration_uses_registered_durable_handler(monkeypatch):
    """验证虚拟文件夹迁移路由通过去重任务入队，且注册的任务定义能加载并执行迁移处理器。"""
    captured = {}

    async def fake_ensure_database_supports_documents(kb_id: str, operation: str) -> None:
        """测试桩：记录能力校验参数。"""
        captured["ensure"] = (kb_id, operation)

    async def fake_enqueue_unique_by_payload(**kwargs):
        """测试桩：记录去重入队参数并返回任务对象。"""
        captured["enqueue"] = kwargs
        return SimpleNamespace(id="task_migration_1"), True

    async def fake_migrate(context, *, kb_id: str, operator_id: str):
        """测试桩：记录迁移处理器收到的负载、kb_id 与操作人并返回处理结果。"""
        captured["handler"] = (context.payload, kb_id, operator_id)
        return {"processed_steps": 1}

    monkeypatch.setattr(
        knowledge_router,
        "_ensure_database_supports_documents",
        fake_ensure_database_supports_documents,
    )
    monkeypatch.setattr(knowledge_router.tasker, "enqueue_unique_by_payload", fake_enqueue_unique_by_payload)
    monkeypatch.setattr(knowledge_task_service.knowledge_folder_service, "migrate_virtual_folder_data", fake_migrate)

    response = await knowledge_router.start_virtual_folder_migration(
        "kb_1",
        current_user=SimpleNamespace(uid="uid-user"),
    )

    assert response == {"task_id": "task_migration_1", "created": True}
    assert captured["ensure"] == ("kb_1", "虚拟文件夹转换")
    assert captured["enqueue"] == {
        "name": "转换知识库历史虚拟文件夹",
        "task_type": knowledge_router.VIRTUAL_FOLDER_MIGRATION_TASK_TYPE,
        "payload": {"kb_id": "kb_1", "operator_id": "uid-user"},
        "payload_match": {"kb_id": "kb_1"},
    }

    definition = get_task_definition(knowledge_router.VIRTUAL_FOLDER_MIGRATION_TASK_TYPE)
    result = await definition.load_handler()(FakeTaskContext(captured["enqueue"]["payload"]))

    assert result == {"processed_steps": 1}
    assert captured["handler"] == (
        {"kb_id": "kb_1", "operator_id": "uid-user"},
        "kb_1",
        "uid-user",
    )


async def test_parse_documents_accepts_payload_with_params(monkeypatch):
    """parse_documents 支持传入包含 params 的对象并更新文件参数。"""
    captured = {"updated": [], "parsed": []}

    async def fake_ensure_database_supports_documents(kb_id: str, operation: str) -> KnowledgeBaseDetail:
        """测试桩：返回默认知识库详情。"""
        return _database_detail()

    async def fake_get_database_info(kb_id: str) -> KnowledgeBaseDetail:
        """测试桩：返回默认知识库详情。"""
        return _database_detail()

    async def fake_update_file_params(kb_id: str, file_id: str, params: dict, operator_id: str | None = None):
        """测试桩：记录文件参数更新调用。"""
        captured["updated"].append({"kb_id": kb_id, "file_id": file_id, "params": params, "operator_id": operator_id})

    async def fake_parse_file(kb_id: str, file_id: str, operator_id: str | None = None, **_kwargs):
        """测试桩：记录解析调用参数并返回已解析结果。"""
        captured["parsed"].append({"kb_id": kb_id, "file_id": file_id, "operator_id": operator_id})
        return {"file_id": file_id, "status": "parsed"}

    async def fake_enqueue(name: str, task_type: str, payload: dict):
        """测试桩：捕获任务负载并同步执行知识解析任务。"""
        captured["payload"] = payload
        await knowledge_task_service.run_knowledge_parse(FakeTaskContext(payload))
        return SimpleNamespace(id="task_parse_1")

    monkeypatch.setattr(
        knowledge_router,
        "_ensure_database_supports_documents",
        fake_ensure_database_supports_documents,
    )
    monkeypatch.setattr(knowledge_router.knowledge_base, "get_database_info", fake_get_database_info)
    monkeypatch.setattr(knowledge_router.knowledge_base, "update_file_params", fake_update_file_params)
    monkeypatch.setattr(knowledge_router.knowledge_base, "parse_file", fake_parse_file)
    monkeypatch.setattr(knowledge_router.tasker, "enqueue", fake_enqueue)

    params = {"ocr_engine": "rapid_ocr"}
    result = await knowledge_router.parse_documents(
        "kb_1",
        payload=knowledge_router.ParseDocumentsRequest(file_ids=["file_1"], params=params),
        current_user=SimpleNamespace(uid="uid-user"),
    )

    assert result["status"] == "queued"
    assert captured["payload"]["params"] == params
    assert captured["updated"] == [{"kb_id": "kb_1", "file_id": "file_1", "params": params, "operator_id": "uid-user"}]
    assert captured["parsed"] == [{"kb_id": "kb_1", "file_id": "file_1", "operator_id": "uid-user"}]


async def test_parse_pending_documents_uses_params(monkeypatch):
    """parse_pending_documents 支持接收 params 并在执行中应用更新。"""
    captured = {"updated": [], "parsed": []}

    async def fake_ensure_database_supports_documents(kb_id: str, operation: str) -> KnowledgeBaseDetail:
        """测试桩：返回待解析数量为 1 的知识库详情。"""
        return _database_detail(pending_parse_count=1)

    async def fake_get_database_info(kb_id: str) -> KnowledgeBaseDetail:
        """测试桩：返回待解析数量为 1 的知识库详情。"""
        return _database_detail(pending_parse_count=1)

    async def fake_list_document_file_ids_by_statuses(kb_id: str, *, statuses, after_file_id, limit):
        """测试桩：首页返回一个待解析文件、后续页返回空。"""
        return ["file_pending_1"] if after_file_id is None else []

    async def fake_update_file_params(kb_id: str, file_id: str, params: dict, operator_id: str | None = None):
        """测试桩：记录文件参数更新调用。"""
        captured["updated"].append({"kb_id": kb_id, "file_id": file_id, "params": params, "operator_id": operator_id})

    async def fake_parse_file(kb_id: str, file_id: str, operator_id: str | None = None, **_kwargs):
        """测试桩：记录解析调用参数并返回已解析结果。"""
        captured["parsed"].append({"kb_id": kb_id, "file_id": file_id, "operator_id": operator_id})
        return {"file_id": file_id, "status": "parsed"}

    async def fake_enqueue_unique_by_payload(**kwargs):
        """测试桩：捕获任务负载并同步执行知识解析任务。"""
        captured["payload"] = kwargs["payload"]
        await knowledge_task_service.run_knowledge_parse(FakeTaskContext(kwargs["payload"]))
        return SimpleNamespace(id="task_pending_1"), True

    monkeypatch.setattr(
        knowledge_router,
        "_ensure_database_supports_documents",
        fake_ensure_database_supports_documents,
    )
    monkeypatch.setattr(knowledge_router.knowledge_base, "get_database_info", fake_get_database_info)
    monkeypatch.setattr(
        knowledge_router.knowledge_base,
        "list_document_file_ids_by_statuses",
        fake_list_document_file_ids_by_statuses,
    )
    monkeypatch.setattr(knowledge_router.knowledge_base, "update_file_params", fake_update_file_params)
    monkeypatch.setattr(knowledge_router.knowledge_base, "parse_file", fake_parse_file)
    monkeypatch.setattr(knowledge_router.tasker, "enqueue_unique_by_payload", fake_enqueue_unique_by_payload)

    params = {"ocr_engine": "rapid_ocr"}
    result = await knowledge_router.parse_pending_documents(
        "kb_1",
        payload=knowledge_router.PendingParseDocumentsRequest(params=params),
        current_user=SimpleNamespace(uid="uid-user"),
    )

    assert result["status"] == "queued"
    assert captured["payload"]["params"] == params
    assert captured["updated"] == [
        {"kb_id": "kb_1", "file_id": "file_pending_1", "params": params, "operator_id": "uid-user"}
    ]
    assert captured["parsed"] == [{"kb_id": "kb_1", "file_id": "file_pending_1", "operator_id": "uid-user"}]
