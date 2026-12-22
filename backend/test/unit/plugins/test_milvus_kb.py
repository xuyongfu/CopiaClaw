"""MilvusKB 单元测试：覆盖查询模式与 BM25/hybrid 检索、集合与 chunk 写入/删除、索引与取消状态、资源清理及数据不一致检测等关键路径。"""
import asyncio
import threading
import types

import pytest
from pymilvus import CollectionSchema, DataType, FieldSchema, Function, FunctionType

import copiaclaw.knowledge.implementations.milvus as milvus_module
from copiaclaw.knowledge.base import FileStatus, KnowledgeBase
from copiaclaw.knowledge.chunking.ragflow_like.nlp import count_tokens
from copiaclaw.knowledge.implementations.milvus import (
    CONTENT_ANALYZER_PARAMS,
    CONTENT_SPARSE_FIELD,
    VECTOR_METRIC_TYPE,
    MilvusKB,
)
from copiaclaw.knowledge.read_models import KnowledgeBaseConfig

EMBEDDING_MODEL_SPEC = "test-provider:test-embedding"


def make_query_config() -> KnowledgeBaseConfig:
    """构造指向本地 Milvus 测试知识库的最小 KnowledgeBaseConfig。"""
    return KnowledgeBaseConfig(
        kb_id="db",
        kb_type="milvus",
        embedding_model_spec=EMBEDDING_MODEL_SPEC,
    )


class FakeHit:
    """模拟 pymilvus 命中对象，提供 distance 与 entity 字段。"""
    def __init__(self, content: str, distance: float):
        """保存距离并按固定 chunk/file 元数据组装 entity。"""
        self.distance = distance
        self.entity = {
            "content": content,
            "chunk_id": "chunk-1",
            "file_id": "file-1",
            "chunk_index": 0,
        }


class FakeCollection:
    """记录检索/插入调用的假 Milvus 集合，返回可控 distance 的命中结果。"""
    def __init__(self, distance: float = 0.8):
        """初始化调用记录列表与默认命中距离。"""
        self.search_calls = []
        self.hybrid_calls = []
        self.insert_calls = []
        self.distance = distance

    def search(self, **kwargs):
        """记录向量或 BM25 search 参数并返回单条 FakeHit。"""
        self.search_calls.append(kwargs)
        return [[FakeHit("BM25 result", self.distance)]]

    def hybrid_search(self, **kwargs):
        """记录原生混合检索参数并返回单条 FakeHit。"""
        self.hybrid_calls.append(kwargs)
        return [[FakeHit("Hybrid result", self.distance)]]

    def insert(self, entities):
        """记录实体列式插入调用。"""
        self.insert_calls.append(entities)


def make_kb(collection: FakeCollection) -> MilvusKB:
    """构造绕过 __init__ 的 MilvusKB，并注入内存集合、embedding 与来源回填桩。"""
    kb = MilvusKB.__new__(MilvusKB)
    kb._get_embedding_function = lambda embedding_model_spec, **kwargs: lambda texts: [[0.1, 0.2] for _ in texts]

    async def get_collection(kb_id: str, embedding_model_spec: str | None):
        """按固定集合返回传入的 FakeCollection，忽略知识库与模型参数。"""
        del kb_id, embedding_model_spec
        return collection

    async def hydrate_chunk_sources(kb_id: str, chunks: list[dict]) -> None:
        """为每个检索结果补写 metadata.source，模拟文件来源回填。"""
        for chunk in chunks:
            chunk["metadata"]["source"] = "demo.md"

    kb._get_or_create_milvus_collection = get_collection
    kb._hydrate_chunk_sources = hydrate_chunk_sources
    return kb


def make_file_record(**overrides):
    """构造文件元数据记录，默认已解析并允许通过 overrides 覆盖字段。"""
    data = {
        "file_id": "file-1",
        "kb_id": "db",
        "parent_id": None,
        "filename": "demo.md",
        "file_type": "md",
        "path": "/tmp/demo.md",
        "minio_url": None,
        "markdown_file": "minio://parsed/db/file-1.md",
        "status": FileStatus.PARSED,
        "content_hash": None,
        "file_size": 0,
        "chunk_count": 0,
        "token_count": 0,
        "content_type": "file",
        "processing_params": {},
        "is_folder": False,
        "error_message": None,
        "created_by": None,
        "updated_by": None,
        "created_at": None,
        "updated_at": None,
        "original_filename": None,
    }
    data.update(overrides)
    return types.SimpleNamespace(**data)


class FakeKnowledgeFileRepository:
    """内存版 KnowledgeFileRepository，记录更新/删除调用并按状态条件更新记录。"""
    def __init__(self, records: dict[str, types.SimpleNamespace]):
        """保存记录字典及各类写入调用记录。"""
        self.records = records
        self.update_calls = []
        self.conditional_update_calls = []
        self.deleted = []

    async def get_by_file_id(self, file_id: str):
        """按 file_id 返回内存记录或 None。"""
        return self.records.get(file_id)

    async def update_fields_if_status(self, *, kb_id: str, file_id: str, allowed_statuses: set[str], data: dict):
        """仅当记录存在、归属 kb 且状态在允许集合内时更新字段，并记录条件更新调用。"""
        record = self.records.get(file_id)
        self.conditional_update_calls.append((kb_id, file_id, set(allowed_statuses), dict(data)))
        if record is None or record.kb_id != kb_id or record.status not in allowed_statuses:
            return None
        for key, value in data.items():
            setattr(record, key, value)
        return record

    async def update_fields(self, *, file_id: str, data: dict, kb_id: str | None = None):
        """让出事件循环后按 file_id/kb 过滤更新记录并记录调用，缺失时返回 None。"""
        await asyncio.sleep(0)
        record = self.records.get(file_id)
        if record is None or (kb_id and record.kb_id != kb_id):
            return None
        for key, value in data.items():
            setattr(record, key, value)
        self.update_calls.append((file_id, kb_id, dict(data)))
        return record

    async def get_filenames_by_file_ids(self, *, kb_id: str, file_ids: list[str]):
        """返回给定 kb 内 file_id 到 filename 的映射，跳过缺失或跨库记录。"""
        return {
            file_id: record.filename
            for file_id in file_ids
            if (record := self.records.get(file_id)) is not None and record.kb_id == kb_id
        }

    async def list_file_ids_by_filename_contains(self, *, kb_id: str, filename_pattern: str, limit: int = 10_000):
        """按文件名不区分大小写子串筛选指定知识库的 file_id，并受 limit 限制。"""
        return [
            file_id
            for file_id, record in self.records.items()
            if record.kb_id == kb_id and filename_pattern.lower() in record.filename.lower()
        ][:limit]

    async def delete(self, file_id: str) -> None:
        """从内存记录中移除 file_id 并记录删除调用。"""
        self.deleted.append(file_id)
        self.records.pop(file_id, None)


def patch_file_repository(monkeypatch, file_repo: FakeKnowledgeFileRepository) -> None:
    """将生产代码引用的 KnowledgeFileRepository 替换为指定内存实例。"""
    monkeypatch.setattr("copiaclaw.repositories.knowledge_file_repository.KnowledgeFileRepository", lambda: file_repo)
    monkeypatch.setattr("copiaclaw.knowledge.implementations.milvus.KnowledgeFileRepository", lambda: file_repo)


def make_chunk(index: int, content: str = "content") -> dict:
    """构造带固定 file 归属与序号的最小 chunk 字典。"""
    return {
        "id": f"id-{index}",
        "chunk_id": f"chunk-{index}",
        "file_id": "file-1",
        "chunk_index": index,
        "content": content,
    }


async def test_cleanup_database_resources_offloads_milvus_cleanup(monkeypatch):
    """验证清理资源始终在工作线程执行 Milvus 与图集合删除，再调用基类数据库清理。"""
    kb = MilvusKB.__new__(MilvusKB)
    kb.connection_alias = "test-alias"
    event_loop_thread = threading.get_ident()
    cleanup_threads = []
    calls = []

    def record_cleanup(name):
        """记录当前线程 ID 与清理步骤名，用于验证 offload 与顺序。"""
        cleanup_threads.append(threading.get_ident())
        calls.append(name)

    monkeypatch.setattr(
        "copiaclaw.knowledge.implementations.milvus.utility.has_collection",
        lambda kb_id, using: record_cleanup("has_collection") or True,
    )
    monkeypatch.setattr(
        "copiaclaw.knowledge.implementations.milvus.utility.drop_collection",
        lambda kb_id, using: record_cleanup("drop_collection"),
    )

    class FakeGraphVectorStore:
        """记录构造与图集合删除调用的假图向量存储。"""
        def __init__(self):
            """在实例化时记录 graph_init 步骤。"""
            record_cleanup("graph_init")

        def drop_graph_collections(self, kb_id):
            """记录 drop_graph_collections 步骤。"""
            record_cleanup("drop_graph_collections")

    monkeypatch.setattr(
        "copiaclaw.knowledge.graphs.milvus_graph_vector_store.MilvusGraphVectorStore",
        FakeGraphVectorStore,
    )

    async def delete_base(self, kb_id):
        """基类清理替身，记录 delete_base 步骤并返回固定成功结果。"""
        calls.append("delete_base")
        return {"message": "删除成功"}

    monkeypatch.setattr(KnowledgeBase, "cleanup_database_resources", delete_base)

    result = await kb.cleanup_database_resources("db")

    assert result == {"message": "删除成功"}
    assert calls == ["has_collection", "drop_collection", "graph_init", "drop_graph_collections", "delete_base"]
    assert cleanup_threads
    assert all(thread_id != event_loop_thread for thread_id in cleanup_threads)


async def test_detect_data_inconsistencies_stays_in_milvus_executor(monkeypatch):
    """验证不一致检测只报告孤儿集合与缺少元数据文件的向量集合。"""
    kb = MilvusKB.__new__(MilvusKB)
    kb.connection_alias = "test-alias"

    class FakeCollection:
        """根据集合名提供实体数量与描述，并断言使用指定连接别名。"""
        def __init__(self, name: str, using: str):
            """保存对应集合的 num_entities 与 description。"""
            assert using == "test-alias"
            self.num_entities = 4 if name == "kb_managed" else 2
            self.description = f"collection:{name}"

    class FakeRepository:
        """提供指定知识库文件统计的假文件仓储。"""
        async def get_kb_file_stats(self, kb_id: str):
            """断言查询的知识库 ID 并返回零文件统计。"""
            assert kb_id == "kb_managed"
            return {"file_count": 0}

    monkeypatch.setattr(milvus_module.utility, "list_collections", lambda using: ["kb_managed", "kb_orphan"])
    monkeypatch.setattr(milvus_module.utility, "has_collection", lambda name, using: name == "kb_managed")
    monkeypatch.setattr(milvus_module, "Collection", FakeCollection)
    monkeypatch.setattr(milvus_module, "KnowledgeFileRepository", FakeRepository)

    result = await kb.detect_data_inconsistencies({"kb_managed"}, {"kb_managed"})

    assert [item["collection_name"] for item in result["missing_collections"]] == ["kb_orphan"]
    assert result["missing_files"] == [
        {
            "kb_id": "kb_managed",
            "vector_count": 4,
            "metadata_files_count": 0,
            "detected_at": result["missing_files"][0]["detected_at"],
        }
    ]


def test_build_chunk_pg_records_preserves_extraction_result():
    """验证构造 PG chunk 记录时保留 extraction_result 字段。"""
    kb = MilvusKB.__new__(MilvusKB)

    records = kb._build_chunk_pg_records(
        "db",
        [
            {
                "chunk_id": "chunk-1",
                "file_id": "file-1",
                "chunk_index": 0,
                "content": "content",
                "extraction_result": {"entities": ["alpha"]},
            }
        ],
    )

    assert records[0]["extraction_result"] == {"entities": ["alpha"]}


async def test_embed_and_store_chunks_batches_embedding_and_insert():
    """验证 450 条 chunk 按 200 分批嵌入并按相同批次边界写入存储。"""
    kb = MilvusKB.__new__(MilvusKB)
    chunks = [make_chunk(index, content=f"text-{index}") for index in range(450)]
    embedding_calls = []
    store_calls = []

    async def embedding_function(texts):
        """记录每批文本并返回按文本长度生成的向量。"""
        embedding_calls.append(list(texts))
        return [[float(len(text))] for text in texts]

    async def insert_chunks_to_stores(kb_id, file_id, collection, batch_chunks, embeddings, **kwargs):
        """记录每批写入参数与对应 embedding。"""
        store_calls.append(
            {
                "kb_id": kb_id,
                "file_id": file_id,
                "chunks": list(batch_chunks),
                "embeddings": list(embeddings),
                "kwargs": kwargs,
            }
        )

    kb._insert_chunks_to_stores = insert_chunks_to_stores

    await kb._embed_and_store_chunks(
        "db",
        "file-1",
        FakeCollection(),
        chunks,
        embedding_function,
        chunk_batch_size=200,
    )

    assert [len(call) for call in embedding_calls] == [200, 200, 50]
    assert [len(call["chunks"]) for call in store_calls] == [200, 200, 50]
    assert store_calls[0]["chunks"][0]["chunk_id"] == "chunk-0"
    assert store_calls[1]["chunks"][0]["chunk_id"] == "chunk-200"
    assert store_calls[2]["chunks"][0]["chunk_id"] == "chunk-400"
    assert all(call["kwargs"] == {} for call in store_calls)


def test_calculate_chunk_stats_counts_chunks_and_tokens():
    """验证 chunk 统计返回块数及按 count_tokens 汇总的 token 数。"""
    kb = MilvusKB.__new__(MilvusKB)
    chunks = [make_chunk(0, content="alpha beta"), make_chunk(1, content="中文")]

    stats = kb._calculate_chunk_stats(chunks)

    assert stats == {
        "chunk_count": 2,
        "token_count": count_tokens("alpha beta") + count_tokens("中文"),
    }


async def test_index_file_persists_chunk_stats(monkeypatch):
    """验证 index_file 先清理旧 chunk，写入新 chunk 后持久化统计与 INDEXED 状态。"""
    kb = MilvusKB.__new__(MilvusKB)
    file_repo = FakeKnowledgeFileRepository({"file-1": make_file_record()})
    patch_file_repository(monkeypatch, file_repo)
    collection = FakeCollection()
    deleted_files = []
    store_calls = []
    chunks = [make_chunk(0, content="alpha beta"), make_chunk(1, content="中文")]

    async def get_collection(kb_id, embedding_model_spec):
        """返回预设 FakeCollection。"""
        del kb_id, embedding_model_spec
        return collection

    async def read_markdown(path):
        """返回固定 Markdown 文本，替代 MinIO 读取。"""
        return "# demo"

    async def embedding_function(texts):
        """返回固定二维向量列表。"""
        return [[0.1, 0.2] for _ in texts]

    async def delete_file_chunks_only(kb_id, file_id):
        """记录被清理的 kb/file，替代旧 chunk 删除。"""
        deleted_files.append((kb_id, file_id))

    async def embed_and_store_chunks(kb_id, file_id, collection_arg, chunk_records, embedding_fn):
        """记录待写入的 chunk 与 embedding 函数，替代真实双写。"""
        store_calls.append((kb_id, file_id, collection_arg, list(chunk_records), embedding_fn))

    kb._get_or_create_milvus_collection = get_collection
    kb._read_markdown_from_minio = read_markdown
    kb._split_text_into_chunks = lambda text, file_id, filename, params: chunks
    kb._get_embedding_function = lambda embedding_model_spec: embedding_function
    kb.delete_file_chunks_only = delete_file_chunks_only
    kb._embed_and_store_chunks = embed_and_store_chunks

    async def get_system_options(_option, _db=None):
        """返回嵌入模型配置，替代系统选项读取。"""
        return {"embed_model": EMBEDDING_MODEL_SPEC}

    monkeypatch.setattr(type(milvus_module.system_options), "get", get_system_options)

    result = await kb.index_file(
        "db",
        "file-1",
        operator_id="user-1",
        params={},
        embedding_model_spec=EMBEDDING_MODEL_SPEC,
        additional_params={},
    )

    assert deleted_files == [("db", "file-1")]
    assert len(store_calls) == 1
    assert [chunk["chunk_id"] for chunk in store_calls[0][3]] == ["chunk-0", "chunk-1"]
    assert result["status"] == FileStatus.INDEXED
    assert result["chunk_count"] == 2
    assert result["token_count"] == count_tokens("alpha beta") + count_tokens("中文")
    assert file_repo.records["file-1"].chunk_count == result["chunk_count"]
    assert file_repo.conditional_update_calls[0][3]["status"] == FileStatus.INDEXING
    assert file_repo.conditional_update_calls[-1][3]["status"] == FileStatus.INDEXED


@pytest.mark.parametrize(
    ("operation", "expected_status", "expected_message"),
    [
        ("parse", FileStatus.ERROR_PARSING, "File parsing was cancelled"),
        ("index", FileStatus.ERROR_INDEXING, "File indexing was cancelled"),
    ],
)
async def test_cancellation_marks_file_retryable(monkeypatch, operation, expected_status, expected_message):
    """验证解析/索引阶段被取消时总会保存可重试的错误状态与消息。"""
    kb = MilvusKB.__new__(MilvusKB)
    if operation == "parse":
        file_repo = FakeKnowledgeFileRepository(
            {"file-1": make_file_record(markdown_file=None, status=FileStatus.UPLOADED)}
        )
        patch_file_repository(monkeypatch, file_repo)
        started = asyncio.Event()

        async def cancelled_step(*args, **kwargs):
            """解析阶段阻塞点：标记已开始后永久挂起，等待测试取消。"""
            started.set()
            await asyncio.Event().wait()

        monkeypatch.setattr("copiaclaw.services.ocr_service.parse_document", cancelled_step)
        task = asyncio.create_task(
            kb.parse_file(
                "db",
                "file-1",
                operator_id="user-1",
                additional_params={},
            )
        )
    else:
        file_repo = FakeKnowledgeFileRepository({"file-1": make_file_record()})
        patch_file_repository(monkeypatch, file_repo)
        started = asyncio.Event()

        async def get_collection(kb_id, embedding_model_spec):
            """返回预设 FakeCollection。"""
            del kb_id, embedding_model_spec
            return FakeCollection()

        async def cancelled_step(path):
            """索引阶段阻塞点：标记已开始后永久挂起，替代 Markdown 读取。"""
            started.set()
            await asyncio.Event().wait()

        kb._get_or_create_milvus_collection = get_collection
        kb._get_embedding_function = lambda embedding_model_spec: None
        kb._read_markdown_from_minio = cancelled_step

        async def get_system_options(_option, _db=None):
            """返回嵌入模型配置，替代系统选项读取。"""
            return {"embed_model": EMBEDDING_MODEL_SPEC}

        monkeypatch.setattr(type(milvus_module.system_options), "get", get_system_options)
        task = asyncio.create_task(
            kb.index_file(
                "db",
                "file-1",
                operator_id="user-1",
                params={},
                embedding_model_spec=EMBEDDING_MODEL_SPEC,
                additional_params={},
            )
        )

    await asyncio.wait_for(started.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    record = file_repo.records["file-1"]
    assert record.status == expected_status
    assert record.error_message == expected_message


async def test_delete_file_chunks_only_resets_file_stats(monkeypatch):
    """验证仅删除文件 chunk 时同步清理 chunk 记录与 Milvus，并重置文件统计字段。"""
    repos = []

    class FakeChunkRepo:
        """记录 chunk 删除调用并提供图谱索引计数/删除桩。"""
        def __init__(self):
            """初始化删除调用记录并登记实例。"""
            self.delete_calls = []
            repos.append(self)

        async def count_graph_indexed_by_file_id(self, file_id):
            """返回 0，避免触发图谱删除分支。"""
            return 0

        async def delete_by_file_id(self, file_id):
            """记录被删除的 file_id 并返回删除数量。"""
            self.delete_calls.append(file_id)
            return 2

    monkeypatch.setattr("copiaclaw.knowledge.implementations.milvus.KnowledgeChunkRepository", FakeChunkRepo)
    file_repo = FakeKnowledgeFileRepository(
        {"file-1": make_file_record(chunk_count=2, token_count=10, status=FileStatus.INDEXED)}
    )
    patch_file_repository(monkeypatch, file_repo)
    kb = MilvusKB.__new__(MilvusKB)

    async def get_collection(kb_id):
        """返回 None，表示无需访问 Milvus 集合。"""
        del kb_id
        return None

    kb._get_existing_milvus_collection = get_collection

    await kb.delete_file_chunks_only("db", "file-1")

    assert repos[0].delete_calls == ["file-1"]
    assert file_repo.records["file-1"].chunk_count == 0
    assert file_repo.records["file-1"].token_count == 0
    assert file_repo.update_calls == [("file-1", "db", {"chunk_count": 0, "token_count": 0})]


async def test_collection_lifecycle_calls_are_offloaded_from_event_loop(monkeypatch):
    """验证集合创建、加载与存在性检查均在工作线程执行。"""
    kb = MilvusKB.__new__(MilvusKB)
    kb.collections = {}
    kb.connection_alias = "test-alias"
    event_loop_thread = threading.get_ident()
    call_threads: list[int] = []
    collection = object()

    def create_collection(_kb_id, _embedding_model_spec):
        """在创建集合时记录当前线程并返回固定集合。"""
        call_threads.append(threading.get_ident())
        return collection

    class LoadableCollection:
        """提供 load() 并记录其执行线程的集合替身。"""
        def load(self):
            """记录 load 调用线程。"""
            call_threads.append(threading.get_ident())

    def has_collection(*_args, **_kwargs):
        """记录存在性检查线程并返回 False。"""
        call_threads.append(threading.get_ident())
        return False

    monkeypatch.setattr(kb, "_create_kb_instance_sync", create_collection)
    monkeypatch.setattr(milvus_module.utility, "has_collection", has_collection)

    assert await kb._create_kb_instance("db", EMBEDDING_MODEL_SPEC) is collection
    await kb._initialize_kb_instance(LoadableCollection())
    assert await kb._get_existing_milvus_collection("db") is None

    assert len(call_threads) == 3
    assert all(thread_id != event_loop_thread for thread_id in call_threads)


async def test_milvus_chunk_delete_is_offloaded_from_event_loop():
    """验证 Milvus chunk 查询与删除同步调用被转移到事件循环之外。"""
    kb = MilvusKB.__new__(MilvusKB)
    event_loop_thread = threading.get_ident()
    call_threads: list[int] = []

    class FakeCollection:
        """记录 query/delete 调用线程的假集合。"""
        def query(self, **_kwargs):
            """记录当前线程并返回一条命中记录。"""
            call_threads.append(threading.get_ident())
            return [{"id": "chunk-1"}]

        def delete(self, _expr):
            """记录当前线程，模拟按表达式删除。"""
            call_threads.append(threading.get_ident())

    await kb._delete_file_chunks_from_milvus(FakeCollection(), "file-1")

    assert len(call_threads) == 2
    assert all(thread_id != event_loop_thread for thread_id in call_threads)


async def test_insert_chunks_to_stores_inserts_current_batch(monkeypatch):
    """验证单批 chunk 以列式实体写入 Milvus，并按 chunk_id 批量 upsert 到 PostgreSQL。"""
    repos = []

    class FakeChunkRepo:
        """记录 upsert 与删除调用的假 chunk 仓储。"""
        def __init__(self):
            """初始化调用记录并登记实例。"""
            self.upsert_calls = []
            self.delete_calls = []
            repos.append(self)

        async def batch_upsert(self, chunks):
            """记录待 upsert 的 chunk 并返回空列表。"""
            self.upsert_calls.append(chunks)
            return []

        async def delete_by_file_id(self, file_id):
            """记录删除调用并返回 0。"""
            self.delete_calls.append(file_id)
            return 0

    monkeypatch.setattr("copiaclaw.knowledge.implementations.milvus.KnowledgeChunkRepository", FakeChunkRepo)
    kb = MilvusKB.__new__(MilvusKB)
    collection = FakeCollection()
    chunks = [make_chunk(index) for index in range(3)]
    embeddings = [[0.1, 0.2] for _ in chunks]

    await kb._insert_chunks_to_stores("db", "file-1", collection, chunks, embeddings)

    assert len(collection.insert_calls) == 1
    assert collection.insert_calls[0][0] == ["id-0", "id-1", "id-2"]
    assert collection.insert_calls[0][5] == embeddings
    assert len(repos[0].upsert_calls) == 1
    assert [record["chunk_id"] for record in repos[0].upsert_calls[0]] == ["chunk-0", "chunk-1", "chunk-2"]


async def test_insert_chunks_to_stores_rolls_back_file_when_milvus_insert_fails(monkeypatch):
    """验证 Milvus 插入失败时回滚该文件的 PostgreSQL chunks 与 Milvus 数据并重抛异常。"""
    repos = []

    class FakeChunkRepo:
        """记录 upsert 与删除调用的假 chunk 仓储。"""
        def __init__(self):
            """初始化调用记录并登记实例。"""
            self.upsert_calls = []
            self.delete_calls = []
            repos.append(self)

        async def batch_upsert(self, chunks):
            """记录待 upsert 的 chunk 并返回空列表。"""
            self.upsert_calls.append(chunks)
            return []

        async def delete_by_file_id(self, file_id):
            """记录回滚删除的 file_id 并返回 0。"""
            self.delete_calls.append(file_id)
            return 0

    class FailingCollection(FakeCollection):
        """在 insert 记录后抛错的集合替身。"""
        def insert(self, entities):
            """先执行父类记录再抛出 RuntimeError，模拟 Milvus 写入失败。"""
            super().insert(entities)
            raise RuntimeError("milvus boom")

    monkeypatch.setattr("copiaclaw.knowledge.implementations.milvus.KnowledgeChunkRepository", FakeChunkRepo)
    kb = MilvusKB.__new__(MilvusKB)
    collection = FailingCollection()
    milvus_delete_calls = []

    async def delete_file_chunks_from_milvus(collection_arg, file_id):
        """记录回滚 Milvus 调用参数。"""
        milvus_delete_calls.append((collection_arg, file_id))

    kb._delete_file_chunks_from_milvus = delete_file_chunks_from_milvus
    chunks = [make_chunk(index) for index in range(2)]
    embeddings = [[0.1, 0.2] for _ in chunks]

    with pytest.raises(RuntimeError, match="milvus boom"):
        await kb._insert_chunks_to_stores("db", "file-1", collection, chunks, embeddings)

    assert repos[0].delete_calls == ["file-1"]
    assert milvus_delete_calls == [(collection, "file-1")]


async def test_keyword_mode_uses_milvus_bm25_search():
    """验证 keyword 模式使用 BM25 稀疏字段、top_k 与 drop_ratio_search 参数。"""
    collection = FakeCollection()
    kb = make_kb(collection)
    config = make_query_config()

    chunks = await kb.aquery(
        "alpha beta",
        "db",
        config=config,
        search_mode="keyword",
        bm25_top_k=7,
        bm25_drop_ratio_search=0.2,
    )

    assert chunks[0]["content"] == "BM25 result"
    assert chunks[0]["bm25_score"] == 0.8
    search_call = collection.search_calls[0]
    assert search_call["data"] == ["alpha beta"]
    assert search_call["anns_field"] == CONTENT_SPARSE_FIELD
    assert search_call["param"] == {
        "metric_type": "BM25",
        "params": {"drop_ratio_search": 0.2},
    }
    assert search_call["limit"] == 7


async def test_vector_mode_ignores_metric_type_override():
    """验证 vector 模式忽略传入 metric_type 并使用固定向量度量。"""
    collection = FakeCollection()
    kb = make_kb(collection)
    config = make_query_config()

    chunks = await kb.aquery(
        "vector query",
        "db",
        config=config,
        search_mode="vector",
        metric_type="L2",
    )

    assert chunks[0]["content"] == "BM25 result"
    search_call = collection.search_calls[0]
    assert search_call["anns_field"] == "embedding"
    assert search_call["param"]["metric_type"] == VECTOR_METRIC_TYPE


async def test_hybrid_mode_uses_milvus_native_hybrid_search():
    """验证 hybrid 模式构造向量与 BM25 双请求并按权重执行原生混合检索。"""
    collection = FakeCollection()
    kb = make_kb(collection)
    config = make_query_config()

    chunks = await kb.aquery(
        "hybrid query",
        "db",
        config=config,
        search_mode="hybrid",
        final_top_k=3,
        bm25_top_k=8,
        vector_weight=0.6,
        bm25_weight=0.4,
    )

    assert chunks[0]["content"] == "Hybrid result"
    assert chunks[0]["hybrid_score"] == 0.8
    hybrid_call = collection.hybrid_calls[0]
    assert hybrid_call["limit"] == 3
    assert hybrid_call["rerank"]._weights == [0.6, 0.4]

    vector_request, bm25_request = hybrid_call["reqs"]
    assert vector_request.anns_field == "embedding"
    assert vector_request.data == [[0.1, 0.2]]
    assert vector_request.param["metric_type"] == VECTOR_METRIC_TYPE
    assert bm25_request.anns_field == CONTENT_SPARSE_FIELD
    assert bm25_request.data == ["hybrid query"]
    assert bm25_request.limit == 8
    assert bm25_request.param["metric_type"] == "BM25"


async def test_hybrid_mode_filters_scores_below_similarity_threshold():
    """验证 hybrid 模式会过滤低于相似度阈值的命中结果。"""
    collection = FakeCollection(distance=0.1)
    kb = make_kb(collection)
    config = make_query_config()

    chunks = await kb.aquery(
        "hybrid query",
        "db",
        config=config,
        search_mode="hybrid",
        final_top_k=3,
        similarity_threshold=0.2,
    )

    assert chunks == []


def test_query_params_config_uses_bm25_parameters():
    """验证查询参数配置暴露 BM25 相关选项并移除旧 keyword_top_k/metric_type 选项。"""
    kb = MilvusKB.__new__(MilvusKB)

    config = kb.get_query_params_config("db")

    option_keys = {option["key"] for option in config["options"]}
    assert "keyword_top_k" not in option_keys
    assert "metric_type" not in option_keys
    assert {
        "bm25_top_k",
        "vector_weight",
        "bm25_weight",
        "bm25_drop_ratio_search",
    } <= option_keys

    search_mode = next(option for option in config["options"] if option["key"] == "search_mode")
    descriptions = {option["value"]: option["description"] for option in search_mode["options"]}
    assert "BM25" in descriptions["keyword"]
    assert "BM25" in descriptions["hybrid"]


def test_collection_supports_bm25_requires_analyzed_content_sparse_field_and_function():
    """验证 BM25 支持检测要求已分析 content、稀疏向量字段与匹配的 BM25 Function。"""
    kb = MilvusKB.__new__(MilvusKB)
    schema = CollectionSchema(
        fields=[
            FieldSchema(name="id", dtype=DataType.VARCHAR, max_length=100, is_primary=True),
            FieldSchema(
                name="content",
                dtype=DataType.VARCHAR,
                max_length=65535,
                enable_analyzer=True,
                analyzer_params=CONTENT_ANALYZER_PARAMS,
            ),
            FieldSchema(name=CONTENT_SPARSE_FIELD, dtype=DataType.SPARSE_FLOAT_VECTOR),
        ],
        functions=[
            Function(
                name="content_bm25",
                input_field_names=["content"],
                output_field_names=[CONTENT_SPARSE_FIELD],
                function_type=FunctionType.BM25,
            )
        ],
    )

    collection = type("Collection", (), {"schema": schema})()

    assert kb._collection_supports_bm25(collection)

@pytest.mark.asyncio
async def test_delete_file_chunks_escapes_file_id_in_milvus_expression():
    """file_id 含引号/反斜杠时删除表达式必须转义，避免构造非法或注入表达式。"""
    kb = MilvusKB.__new__(MilvusKB)
    exprs: list[str] = []

    class CapturingCollection:
        """记录 query 与 delete 表达式参数的假集合。"""

        def query(self, **kwargs):
            """记录查询表达式并返回一条命中。"""
            exprs.append(kwargs["expr"])
            return [{"id": "chunk-1"}]

        def delete(self, expr):
            """记录删除表达式。"""
            exprs.append(expr)

    await kb._delete_file_chunks_from_milvus(CapturingCollection(), 'bad"id\\name')

    assert len(exprs) == 2
    assert '\"' in exprs[0]
    assert "\\" in exprs[0]


def test_milvus_kb_initializes_database_with_connection_alias(monkeypatch):
    """MilvusKB 初始化应把独立 connection_alias 传入数据库列表/创建/切换 API。"""
    calls: list[tuple] = []
    monkeypatch.setattr(milvus_module.connections, "connect", lambda **kwargs: calls.append(("connect", kwargs["alias"])))
    monkeypatch.setattr(
        milvus_module.db,
        "list_database",
        lambda **kwargs: calls.append(("list", kwargs.get("using"))) or ["default"],
    )
    monkeypatch.setattr(
        milvus_module.db,
        "create_database",
        lambda name, **kwargs: calls.append(("create", name, kwargs.get("using"))),
    )
    monkeypatch.setattr(
        milvus_module.db,
        "using_database",
        lambda name, **kwargs: calls.append(("using", name, kwargs.get("using"))),
    )
    kb = MilvusKB.__new__(MilvusKB)
    kb.milvus_token = ""
    kb.milvus_uri = "http://milvus:19530"
    kb.milvus_db = "testdb"
    kb.connection_alias = "alias-test"

    kb._init_connection()

    assert ("list", "alias-test") in calls
    assert ("create", "testdb", "alias-test") in calls
    assert ("using", "testdb", "alias-test") in calls
