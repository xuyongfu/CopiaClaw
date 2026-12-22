"""覆盖 Milvus 图谱抽取归一化、build/reconcile 队列并发与重试、服务配置/状态以及 Neo4j 查询与向量写入契约。"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from copiaclaw.knowledge.graphs.extractors import (
    GraphExtractorFactory,
    LLMGraphExtractor,
    normalize_extraction_result,
)
from copiaclaw.knowledge.graphs.milvus_graph_service import MilvusGraphService
from copiaclaw.knowledge.graphs.milvus_graph_vector_store import MilvusGraphVectorStore


def _raw_graph_node(node_id: str, *, labels: list[str] | None = None, name: str | None = None) -> dict:
    """构造测试用原始图谱节点，默认带 MilvusKB/Entity 标签与 kb_test 属性。"""
    return {
        "id": node_id,
        "labels": labels or ["MilvusKB", "Entity"],
        "properties": {"name": name or node_id, "kb_id": "kb_test"},
    }


def _raw_graph_edge(edge_id: str, source_id: str, target_id: str) -> dict:
    """构造测试用原始图谱边，固定为 RELATED_TO 关系。"""
    return {
        "id": edge_id,
        "type": "RELATED_TO",
        "source_id": source_id,
        "target_id": target_id,
        "properties": {},
    }


def test_normalize_extraction_result_defaults_and_validates_refs():
    """归一化抽取结果时为实体/关系补默认 label，并把关系端点展开为对象引用且写入元数据。"""
    result = normalize_extraction_result(
        {
            "entities": [{"text": "张三"}, {"text": "公司"}],
            "relations": [{"source": "张三", "target": "公司", "text": "任职于"}],
        },
        "llm",
    )

    assert result["entities"][0]["label"] == "Entity"
    assert result["relations"][0]["label"] == "RELATED_TO"
    assert result["relations"][0]["source"] == {"text": "张三", "label": "Entity", "attributes": []}
    assert result["metadata"] == {"extractor_type": "llm", "schema_version": 1}


def test_normalize_extraction_result_accepts_llm_nested_relation_entities():
    """归一化接受 LLM 输出的嵌套关系端点实体，合并到 entities 并保留端点 attributes。"""
    result = normalize_extraction_result(
        {
            "relations": [
                {
                    "source": {
                        "text": "张三",
                        "label": "Person",
                        "attributes": [{"text": "工程师", "label": "Occupation"}],
                    },
                    "target": {"text": "公司", "label": "Organization"},
                    "text": "任职于",
                    "label": "WORKS_AT",
                }
            ]
        },
        "llm",
    )

    assert result["entities"] == [
        {"text": "张三", "label": "Person", "attributes": [{"text": "工程师", "label": "Occupation"}]},
        {"text": "公司", "label": "Organization", "attributes": []},
    ]
    assert result["relations"][0]["source"]["attributes"] == [{"text": "工程师", "label": "Occupation"}]
    assert result["relations"][0]["target"] == {"text": "公司", "label": "Organization", "attributes": []}


@pytest.mark.parametrize(
    "payload",
    [
        {"entities": [{"text": "张三"}], "relations": [{"source": "张三", "target": "不存在", "text": "关系"}]},
        {"entities": [{"text": ""}], "relations": []},
    ],
)
def test_normalize_extraction_result_rejects_invalid_payload(payload):
    """非法载荷（悬空关系端点或空实体文本）必须被归一化拒绝。"""
    with pytest.raises(ValueError):
        normalize_extraction_result(payload, "llm")


def test_llm_graph_extractor_rejects_custom_prompt():
    """图谱抽取器不接受自定义完整 Prompt，校验直接报错。"""
    extractor = LLMGraphExtractor({"model_spec": "test/model", "prompt": "custom"})

    with pytest.raises(ValueError, match="不支持自定义完整 Prompt"):
        extractor.validate_options()


def test_llm_graph_extractor_appends_schema_to_fixed_prompt():
    """固定 Prompt 追加 Schema 约束、并发数与模型参数配置，并拼接输入文本。"""
    extractor = LLMGraphExtractor(
        {
            "model_spec": "test/model",
            "schema": "实体类型只能是 Person 或 Organization",
            "concurrency_count": 5,
            "model_params": {"temperature": 0.1},
        }
    )

    prompt = extractor._build_prompt("张三任职于公司")

    assert "请从下面文本中抽取实体和实体关系" in prompt
    assert "抽取 Schema 约束" in prompt
    assert "实体类型只能是 Person 或 Organization" in prompt
    assert "文本：\n张三任职于公司" in prompt


def test_graph_extractor_factory_supports_only_llm_and_rejects_spacy():
    """工厂仅支持 llm 抽取器，spacy 类型创建时被拒绝。"""
    assert GraphExtractorFactory.supported_types() == ["llm"]

    with pytest.raises(ValueError, match="spacy"):
        GraphExtractorFactory.create("spacy", {"model": "zh_core_web_sm"})


@pytest.mark.asyncio
async def test_graph_extraction_retries_twice_before_third_attempt_succeeds(monkeypatch):
    """抽取前两次失败后第三次成功：重试三次并持久化成功结果，不标记失败。"""
    chunk = SimpleNamespace(
        chunk_id="chunk_1",
        file_id="file_1",
        chunk_index=0,
        content="张三任职于公司",
        extraction_result=None,
        graph_extraction_details={"status": "failed", "attempt_count": 3},
    )
    extractor = SimpleNamespace(
        extractor_type="llm",
        extract=AsyncMock(
            side_effect=[
                RuntimeError("timeout"),
                ValueError("invalid json"),
                {"entities": [], "relations": []},
            ]
        ),
    )
    chunk_repo = SimpleNamespace(
        mark_graph_extraction_pending=AsyncMock(),
        mark_graph_extraction_failed=AsyncMock(),
        update_extraction_result=AsyncMock(),
    )
    service = MilvusGraphService(chunk_repo=chunk_repo)
    monkeypatch.setattr(
        "copiaclaw.knowledge.graphs.milvus_graph_service.GRAPH_EXTRACTION_RETRY_DELAYS_SECONDS",
        (0, 0),
    )

    result = await service._get_chunk_extraction_result("kb_test", chunk, extractor)

    assert result["metadata"]["extractor_type"] == "llm"
    assert extractor.extract.await_count == 3
    chunk_repo.mark_graph_extraction_pending.assert_awaited_once_with("chunk_1")
    chunk_repo.update_extraction_result.assert_awaited_once_with("chunk_1", result, 3)
    chunk_repo.mark_graph_extraction_failed.assert_not_awaited()


@pytest.mark.asyncio
async def test_graph_build_keeps_extraction_concurrency_full_while_writes_are_blocked(monkeypatch):
    """写入阻塞期间抽取并发保持满载，失败块在三次尝试后标记失败并计入统计。"""
    chunks = [
        SimpleNamespace(
            id=index,
            chunk_id=f"chunk_{index}",
            file_id="file_1",
            kb_id="kb_test",
            chunk_index=index,
            content=f"content {index}",
            start_char_pos=0,
            end_char_pos=10,
            extraction_result=None,
            graph_extraction_details={"status": "pending", "attempt_count": 0},
            graph_indexed=False,
        )
        for index in range(1, 7)
    ]
    chunks[0].extraction_result = {"entities": [], "relations": []}
    chunks[0].graph_extraction_details = {"status": "succeeded"}
    kb = SimpleNamespace(
        kb_type="milvus",
        embedding_model_spec="test/embedding",
        additional_params={
            "graph_build_config": {
                "locked": True,
                "extractor_type": "llm",
                "extractor_options": {"model_spec": "test/model", "concurrency_count": 2},
            }
        },
    )
    all_extractions_finished = asyncio.Event()
    release_writes = asyncio.Event()

    class Repo:
        """提供按 KB id 返回 milvus 知识库的仓库替身。"""
        async def get_by_kb_id(self, kb_id):
            """按 kb_id 返回固定的 milvus 知识库对象。"""
            return kb

    class ChunkRepo:
        """基于内存 chunks 列表实现图谱待处理/状态查询与抽取结果更新的仓库替身。"""
        async def count_graph_pending_by_kb_id(self, kb_id):
            """统计尚未完成图谱索引的 chunk 数量。"""
            return sum(not chunk.graph_indexed for chunk in chunks)

        async def count_graph_indexed_by_kb_id(self, kb_id):
            """统计已完成图谱索引的 chunk 数量。"""
            return sum(chunk.graph_indexed for chunk in chunks)

        async def count_graph_extraction_statuses_by_kb_id(self, kb_id):
            """按 chunk 当前抽取状态统计 pending/succeeded/failed 数量。"""
            counts = {"pending": 0, "succeeded": 0, "failed": 0}
            for chunk in chunks:
                counts[chunk.graph_extraction_details["status"]] += 1
            return counts

        async def list_graph_pending_by_kb_id(self, kb_id, limit, *, after_id=0):
            """分页返回 id 大于 after_id 且未完成图谱索引的 chunk。"""
            return [chunk for chunk in chunks if chunk.id > after_id and not chunk.graph_indexed][:limit]

        async def update_extraction_result(self, chunk_id, extraction_result, attempt_count=1):
            """写入抽取结果并把该 chunk 标记为 succeeded。"""
            chunk = next(chunk for chunk in chunks if chunk.chunk_id == chunk_id)
            chunk.extraction_result = extraction_result
            chunk.graph_extraction_details = {"status": "succeeded", "attempt_count": attempt_count}

        async def mark_graph_extraction_pending(self, chunk_id):
            """把指定 chunk 重置为 pending 状态。"""
            chunk = next(chunk for chunk in chunks if chunk.chunk_id == chunk_id)
            chunk.graph_extraction_details = {"status": "pending", "attempt_count": 0}

        async def mark_graph_extraction_failed(self, chunk_id, attempt_count, error):
            """把指定 chunk 标记为 failed 并记录尝试次数与错误。"""
            chunk = next(chunk for chunk in chunks if chunk.chunk_id == chunk_id)
            chunk.graph_extraction_details = {
                "status": "failed",
                "attempt_count": attempt_count,
                "last_error": error,
            }

        async def get_by_chunk_id(self, chunk_id):
            """按 chunk_id 查找内存中的 chunk 对象。"""
            return next(chunk for chunk in chunks if chunk.chunk_id == chunk_id)

        async def mark_graph_indexed(self, chunk_id, ent_ids=None):
            """把 chunk 标记为图谱索引完成。"""
            chunk = next(chunk for chunk in chunks if chunk.chunk_id == chunk_id)
            chunk.graph_indexed = True

        async def mark_graph_structure_indexed(self, chunk_id, ent_ids=None):
            """把 chunk 标记为图谱结构索引完成。"""
            chunk = next(chunk for chunk in chunks if chunk.chunk_id == chunk_id)
            chunk.graph_structure_indexed = True

    class Extractor:
        """记录并发峰值的假抽取器，慢速完成抽取并在 content 6 上抛错。"""
        extractor_type = "llm"
        active = 0
        max_active = 0
        calls = 0
        completed = 0

        async def extract(self, text, *, chunk_metadata=None):
            """模拟一次抽取调用，统计并发峰值；content 6 抛错，其余返回空图谱。"""
            self.calls += 1
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            try:
                await asyncio.sleep(0.01)
                if text == "content 6":
                    raise RuntimeError("extract failed")
                return {"entities": [], "relations": []}
            finally:
                self.active -= 1
                self.completed += 1
                if self.completed == 7:
                    all_extractions_finished.set()

    extractor = Extractor()
    monkeypatch.setattr(GraphExtractorFactory, "create", lambda extractor_type, options: extractor)
    monkeypatch.setattr(
        "copiaclaw.knowledge.graphs.milvus_graph_service.GRAPH_EXTRACTION_RETRY_DELAYS_SECONDS",
        (0, 0),
    )

    async def wait_for_writes(**kwargs):
        """模拟图谱结构写入阻塞，直到 release_writes 被设置。"""
        await release_writes.wait()

    class GraphRepo:
        """提供向量记录 claim 与完成收敛行为的图谱仓库替身。"""
        upsert_chunk_graph = AsyncMock(side_effect=wait_for_writes)

        async def claim_vector_records(self, **kwargs):
            """返回空的向量待处理记录。"""
            return "token", []

        async def count_vector_statuses_by_kb_id(self, kb_id):
            """返回全零的向量索引状态计数。"""
            return {"pending": 0, "processing": 0, "indexed": 0, "failed": 0}

        async def finalize_graph_indexed_chunks(self, kb_id):
            """按结构已索引且未完成索引的条件收敛 chunk 并返回数量。"""
            finalized = 0
            for chunk in chunks:
                if getattr(chunk, "graph_structure_indexed", False) and not chunk.graph_indexed:
                    chunk.graph_indexed = True
                    finalized += 1
            return finalized

    graph_repo = GraphRepo()
    graph_vector_store = SimpleNamespace(upsert_graph_records=AsyncMock())
    service = MilvusGraphService(
        kb_repo=Repo(),
        chunk_repo=ChunkRepo(),
        graph_repo=graph_repo,
        graph_vector_store=graph_vector_store,
    )
    monkeypatch.setattr(service, "write_chunk_graph", lambda kb_id, chunk, result: ([], []))

    build_task = asyncio.create_task(service.build_pending_chunks("kb_test"))
    await asyncio.wait_for(all_extractions_finished.wait(), timeout=1)

    assert extractor.max_active == 2
    assert extractor.calls == 7
    assert not build_task.done()

    release_writes.set()
    result = await asyncio.wait_for(build_task, timeout=1)

    assert result["success"] == 5
    assert result["extraction_failed"] == 1
    assert result["remaining"] == 1
    assert chunks[-1].graph_extraction_details["status"] == "failed"
    assert chunks[-1].graph_extraction_details["attempt_count"] == 3


@pytest.mark.asyncio
async def test_graph_build_cancellation_stops_backpressured_extraction_queue(monkeypatch):
    """取消请求在背压队列下立即终止 build_pending_chunks，抛出 CancelledError。"""
    chunks = [
        SimpleNamespace(
            id=index,
            chunk_id=f"chunk_{index}",
            file_id="file_1",
            kb_id="kb_test",
            chunk_index=index,
            content=f"content {index}",
            extraction_result=None,
            graph_indexed=False,
        )
        for index in range(1, 10)
    ]
    kb = SimpleNamespace(
        kb_type="milvus",
        embedding_model_spec="test/embedding",
        additional_params={
            "graph_build_config": {
                "locked": True,
                "extractor_type": "llm",
                "extractor_options": {"model_spec": "test/model", "concurrency_count": 1},
            }
        },
    )
    extraction_started = asyncio.Event()
    never_finish = asyncio.Event()

    class Repo:
        """提供固定 milvus 知识库的仓库替身。"""
        async def get_by_kb_id(self, kb_id):
            """按 kb_id 返回固定知识库。"""
            return kb

    class ChunkRepo:
        """提供固定待处理 chunk 列表的仓库替身。"""
        async def count_graph_pending_by_kb_id(self, kb_id):
            """返回全部待处理 chunk 数量。"""
            return len(chunks)

        async def count_graph_indexed_by_kb_id(self, kb_id):
            """返回已索引 chunk 数为 0。"""
            return 0

        async def list_graph_pending_by_kb_id(self, kb_id, limit, *, after_id=0):
            """按 id 游标分页返回待处理 chunk。"""
            return [chunk for chunk in chunks if chunk.id > after_id][:limit]

    class Extractor:
        """阻塞在 never_finish 事件上的假抽取器，用于模拟背压中的长抽取。"""
        extractor_type = "llm"

        async def extract(self, text, *, chunk_metadata=None):
            """记录抽取已开始后无限等待，直到测试取消任务。"""
            extraction_started.set()
            await never_finish.wait()

    class Context:
        """可切换取消标志的假任务上下文，提供取消检查与进度上报。"""
        cancel_requested = False

        async def raise_if_cancelled(self):
            """取消标志置位后抛出 asyncio.CancelledError。"""
            if self.cancel_requested:
                raise asyncio.CancelledError

        async def set_progress(self, progress, message):
            """接受进度上报并返回 None。"""
            return None

    context = Context()
    monkeypatch.setattr(GraphExtractorFactory, "create", lambda extractor_type, options: Extractor())
    service = MilvusGraphService(
        kb_repo=Repo(),
        chunk_repo=ChunkRepo(),
        graph_repo=SimpleNamespace(),
        graph_vector_store=SimpleNamespace(),
    )

    build_task = asyncio.create_task(service.build_pending_chunks("kb_test", context=context))
    await asyncio.wait_for(extraction_started.wait(), timeout=1)
    context.cancel_requested = True

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(build_task, timeout=1.5)


@pytest.mark.asyncio
async def test_graph_build_indexes_vectors_after_structure_write(monkeypatch):
    """正常图谱构建先写结构再索引向量，并收敛 chunk 为已索引。"""
    chunk = SimpleNamespace(
        id=1,
        chunk_id="chunk_1",
        file_id="file_1",
        kb_id="kb_test",
        chunk_index=1,
        content="张三任职于公司",
        start_char_pos=0,
        end_char_pos=8,
        extraction_result=normalize_extraction_result(
            {
                "relations": [
                    {
                        "source": {"text": "张三", "label": "Person"},
                        "target": {"text": "公司", "label": "Organization"},
                        "text": "任职于",
                        "label": "WORKS_AT",
                    }
                ]
            },
            "llm",
        ),
        graph_structure_indexed=False,
        graph_indexed=False,
    )
    kb = SimpleNamespace(
        kb_type="milvus",
        embedding_model_spec="test/embedding",
        additional_params={
            "graph_build_config": {
                "locked": True,
                "extractor_type": "llm",
                "extractor_options": {"model_spec": "test/model", "concurrency_count": 2},
            }
        },
    )

    class ChunkRepo:
        """提供单 chunk 图谱状态查询与结构标记的内存仓库替身。"""
        async def count_graph_pending_by_kb_id(self, kb_id):
            """返回未完成索引的 chunk 数量。"""
            return int(not chunk.graph_indexed)

        async def count_graph_indexed_by_kb_id(self, kb_id):
            """返回已完成索引的 chunk 数量。"""
            return int(chunk.graph_indexed)

        async def count_graph_extraction_statuses_by_kb_id(self, kb_id):
            """返回固定的抽取状态计数。"""
            return {"pending": 0, "succeeded": 1, "failed": 0}

        async def list_graph_pending_by_kb_id(self, kb_id, limit, *, after_id=0):
            """按游标返回该 chunk（若尚未完成索引）。"""
            return [chunk] if chunk.id > after_id and not chunk.graph_indexed else []

        async def get_by_chunk_id(self, chunk_id):
            """按 chunk_id 返回固定 chunk。"""
            return chunk

        async def mark_graph_structure_indexed(self, chunk_id, ent_ids):
            """把 chunk 标记为结构索引完成。"""
            chunk.graph_structure_indexed = True

    class GraphRepo:
        """按 upsert 后 claim 流程模拟图谱结构与向量索引状态的仓库替身。"""
        def __init__(self):
            """初始化写入与索引状态为未完成。"""
            self.pending = False
            self.indexed = False

        async def upsert_chunk_graph(self, **kwargs):
            """记录图谱结构已写入并置 pending。"""
            self.pending = True

        async def claim_vector_records(self, *, record_type, **kwargs):
            """claim 待处理实体向量记录，第一次 claim 后返回一条记录。"""
            if record_type == "entity" and self.pending:
                self.pending = False
                return "token", [{"id": "entity_1", "content": "张三"}]
            return "token", []

        async def mark_vector_records_indexed(self, **kwargs):
            """记录向量索引完成。"""
            self.indexed = True

        async def mark_vector_records_failed(self, **kwargs):
            """向量索引成功路径不应调用失败标记。"""
            raise AssertionError("vector indexing should succeed")

        async def count_vector_statuses_by_kb_id(self, kb_id):
            """返回当前 pending/indexed 状态计数。"""
            return {
                "pending": int(self.pending),
                "processing": 0,
                "indexed": int(self.indexed),
                "failed": 0,
            }

        async def finalize_graph_indexed_chunks(self, kb_id):
            """在结构与向量均完成时收敛 chunk 并返回数量。"""
            if chunk.graph_structure_indexed and self.indexed:
                chunk.graph_indexed = True
                return 1
            return 0

    graph_repo = GraphRepo()
    vector_store = SimpleNamespace(upsert_graph_records=AsyncMock())
    service = MilvusGraphService(
        kb_repo=SimpleNamespace(get_by_kb_id=AsyncMock(return_value=kb)),
        chunk_repo=ChunkRepo(),
        graph_repo=graph_repo,
        graph_vector_store=vector_store,
    )
    monkeypatch.setattr(
        service,
        "write_chunk_graph",
        lambda kb_id, chunk, result: ([{"entity_id": "entity_1"}], []),
    )

    result = await service.build_pending_chunks("kb_test")

    assert result == {
        "kb_id": "kb_test",
        "success": 1,
        "failed": 0,
        "extraction_failed": 0,
        "write_failed": 0,
        "remaining": 0,
        "vector_failed": 0,
    }
    vector_store.upsert_graph_records.assert_awaited_once()
    assert chunk.graph_structure_indexed is True
    assert chunk.graph_indexed is True


@pytest.mark.asyncio
async def test_graph_build_fails_after_three_vector_attempts(monkeypatch):
    """向量索引连续失败三次后 build_pending_chunks 抛出包含 vector_failed=1 的错误。"""
    chunk = SimpleNamespace(
        id=1,
        chunk_id="chunk_1",
        file_id="file_1",
        kb_id="kb_test",
        chunk_index=1,
        content="content",
        start_char_pos=0,
        end_char_pos=7,
        extraction_result={"entities": [], "relations": [], "metadata": {"extractor_type": "llm"}},
        graph_structure_indexed=False,
        graph_indexed=False,
    )
    kb = SimpleNamespace(
        kb_type="milvus",
        embedding_model_spec="test/embedding",
        additional_params={
            "graph_build_config": {
                "locked": True,
                "extractor_type": "llm",
                "extractor_options": {"model_spec": "test/model", "concurrency_count": 1},
            }
        },
    )

    class ChunkRepo:
        """提供固定单 chunk 状态查询的仓库替身。"""
        async def count_graph_pending_by_kb_id(self, kb_id):
            """固定返回待处理数为 1。"""
            return 1

        async def count_graph_indexed_by_kb_id(self, kb_id):
            """固定返回已索引数为 0。"""
            return 0

        async def count_graph_extraction_statuses_by_kb_id(self, kb_id):
            """固定返回抽取状态计数。"""
            return {"pending": 0, "succeeded": 1, "failed": 0}

        async def list_graph_pending_by_kb_id(self, kb_id, limit, *, after_id=0):
            """按游标返回固定 chunk。"""
            return [chunk] if chunk.id > after_id else []

        async def get_by_chunk_id(self, chunk_id):
            """按 chunk_id 返回固定 chunk。"""
            return chunk

        async def mark_graph_structure_indexed(self, chunk_id, ent_ids):
            """把 chunk 标记为结构索引完成。"""
            chunk.graph_structure_indexed = True

    class GraphRepo:
        """向量索引最多重试三次后标记 failed 的图谱仓库替身。"""
        attempts = 0
        status = "pending"

        async def upsert_chunk_graph(self, **kwargs):
            """结构写入不产生额外状态。"""
            return None

        async def claim_vector_records(self, *, record_type, **kwargs):
            """模拟向量记录 claim，三次尝试后将状态从 processing 最终置为 failed。"""
            if record_type != "entity" or self.status != "pending":
                return "token", []
            self.status = "processing"
            self.attempts += 1
            return "token", [{"id": "entity_1", "content": "entity"}]

        async def mark_vector_records_indexed(self, **kwargs):
            """向量索引失败路径不应调用成功标记。"""
            raise AssertionError("vector indexing should fail")

        async def mark_vector_records_failed(self, **kwargs):
            """记录一次向量失败，前两次回到 pending，第三次置 failed。"""
            self.status = "failed" if self.attempts >= 3 else "pending"

        async def count_vector_statuses_by_kb_id(self, kb_id):
            """返回当前向量状态计数。"""
            return {
                "pending": int(self.status == "pending"),
                "processing": int(self.status == "processing"),
                "indexed": 0,
                "failed": int(self.status == "failed"),
            }

        async def finalize_graph_indexed_chunks(self, kb_id):
            """固定返回未收敛数量 0。"""
            return 0

    graph_repo = GraphRepo()
    service = MilvusGraphService(
        kb_repo=SimpleNamespace(get_by_kb_id=AsyncMock(return_value=kb)),
        chunk_repo=ChunkRepo(),
        graph_repo=graph_repo,
        graph_vector_store=SimpleNamespace(upsert_graph_records=AsyncMock(side_effect=RuntimeError("embed failed"))),
    )
    monkeypatch.setattr(service, "write_chunk_graph", lambda kb_id, chunk, result: ([{"entity_id": "e"}], []))

    with pytest.raises(RuntimeError, match="vector_failed=1"):
        await service.build_pending_chunks("kb_test")

    assert graph_repo.attempts == 3


@pytest.mark.asyncio
async def test_graph_reconcile_skips_completed_structure(monkeypatch):
    """结构已完成但尚未索引向量的 chunk 在 reconcile 时跳过结构重写，仅推进向量索引。"""
    chunk = SimpleNamespace(
        id=1,
        chunk_id="chunk_1",
        graph_structure_indexed=True,
        graph_indexed=False,
        extraction_result={"entities": [], "relations": []},
    )
    kb = SimpleNamespace(
        kb_type="milvus",
        embedding_model_spec="test/embedding",
        additional_params={
            "graph_build_config": {
                "locked": True,
                "extractor_type": "llm",
                "extractor_options": {"model_spec": "test/model", "concurrency_count": 1},
            }
        },
    )

    class ChunkRepo:
        """提供单 chunk 状态查询的仓库替身。"""
        async def count_graph_pending_by_kb_id(self, kb_id):
            """返回未完成索引的 chunk 数量。"""
            return int(not chunk.graph_indexed)

        async def count_graph_indexed_by_kb_id(self, kb_id):
            """返回已完成索引的 chunk 数量。"""
            return int(chunk.graph_indexed)

        async def count_graph_extraction_statuses_by_kb_id(self, kb_id):
            """返回固定抽取状态计数。"""
            return {"pending": 0, "succeeded": 1, "failed": 0}

        async def list_graph_pending_by_kb_id(self, kb_id, limit, *, after_id=0):
            """按游标返回固定 chunk。"""
            return [chunk] if chunk.id > after_id else []

    class GraphRepo:
        """结构写入必须被跳过、仅推进向量状态的内存图谱仓库替身。"""
        pending = True

        async def upsert_chunk_graph(self, **kwargs):
            """reconcile 阶段不得重写图谱结构，否则以断言失败。"""
            raise AssertionError("reconcile must not rewrite graph structure")

        async def claim_vector_records(self, *, record_type, **kwargs):
            """claim 待处理实体向量记录。"""
            if record_type == "entity" and self.pending:
                self.pending = False
                return "token", [{"id": "entity_1", "content": "entity"}]
            return "token", []

        async def mark_vector_records_indexed(self, **kwargs):
            """标记向量记录索引完成。"""
            return None

        async def mark_vector_records_failed(self, **kwargs):
            """向量索引成功路径不应调用失败标记。"""
            raise AssertionError("vector indexing should succeed")

        async def count_vector_statuses_by_kb_id(self, kb_id):
            """返回已索引状态计数。"""
            return {"pending": int(self.pending), "processing": 0, "indexed": 1, "failed": 0}

        async def finalize_graph_indexed_chunks(self, kb_id):
            """把 chunk 收敛为图索引完成并返回 1。"""
            chunk.graph_indexed = True
            return 1

    service = MilvusGraphService(
        kb_repo=SimpleNamespace(get_by_kb_id=AsyncMock(return_value=kb)),
        chunk_repo=ChunkRepo(),
        graph_repo=GraphRepo(),
        graph_vector_store=SimpleNamespace(upsert_graph_records=AsyncMock()),
    )
    monkeypatch.setattr(service, "write_chunk_graph", MagicMock(side_effect=AssertionError("must not write")))

    result = await service.build_pending_chunks("kb_test")

    assert result["success"] == 1
    service.write_chunk_graph.assert_not_called()


@pytest.mark.asyncio
async def test_milvus_graph_service_configure_rejects_spacy():
    """configure 拒绝不支持的 spacy 抽取器且不持久化配置。"""
    kb = SimpleNamespace(kb_type="milvus", additional_params={})

    class Repo:
        """提供固定知识库且 update 会失败断言的仓库替身。"""
        async def get_by_kb_id(self, kb_id):
            """按 kb_id 返回固定知识库。"""
            return kb

        async def update(self, kb_id, data):
            """拒绝不支持的抽取器时不调用 update。"""
            raise AssertionError("unsupported extractor should not be persisted")

    service = MilvusGraphService(kb_repo=Repo())

    with pytest.raises(ValueError, match="不支持的图谱抽取器类型"):
        await service.configure(
            "kb_test",
            extractor_type="spacy",
            extractor_options={"model": "zh_core_web_sm"},
            created_by="user_1",
        )


@pytest.mark.asyncio
async def test_milvus_graph_service_configure_persists_updated_concurrency():
    """configure 持久化更新后的并发数，get_status 返回新配置与图谱计数。"""
    kb = SimpleNamespace(
        kb_type="milvus",
        additional_params={
            "graph_build_config": {
                "locked": True,
                "extractor_type": "llm",
                "extractor_options": {"model_spec": "test/model", "concurrency_count": 5},
            }
        },
    )

    class Repo:
        """把 additional_params 更新回写到内存知识库对象的仓库替身。"""
        async def get_by_kb_id(self, kb_id):
            """按 kb_id 返回固定知识库。"""
            return kb

        async def update(self, kb_id, data):
            """把传入的 additional_params 写回知识库并返回。"""
            kb.additional_params = data["additional_params"]
            return kb

    chunk_repo = SimpleNamespace(
        count_by_kb_id=AsyncMock(return_value=0),
        count_graph_pending_by_kb_id=AsyncMock(return_value=0),
        count_graph_indexed_by_kb_id=AsyncMock(return_value=0),
        count_graph_structure_indexed_by_kb_id=AsyncMock(return_value=0),
        count_graph_extraction_statuses_by_kb_id=AsyncMock(return_value={"pending": 0, "succeeded": 0, "failed": 0}),
    )
    graph_repo = SimpleNamespace(
        count_by_kb_id=AsyncMock(return_value=(3, 2)),
        count_vector_statuses_by_kb_id=AsyncMock(
            return_value={"pending": 0, "processing": 0, "indexed": 5, "failed": 0}
        ),
    )
    service = MilvusGraphService(kb_repo=Repo(), chunk_repo=chunk_repo, graph_repo=graph_repo)

    await service.configure(
        "kb_test",
        extractor_type="llm",
        extractor_options={"model_spec": "test/model", "concurrency_count": 9},
        created_by="user_1",
    )
    status = await service.get_status("kb_test")

    assert status["config"]["extractor_options"]["concurrency_count"] == 9
    assert status["entity_count"] == 3
    assert status["relationship_count"] == 2


@pytest.mark.asyncio
async def test_graph_status_reports_latest_successful_run_as_completed():
    """get_status 把最近一次成功构建任务报告为 completed 并带进度。"""
    kb = SimpleNamespace(
        kb_type="milvus",
        additional_params={
            "graph_build_config": {
                "locked": True,
                "extractor_type": "llm",
                "extractor_options": {"model_spec": "test/model", "concurrency_count": 5},
            }
        },
    )

    class Repo:
        """提供固定知识库的仓库替身。"""
        async def get_by_kb_id(self, kb_id):
            """按 kb_id 返回固定知识库。"""
            return kb

    class Tasker:
        """提供按 payload 查询最近任务的假任务器，断言查询不限定状态。"""
        async def find_task_by_payload(self, *, task_type, payload_match, statuses):
            """按 task_type 与 payload 匹配返回成功任务，且要求 statuses 为 None。"""
            assert statuses is None
            return SimpleNamespace(status="success", progress=100)

    chunk_repo = SimpleNamespace(
        count_by_kb_id=AsyncMock(return_value=10),
        count_graph_pending_by_kb_id=AsyncMock(return_value=0),
        count_graph_indexed_by_kb_id=AsyncMock(return_value=10),
        count_graph_structure_indexed_by_kb_id=AsyncMock(return_value=10),
        count_graph_extraction_statuses_by_kb_id=AsyncMock(return_value={"pending": 0, "succeeded": 10, "failed": 0}),
    )
    graph_repo = SimpleNamespace(
        count_by_kb_id=AsyncMock(return_value=(3, 2)),
        count_vector_statuses_by_kb_id=AsyncMock(
            return_value={"pending": 0, "processing": 0, "indexed": 5, "failed": 0}
        ),
    )
    service = MilvusGraphService(kb_repo=Repo(), chunk_repo=chunk_repo, graph_repo=graph_repo)

    status = await service.get_status("kb_test", tasker=Tasker())

    assert status["build_task_status"] == "completed"
    assert status["build_task_progress"] == 100


def test_milvus_graph_service_writes_chunk_entity_and_relation():
    """write_chunk_graph 在 Neo4j 中 MERGE chunk/实体/关系并序列化实体 attributes。"""
    tx = MagicMock()
    session = MagicMock()
    session.__enter__.return_value = session
    session.execute_write.side_effect = lambda func: func(tx)
    driver = MagicMock()
    driver.session.return_value = session
    connection = SimpleNamespace(driver=driver)
    service = MilvusGraphService(neo4j_connection=connection)
    chunk = SimpleNamespace(
        chunk_id="chunk_1",
        file_id="file_1",
        kb_id="kb_test",
        chunk_index=1,
        content="张三任职于公司",
        start_char_pos=0,
        end_char_pos=8,
    )

    entities, triples = service.write_chunk_graph(
        "kb_test",
        chunk,
        normalize_extraction_result(
            {
                "relations": [
                    {
                        "source": {
                            "text": "张三",
                            "label": "Person",
                            "attributes": [{"text": "工程师", "label": "Occupation"}],
                        },
                        "target": {"text": "公司", "label": "Organization"},
                        "text": "任职于",
                        "label": "WORKS_AT",
                    }
                ],
            },
            "llm",
        ),
    )

    assert [entity["name"] for entity in entities] == ["张三", "公司"]
    assert {entity["label"] for entity in entities} == {"Person", "Organization"}
    assert triples[0]["relation_type"] == "WORKS_AT"
    queries = [call.args[0] for call in tx.run.call_args_list]
    assert any("MERGE (c:Chunk:MilvusKB:`kb_test`" in query for query in queries)
    assert any("MERGE (e:Entity:MilvusKB:`kb_test`" in query for query in queries)
    assert any("MERGE (source)-[r:RELATION" in query for query in queries)
    entity_call = next(call for call in tx.run.call_args_list if "MERGE (e:Entity" in call.args[0])
    assert entity_call.kwargs["attributes"] == '[{"text": "工程师", "label": "Occupation"}]'


def test_graph_vector_store_uses_idempotent_upsert():
    """图谱向量写入使用幂等 upsert 而非 insert。"""
    collection = MagicMock()
    store = MilvusGraphVectorStore.__new__(MilvusGraphVectorStore)

    store._upsert_entities(
        collection,
        [{"id": "entity_1", "content": "entity"}],
        [[0.1, 0.2]],
    )

    collection.upsert.assert_called_once_with([["entity_1"], ["entity"], [[0.1, 0.2]]])
    collection.insert.assert_not_called()


def test_milvus_graph_service_delete_file_graph_uses_scoped_streaming_queries():
    """按文件删除图谱使用带 kb/file 范围限制的流式查询，避免全库 MATCH 与 collect。"""
    tx = MagicMock()
    session = MagicMock()
    session.__enter__.return_value = session
    session.execute_write.side_effect = lambda func: func(tx)
    driver = MagicMock()
    driver.session.return_value = session
    service = MilvusGraphService(neo4j_connection=SimpleNamespace(driver=driver))

    service._delete_file_graph_from_neo4j("kb_test", "file_1")

    queries = [call.args[0] for call in tx.run.call_args_list]
    assert len(queries) == 3
    cleanup_query = queries[1]
    assert "file_id: $file_id" in cleanup_query
    assert "DELETE m" in cleanup_query
    assert "WITH DISTINCT e" in cleanup_query
    assert "collect(" not in cleanup_query
    assert "MATCH (e:Entity:MilvusKB:`kb_test` {kb_id: $kb_id})" not in cleanup_query
    assert "DETACH DELETE c" in queries[2]


@pytest.mark.parametrize(
    ("payload", "limit", "exclude_chunk", "expected_node_ids", "expected_edge_ids"),
    [
        (
            [
                {
                    "h": _raw_graph_node("node-a"),
                    "t": _raw_graph_node("node-b"),
                    "r": _raw_graph_edge("edge-a-b", "node-a", "node-b"),
                }
            ],
            2,
            False,
            ["node-a", "node-b"],
            ["edge-a-b"],
        ),
        (
            [
                {
                    "h": _raw_graph_node("node-a"),
                    "t": _raw_graph_node("node-b"),
                    "r": _raw_graph_edge("edge-a-b", "node-a", "node-b"),
                }
            ],
            1,
            False,
            ["node-a"],
            [],
        ),
        (
            [
                {
                    "h": _raw_graph_node("entity-a"),
                    "t": _raw_graph_node("chunk-a", labels=["MilvusKB", "Chunk"]),
                    "r": _raw_graph_edge("edge-entity-chunk", "entity-a", "chunk-a"),
                }
            ],
            2,
            True,
            ["entity-a"],
            [],
        ),
        (
            [
                {
                    "h": _raw_graph_node("node-a"),
                    "t": _raw_graph_node("node-b"),
                    "r": _raw_graph_edge("edge-a-b", "node-a", "node-b"),
                }
            ],
            -1,
            False,
            [],
            [],
        ),
    ],
)
def test_milvus_graph_service_process_query_result(
    payload, limit, exclude_chunk, expected_node_ids, expected_edge_ids
):
    """_process_query_result 按 limit 截断结果、排除 chunk 节点并丢弃非法深度。"""
    service = MilvusGraphService()
    result = service._process_query_result(payload, limit=limit, kb_id="kb_test", exclude_chunk=exclude_chunk)

    assert [node["id"] for node in result["nodes"]] == expected_node_ids
    assert [edge["id"] for edge in result["edges"]] == expected_edge_ids


@pytest.mark.parametrize("max_depth", [1, 2, 3])
def test_milvus_graph_service_build_query_uses_requested_depth(max_depth):
    """_build_query 按请求的 max_depth 生成路径查询并合并种子节点。"""
    service = MilvusGraphService()

    query = service._build_query("kb_test", "entity", limit=20, max_depth=max_depth)

    assert f"[*1..{max_depth}]" in query
    assert "nodes(path)" in query
    assert "relationships(path)" in query
    assert "nodes(path)) + seeds AS nodes" in query


def test_milvus_graph_service_build_query_excludes_chunks_from_entire_path():
    """排除 chunk 时查询同时在种子与路径成员上过滤 Chunk 标签。"""
    service = MilvusGraphService()

    query = service._build_query("kb_test", "entity", limit=20, max_depth=3, exclude_chunk=True)

    assert "NOT n:Chunk" in query
    assert "NOT path_node:Chunk" in query


def test_milvus_graph_service_query_nodes_sync_returns_complete_multi_hop_path():
    """_query_nodes_sync 返回多跳路径的全部节点与边，并按 limit 放大 path_limit。"""
    query_result = MagicMock()
    query_result.single.return_value = {
        "nodes": [_raw_graph_node("node-a"), _raw_graph_node("node-b"), _raw_graph_node("node-c")],
        "edges": [
            _raw_graph_edge("edge-a-b", "node-a", "node-b"),
            _raw_graph_edge("edge-b-c", "node-b", "node-c"),
        ],
    }
    session = MagicMock()
    session.__enter__.return_value = session
    session.run.return_value = query_result
    driver = MagicMock()
    driver.session.return_value = session
    service = MilvusGraphService(neo4j_connection=SimpleNamespace(driver=driver))

    result = service._query_nodes_sync(
        "kb_test",
        "kb_test",
        "node-a",
        limit=3,
        max_depth=2,
        exclude_chunk=False,
    )

    assert [node["id"] for node in result["nodes"]] == ["node-a", "node-b", "node-c"]
    assert [edge["id"] for edge in result["edges"]] == ["edge-a-b", "edge-b-c"]
    query, query_params = session.run.call_args
    assert "[*1..2]" in query[0]
    assert query_params["path_limit"] == 30


def test_milvus_graph_service_query_nodes_sync_caps_max_depth():
    """_query_nodes_sync 把请求深度限制在最大值 3。"""
    query_result = MagicMock()
    query_result.single.return_value = None
    session = MagicMock()
    session.__enter__.return_value = session
    session.run.return_value = query_result
    driver = MagicMock()
    driver.session.return_value = session
    service = MilvusGraphService(neo4j_connection=SimpleNamespace(driver=driver))

    service._query_nodes_sync(
        "kb_test",
        "kb_test",
        "node-a",
        limit=3,
        max_depth=100,
        exclude_chunk=False,
    )

    query, _ = session.run.call_args
    assert "[*1..3]" in query[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "kwargs", "expected"),
    [
        ("query_nodes", {"keyword": "test"}, {"nodes": [], "edges": []}),
        ("get_labels", {}, []),
        ("get_stats", {}, {"total_nodes": 0, "total_edges": 0, "entity_types": []}),
    ],
)
async def test_milvus_graph_service_early_returns_empty_for_missing_kb_id(method, kwargs, expected):
    """缺少 kb_id 时 query_nodes/get_labels/get_stats 直接返回空结果。"""
    service = MilvusGraphService()
    assert await getattr(service, method)(kb_id=None, **kwargs) == expected

def test_graph_vector_store_initializes_database_with_connection_alias(monkeypatch):
    """图谱向量存储初始化数据库时使用独立连接 alias，避免操作落到默认连接。"""
    import copiaclaw.knowledge.graphs.milvus_graph_vector_store as gvs

    calls: list[tuple] = []
    monkeypatch.setattr(gvs.connections, "has_connection", lambda _alias: True)
    monkeypatch.setattr(
        gvs.db,
        "list_database",
        lambda **kwargs: calls.append(("list", kwargs.get("using"))) or ["default"],
    )
    monkeypatch.setattr(
        gvs.db,
        "create_database",
        lambda name, **kwargs: calls.append(("create", name, kwargs.get("using"))),
    )
    monkeypatch.setattr(
        gvs.db,
        "using_database",
        lambda name, **kwargs: calls.append(("using", name, kwargs.get("using"))),
    )
    store = MilvusGraphVectorStore.__new__(MilvusGraphVectorStore)
    store.milvus_token = ""
    store.milvus_uri = "http://milvus:19530"
    store.milvus_db = "graphdb"
    store.connection_alias = "graph-alias"

    store._init_connection()

    assert ("list", "graph-alias") in calls
    assert ("create", "graphdb", "graph-alias") in calls
    assert ("using", "graphdb", "graph-alias") in calls
