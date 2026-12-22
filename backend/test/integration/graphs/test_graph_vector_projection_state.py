"""知识图谱向量投影租约收敛与分块提取失败诊断的真实 PostgreSQL 仓库集成测试。"""
from __future__ import annotations

from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy import select

from copiaclaw.repositories.knowledge_chunk_repository import KnowledgeChunkRepository
from copiaclaw.repositories.knowledge_graph_repository import KnowledgeGraphRepository
from copiaclaw.storage.postgres.manager import pg_manager
from copiaclaw.storage.postgres.models_knowledge import (
    KnowledgeBase,
    KnowledgeChunk,
    KnowledgeFile,
    KnowledgeGraphEntity,
    KnowledgeGraphEntityMention,
)


@pytest_asyncio.fixture
async def pg_pool():
    """为当前测试事件循环重建 SQLAlchemy 连接池并确保知识库 schema，测试后释放并重置全局状态。"""
    # 集成测试的 schema fixture 使用自身的 anyio 事件循环。在测试 repository 租约前，
    # 需在当前测试循环中重新创建 SQLAlchemy 连接池。
    pg_manager._initialized = False
    pg_manager.async_engine = None
    pg_manager.AsyncSession = None
    pg_manager.initialize()
    await pg_manager.ensure_knowledge_schema()
    yield
    await pg_manager.async_engine.dispose()
    pg_manager._initialized = False
    pg_manager.async_engine = None
    pg_manager.AsyncSession = None


@pytest.mark.integration
@pytest.mark.asyncio
async def test_vector_projection_claim_and_finalize_chunk(pg_pool):
    """实体向量记录按租约认领并标记 indexed 后，关联 chunk 的 graph_indexed 与实体状态落库收敛。"""
    suffix = uuid4().hex
    kb_id = f"pytest_vector_{suffix}"
    file_id = f"file_{suffix}"
    chunk_id = f"chunk_{suffix}"
    entity_id = f"entity_{suffix}"
    repo = KnowledgeGraphRepository()

    try:
        async with pg_manager.get_async_session_context() as session:
            session.add(KnowledgeBase(kb_id=kb_id, name="vector projection", kb_type="milvus"))
            await session.flush()
            session.add(KnowledgeFile(file_id=file_id, kb_id=kb_id, filename="test.md"))
            await session.flush()
            session.add(
                KnowledgeChunk(
                    chunk_id=chunk_id,
                    file_id=file_id,
                    kb_id=kb_id,
                    chunk_index=0,
                    content="entity",
                    graph_structure_indexed=True,
                    graph_indexed=False,
                )
            )
            session.add(
                KnowledgeGraphEntity(
                    entity_id=entity_id,
                    kb_id=kb_id,
                    normalized_name="entity",
                    label="Entity",
                    name="entity",
                    vector_status="pending",
                )
            )
            await session.flush()
            session.add(
                KnowledgeGraphEntityMention(
                    entity_id=entity_id,
                    kb_id=kb_id,
                    file_id=file_id,
                    chunk_id=chunk_id,
                )
            )

        token, records = await repo.claim_vector_records(
            kb_id=kb_id,
            record_type="entity",
            limit=10,
            lease_seconds=300,
        )

        assert records == [{"id": entity_id, "content": "entity"}]
        await repo.mark_vector_records_indexed(
            record_type="entity",
            record_ids=[entity_id],
            lock_token=token,
        )
        assert await repo.finalize_graph_indexed_chunks(kb_id) == 1

        async with pg_manager.get_async_session_context() as session:
            chunk = await session.scalar(select(KnowledgeChunk).where(KnowledgeChunk.chunk_id == chunk_id))
            entity = await session.scalar(
                select(KnowledgeGraphEntity).where(KnowledgeGraphEntity.entity_id == entity_id)
            )
            assert chunk.graph_indexed is True
            assert entity.vector_status == "indexed"
            assert entity.vector_lock_token is None
    finally:
        async with pg_manager.get_async_session_context() as session:
            kb = await session.scalar(select(KnowledgeBase).where(KnowledgeBase.kb_id == kb_id))
            if kb is not None:
                await session.delete(kb)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_chunk_extraction_details_return_recent_failure_samples(pg_pool):
    """失败提取诊断按最近尝试倒序返回，重新标记成功后状态计数与失败样本列表清空。"""
    suffix = uuid4().hex
    kb_id = f"pytest_extraction_{suffix}"
    file_id = f"file_{suffix}"
    chunk_id = f"chunk_{suffix}"
    recent_chunk_id = f"recent_chunk_{suffix}"
    repo = KnowledgeChunkRepository()

    try:
        async with pg_manager.get_async_session_context() as session:
            session.add(KnowledgeBase(kb_id=kb_id, name="extraction details", kb_type="milvus"))
            await session.flush()
            session.add(KnowledgeFile(file_id=file_id, kb_id=kb_id, filename="test.md"))
            await session.flush()
            session.add(
                KnowledgeChunk(
                    chunk_id=chunk_id,
                    file_id=file_id,
                    kb_id=kb_id,
                    chunk_index=0,
                    content="failed extraction sample",
                )
            )
            session.add(
                KnowledgeChunk(
                    chunk_id=recent_chunk_id,
                    file_id=file_id,
                    kb_id=kb_id,
                    chunk_index=1,
                    content="recent failed extraction sample",
                )
            )

        await repo.mark_graph_extraction_failed(chunk_id, 3, "model timeout")
        await repo.mark_graph_extraction_failed(recent_chunk_id, 1, "invalid response")

        counts = await repo.count_graph_extraction_statuses_by_kb_id(kb_id)
        samples = await repo.list_graph_extraction_failed_samples(kb_id, limit=10)
        assert counts == {"pending": 0, "succeeded": 0, "failed": 2}
        assert [sample["chunk_id"] for sample in samples] == [recent_chunk_id, chunk_id]
        assert samples[1]["file_id"] == file_id
        assert samples[1]["content"] == "failed extraction sample"
        assert samples[1]["details"]["status"] == "failed"
        assert samples[1]["details"]["attempt_count"] == 3
        assert samples[1]["details"]["last_error"] == "model timeout"
        assert samples[1]["details"]["last_attempt_at"]

        await repo.mark_graph_extraction_pending(chunk_id)
        await repo.update_extraction_result(
            chunk_id,
            {"entities": [], "relations": [], "metadata": {"extractor_type": "llm"}},
            2,
        )
        await repo.mark_graph_extraction_pending(recent_chunk_id)
        await repo.update_extraction_result(
            recent_chunk_id,
            {"entities": [], "relations": [], "metadata": {"extractor_type": "llm"}},
            1,
        )

        counts = await repo.count_graph_extraction_statuses_by_kb_id(kb_id)
        assert counts == {"pending": 0, "succeeded": 2, "failed": 0}
        assert await repo.list_graph_extraction_failed_samples(kb_id) == []
    finally:
        async with pg_manager.get_async_session_context() as session:
            kb = await session.scalar(select(KnowledgeBase).where(KnowledgeBase.kb_id == kb_id))
            if kb is not None:
                await session.delete(kb)
