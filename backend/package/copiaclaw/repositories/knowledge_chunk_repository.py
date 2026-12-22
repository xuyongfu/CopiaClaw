"""知识库 Chunk 的 PostgreSQL 持久化 Repository。
负责 chunk 的读写、批量查询，以及图谱抽取与索引状态字段的更新；各方法使用独立会话并在成功退出时提交。
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from sqlalchemy import delete, func, select, update

from copiaclaw.storage.postgres.manager import pg_manager
from copiaclaw.storage.postgres.models_knowledge import KnowledgeChunk
from copiaclaw.utils.datetime_utils import utc_isoformat

SQL_IN_BATCH_SIZE = 10_000


class KnowledgeChunkRepository:
    """知识库 Chunk 的数据访问层，按 chunk_id、file_id 或 kb_id 定位记录。
    实例无状态；批量 `IN` 查询通过 `_iter_batches` 按 SQL_IN_BATCH_SIZE 分批，避免超出 asyncpg 参数上限；`
    _writable_fields` 限定可写入列。
    """

    _writable_fields = {
        "chunk_id",
        "file_id",
        "kb_id",
        "chunk_index",
        "content",
        "start_char_pos",
        "end_char_pos",
        "start_token_pos",
        "end_token_pos",
        "graph_indexed",
        "graph_extraction_details",
        "ent_ids",
        "tags",
        "extraction_result",
    }

    @staticmethod
    def _iter_batches(items: list[str], batch_size: int = SQL_IN_BATCH_SIZE) -> Iterator[list[str]]:
        """将列表按 `batch_size` 切片，依次产出批量查询用的子列表。"""
        for index in range(0, len(items), batch_size):
            yield items[index : index + batch_size]

    async def get_by_chunk_id(self, chunk_id: str) -> KnowledgeChunk | None:
        """按全局唯一 chunk_id 读取 Chunk，不存在返回 None。"""
        async with pg_manager.get_async_session_context() as session:
            result = await session.execute(select(KnowledgeChunk).where(KnowledgeChunk.chunk_id == chunk_id))
            return result.scalar_one_or_none()

    async def list_by_file_id(self, file_id: str) -> list[KnowledgeChunk]:
        """按 chunk_index 升序列出单个文件的全部 Chunk。"""
        async with pg_manager.get_async_session_context() as session:
            result = await session.execute(
                select(KnowledgeChunk)
                .where(KnowledgeChunk.file_id == file_id)
                .order_by(KnowledgeChunk.chunk_index.asc())
            )
            return list(result.scalars().all())

    async def list_by_file_ids(self, file_ids: list[str]) -> list[KnowledgeChunk]:
        """分批读取多个文件的 Chunk，返回按 (file_id, chunk_index) 排序的列表；空输入返回空列表。"""
        if not file_ids:
            return []

        chunks: list[KnowledgeChunk] = []
        async with pg_manager.get_async_session_context() as session:
            for batch in self._iter_batches(file_ids):
                result = await session.execute(
                    select(KnowledgeChunk)
                    .where(KnowledgeChunk.file_id.in_(batch))
                    .order_by(KnowledgeChunk.file_id.asc(), KnowledgeChunk.chunk_index.asc())
                )
                chunks.extend(result.scalars().all())
        return sorted(chunks, key=lambda chunk: (chunk.file_id, chunk.chunk_index))

    async def count_by_file_ids(self, file_ids: list[str]) -> dict[str, int]:
        """按文件统计 Chunk 数量，返回 file_id 到数量的映射；仅包含存在 Chunk 的文件 ID。"""
        if not file_ids:
            return {}

        counts: dict[str, int] = {}
        async with pg_manager.get_async_session_context() as session:
            for batch in self._iter_batches(file_ids):
                result = await session.execute(
                    select(KnowledgeChunk.file_id, func.count())
                    .where(KnowledgeChunk.file_id.in_(batch))
                    .group_by(KnowledgeChunk.file_id)
                )
                counts.update({str(file_id): int(count or 0) for file_id, count in result.all()})
        return counts

    async def list_by_kb_id(self, kb_id: str) -> list[KnowledgeChunk]:
        """按自增 id 升序列出知识库下全部 Chunk。"""
        async with pg_manager.get_async_session_context() as session:
            result = await session.execute(
                select(KnowledgeChunk).where(KnowledgeChunk.kb_id == kb_id).order_by(KnowledgeChunk.id.asc())
            )
            return list(result.scalars().all())

    async def list_by_chunk_ids(self, chunk_ids: list[str]) -> list[KnowledgeChunk]:
        """按传入 chunk_id 顺序返回存在的 Chunk，缺失 ID 被跳过。"""
        if not chunk_ids:
            return []
        chunks_by_id: dict[str, KnowledgeChunk] = {}
        async with pg_manager.get_async_session_context() as session:
            for batch in self._iter_batches(chunk_ids):
                result = await session.execute(select(KnowledgeChunk).where(KnowledgeChunk.chunk_id.in_(batch)))
                chunks_by_id.update({chunk.chunk_id: chunk for chunk in result.scalars().all()})
        return [chunks_by_id[chunk_id] for chunk_id in chunk_ids if chunk_id in chunks_by_id]

    async def batch_upsert(self, chunks: list[dict[str, Any]]) -> list[KnowledgeChunk]:
        """按 chunk_id 批量新增或更新 Chunk，仅写入 `_writable_fields` 中的字段并忽略其余键。
        已存在记录逐字段覆盖，不存在则新建；返回与输入同序的实体列表，flush 与提交由会话上下文完成。
        """
        if not chunks:
            return []

        sanitized_chunks = [
            {key: value for key, value in chunk.items() if key in self._writable_fields} for chunk in chunks
        ]
        chunk_ids = [chunk["chunk_id"] for chunk in sanitized_chunks]

        async with pg_manager.get_async_session_context() as session:
            existing_by_chunk_id: dict[str, KnowledgeChunk] = {}
            for batch in self._iter_batches(chunk_ids):
                result = await session.execute(select(KnowledgeChunk).where(KnowledgeChunk.chunk_id.in_(batch)))
                existing_by_chunk_id.update({chunk.chunk_id: chunk for chunk in result.scalars().all()})

            records: list[KnowledgeChunk] = []
            for chunk_data in sanitized_chunks:
                chunk_id = chunk_data["chunk_id"]
                record = existing_by_chunk_id.get(chunk_id)
                if record is None:
                    record = KnowledgeChunk(**chunk_data)
                    session.add(record)
                else:
                    for key, value in chunk_data.items():
                        setattr(record, key, value)
                records.append(record)

            return records

    async def delete_by_file_id(self, file_id: str) -> int:
        """删除文件下全部 Chunk，返回删除行数。"""
        async with pg_manager.get_async_session_context() as session:
            result = await session.execute(delete(KnowledgeChunk).where(KnowledgeChunk.file_id == file_id))
            return int(result.rowcount or 0)

    async def delete_by_kb_id(self, kb_id: str) -> int:
        """删除知识库下全部 Chunk，返回删除行数。"""
        async with pg_manager.get_async_session_context() as session:
            result = await session.execute(delete(KnowledgeChunk).where(KnowledgeChunk.kb_id == kb_id))
            return int(result.rowcount or 0)

    async def count_by_kb_id(self, kb_id: str) -> int:
        """统计知识库下的 Chunk 总数。"""
        return await self._count_by_kb_id(kb_id)

    async def count_graph_indexed_by_kb_id(self, kb_id: str) -> int:
        """统计知识库下 `graph_indexed` 为真的 Chunk 数。"""
        return await self._count_by_kb_id(kb_id, KnowledgeChunk.graph_indexed.is_(True))

    async def count_graph_structure_indexed_by_kb_id(self, kb_id: str) -> int:
        """统计知识库下 `graph_structure_indexed` 为真的 Chunk 数。"""
        return await self._count_by_kb_id(kb_id, KnowledgeChunk.graph_structure_indexed.is_(True))

    async def count_graph_extraction_statuses_by_kb_id(self, kb_id: str) -> dict[str, int]:
        """按 `graph_extraction_details.status` 聚合图谱抽取状态计数。
        缺失状态按 pending 计；返回始终包含 pending/succeeded/failed 三个键，其他状态按实际值补充。
        """
        counts = {"pending": 0, "succeeded": 0, "failed": 0}
        status = func.coalesce(KnowledgeChunk.graph_extraction_details["status"].as_string(), "pending")
        async with pg_manager.get_async_session_context() as session:
            rows = (
                await session.execute(
                    select(status, func.count()).where(KnowledgeChunk.kb_id == kb_id).group_by(status)
                )
            ).all()
        for value, count in rows:
            counts[str(value)] = int(count or 0)
        return counts

    async def list_graph_extraction_failed_samples(self, kb_id: str, limit: int = 10) -> list[dict[str, Any]]:
        """返回知识库内图谱抽取失败的 Chunk 样本，按自增 id 倒序。
        `limit` 被限制在 1..10；每条样本包含 chunk_id、file_id、chunk_index、content 与抽取详情。
        """
        status = KnowledgeChunk.graph_extraction_details["status"].as_string()
        async with pg_manager.get_async_session_context() as session:
            chunks = list(
                (
                    await session.execute(
                        select(KnowledgeChunk)
                        .where(KnowledgeChunk.kb_id == kb_id, status == "failed")
                        .order_by(KnowledgeChunk.id.desc())
                        .limit(max(1, min(limit, 10)))
                    )
                )
                .scalars()
                .all()
            )
        return [
            {
                "chunk_id": chunk.chunk_id,
                "file_id": chunk.file_id,
                "chunk_index": chunk.chunk_index,
                "content": chunk.content,
                "details": chunk.graph_extraction_details or {},
            }
            for chunk in chunks
        ]

    async def count_graph_indexed_by_file_id(self, file_id: str) -> int:
        """统计单个文件下 `graph_indexed` 为真的 Chunk 数。"""
        async with pg_manager.get_async_session_context() as session:
            result = await session.execute(
                select(func.count())
                .select_from(KnowledgeChunk)
                .where(KnowledgeChunk.file_id == file_id, KnowledgeChunk.graph_indexed.is_(True))
            )
            return int(result.scalar() or 0)

    async def count_graph_pending_by_kb_id(self, kb_id: str) -> int:
        """统计知识库下 `graph_indexed` 未标记为真的待索引 Chunk 数。"""
        return await self._count_by_kb_id(kb_id, KnowledgeChunk.graph_indexed.is_not(True))

    async def _count_by_kb_id(self, kb_id: str, *conditions: Any) -> int:
        """按知识库和附加条件统计 Chunk 数的内部辅助方法。"""
        async with pg_manager.get_async_session_context() as session:
            result = await session.execute(
                select(func.count()).select_from(KnowledgeChunk).where(KnowledgeChunk.kb_id == kb_id, *conditions)
            )
            return int(result.scalar() or 0)

    async def list_graph_pending_by_kb_id(
        self,
        kb_id: str,
        limit: int,
        *,
        after_id: int = 0,
    ) -> list[KnowledgeChunk]:
        """按自增 id 升序读取待图谱索引的 Chunk。
        `after_id` 为游标（仅取 `id > after_id`），`limit` 至少按 1 处理，用于增量扫描。
        """
        async with pg_manager.get_async_session_context() as session:
            result = await session.execute(
                select(KnowledgeChunk)
                .where(
                    KnowledgeChunk.kb_id == kb_id,
                    KnowledgeChunk.graph_indexed.is_not(True),
                    KnowledgeChunk.id > after_id,
                )
                .order_by(KnowledgeChunk.id.asc())
                .limit(max(limit, 1))
            )
            return list(result.scalars().all())

    async def update_extraction_result(
        self,
        chunk_id: str,
        extraction_result: dict[str, Any],
        attempt_count: int = 1,
    ) -> None:
        """写入 Chunk 抽取结果，并将抽取状态标记为 succeeded、记录尝试次数。"""
        async with pg_manager.get_async_session_context() as session:
            await session.execute(
                update(KnowledgeChunk)
                .where(KnowledgeChunk.chunk_id == chunk_id)
                .values(
                    extraction_result=extraction_result,
                    graph_extraction_details={
                        "status": "succeeded",
                        "attempt_count": attempt_count,
                    },
                )
            )

    async def mark_graph_extraction_pending(self, chunk_id: str) -> None:
        """将 Chunk 图谱抽取状态重置为 pending、尝试次数清零。"""
        async with pg_manager.get_async_session_context() as session:
            await session.execute(
                update(KnowledgeChunk)
                .where(KnowledgeChunk.chunk_id == chunk_id)
                .values(graph_extraction_details={"status": "pending", "attempt_count": 0})
            )

    async def mark_graph_extraction_failed(self, chunk_id: str, attempt_count: int, error: str) -> None:
        """记录 Chunk 图谱抽取失败状态、尝试次数与截断到 4000 字符的错误信息。"""
        async with pg_manager.get_async_session_context() as session:
            await session.execute(
                update(KnowledgeChunk)
                .where(KnowledgeChunk.chunk_id == chunk_id)
                .values(
                    graph_extraction_details={
                        "status": "failed",
                        "attempt_count": attempt_count,
                        "last_error": error[:4000],
                        "last_attempt_at": utc_isoformat(),
                    }
                )
            )

    async def mark_graph_indexed(
        self,
        chunk_id: str,
        ent_ids: list[str] | None = None,
        tags: list[str] | None = None,
    ) -> None:
        """标记 Chunk 已完成图谱索引，并按需写入 ent_ids 与 tags（None 表示保持原值）。"""
        values: dict[str, Any] = {"graph_indexed": True}
        if ent_ids is not None:
            values["ent_ids"] = ent_ids
        if tags is not None:
            values["tags"] = tags

        async with pg_manager.get_async_session_context() as session:
            await session.execute(update(KnowledgeChunk).where(KnowledgeChunk.chunk_id == chunk_id).values(**values))

    async def mark_graph_structure_indexed(self, chunk_id: str, ent_ids: list[str]) -> None:
        """标记 Chunk 图谱结构已索引，并写入实体 ID 列表。"""
        async with pg_manager.get_async_session_context() as session:
            await session.execute(
                update(KnowledgeChunk)
                .where(KnowledgeChunk.chunk_id == chunk_id)
                .values(graph_structure_indexed=True, ent_ids=ent_ids)
            )

    async def reset_graph_state_by_kb_id(self, kb_id: str, clear_extraction_result: bool) -> int:
        """重置知识库下全部 Chunk 的图谱索引标记，返回更新行数。
        `clear_extraction_result` 为真时同时清空抽取结果、实体/标签并将抽取状态重置为 pending。
        """
        values: dict[str, Any] = {"graph_structure_indexed": False, "graph_indexed": False}
        if clear_extraction_result:
            values.update(
                {
                    "extraction_result": None,
                    "graph_extraction_details": {"status": "pending", "attempt_count": 0},
                    "ent_ids": None,
                    "tags": None,
                }
            )

        async with pg_manager.get_async_session_context() as session:
            result = await session.execute(update(KnowledgeChunk).where(KnowledgeChunk.kb_id == kb_id).values(**values))
            return int(result.rowcount or 0)
