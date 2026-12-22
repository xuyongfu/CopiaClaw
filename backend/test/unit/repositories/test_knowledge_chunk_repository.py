"""KnowledgeChunkRepository 批量查询单元测试：覆盖超过 SQL IN 批大小按批拆分与结果合并排序。"""
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from copiaclaw.repositories import knowledge_chunk_repository as repo_module
from copiaclaw.repositories.knowledge_chunk_repository import KnowledgeChunkRepository, SQL_IN_BATCH_SIZE


def _extract_id_batch(statement) -> list[str]:
    """从编译 SQL 参数中提取唯一的 file_id 列表参数并断言只存在一批。"""
    id_batches = [value for value in statement.compile().params.values() if isinstance(value, list | tuple) and value]
    assert len(id_batches) == 1
    return list(id_batches[0])


@pytest.mark.asyncio
async def test_count_by_file_ids_splits_large_inputs(monkeypatch):
    """验证超大批量 file_id 按 SQL_IN_BATCH_SIZE 分批统计并汇总各文件计数。"""
    file_ids = [f"file-{index}" for index in range(SQL_IN_BATCH_SIZE + 5)]
    batch_lengths: list[int] = []
    seen_file_ids: list[str] = []

    class FakeResult:
        """提供 all() 返回按 file_id 生成的计数的假结果。"""
        def __init__(self, batch: list[str]):
            """保存当前批次 file_id。"""
            self.batch = batch

        def all(self):
            """返回每文件计数为 1 的行列表。"""
            return [(file_id, 1) for file_id in self.batch]

    class FakeSession:
        """记录每批查询长度并返回对应 FakeResult 的假会话。"""
        async def execute(self, statement):
            """提取隔离参数批次、记录长度与文件 ID，并返回假结果。"""
            batch = _extract_id_batch(statement)
            batch_lengths.append(len(batch))
            seen_file_ids.extend(batch)
            return FakeResult(batch)

    @asynccontextmanager
    async def fake_session_context():
        """异步上下文经理，交出单个 FakeSession。"""
        yield FakeSession()

    monkeypatch.setattr(repo_module.pg_manager, "get_async_session_context", fake_session_context)

    counts = await KnowledgeChunkRepository().count_by_file_ids(file_ids)

    assert batch_lengths == [SQL_IN_BATCH_SIZE, 5]
    assert seen_file_ids == file_ids
    assert counts["file-0"] == 1
    assert counts[f"file-{SQL_IN_BATCH_SIZE + 4}"] == 1


@pytest.mark.asyncio
async def test_list_by_file_ids_splits_large_inputs(monkeypatch):
    """验证超大批量 file_id 分批读取 chunk，并按 file_id 排序合并返回。"""
    file_ids = [
        *(f"file-b-{index:05d}" for index in range(SQL_IN_BATCH_SIZE)),
        *(f"file-a-{index:05d}" for index in range(5)),
    ]
    batch_lengths: list[int] = []

    class FakeScalarResult:
        """封装 chunks 列表并提供 all() 的假标量结果。"""
        def __init__(self, chunks: list[SimpleNamespace]):
            """保存 chunk 列表。"""
            self.chunks = chunks

        def all(self):
            """返回 chunk 列表。"""
            return self.chunks

    class FakeResult:
        """提供 scalars() 返回 FakeScalarResult 的假结果。"""
        def __init__(self, chunks: list[SimpleNamespace]):
            """保存 chunk 列表。"""
            self.chunks = chunks

        def scalars(self):
            """包装并返回假标量结果。"""
            return FakeScalarResult(self.chunks)

    class FakeSession:
        """按查询批次生成单 chunk 并记录批次长度的假会话。"""
        async def execute(self, statement):
            """提取批次、记录长度并为每个 file_id 构造 chunk_index=0 的轻量对象。"""
            batch = _extract_id_batch(statement)
            batch_lengths.append(len(batch))
            return FakeResult([SimpleNamespace(file_id=file_id, chunk_index=0) for file_id in batch])

    @asynccontextmanager
    async def fake_session_context():
        """异步上下文经理，交出单个 FakeSession。"""
        yield FakeSession()

    monkeypatch.setattr(repo_module.pg_manager, "get_async_session_context", fake_session_context)

    chunks = await KnowledgeChunkRepository().list_by_file_ids(file_ids)

    assert batch_lengths == [SQL_IN_BATCH_SIZE, 5]
    assert [chunk.file_id for chunk in chunks] == sorted(file_ids)
