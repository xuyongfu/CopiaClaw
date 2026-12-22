"""知识库管理器职责边界测试：覆盖执行器构造线程隔离与去重、资源删除顺序、解析异常统计刷新及查询/一致性检测委派。"""
import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from copiaclaw.knowledge.manager import KnowledgeBaseManager
from copiaclaw.knowledge.read_models import KnowledgeBaseConfig

pytestmark = pytest.mark.asyncio


async def test_executor_construction_is_offloaded_from_event_loop(tmp_path, monkeypatch):
    """构造执行器被卸载到事件循环线程之外执行，避免同步初始化阻塞事件循环。"""
    manager = KnowledgeBaseManager(str(tmp_path))
    event_loop_thread = threading.get_ident()
    construction_threads: list[int] = []
    executor = object()

    def create_executor(_kb_type: str, _work_dir: str):
        """记录执行器构造线程并返回预置执行器单例。"""
        construction_threads.append(threading.get_ident())
        return executor

    monkeypatch.setattr("copiaclaw.knowledge.manager.KnowledgeBaseFactory.create", create_executor)

    assert await manager._get_or_create_kb_instance("fake") is executor
    assert construction_threads and construction_threads[0] != event_loop_thread


async def test_concurrent_executor_construction_is_deduplicated(tmp_path, monkeypatch):
    """并发请求同一类型的执行器时只构造一次，并共享同一实例。"""
    manager = KnowledgeBaseManager(str(tmp_path))
    construction_count = 0
    executor = object()

    def create_executor(_kb_type: str, _work_dir: str):
        """统计执行器构造次数并返回预置执行器实例。"""
        nonlocal construction_count
        construction_count += 1
        return executor

    monkeypatch.setattr("copiaclaw.knowledge.manager.KnowledgeBaseFactory.create", create_executor)

    results = await asyncio.gather(
        manager._get_or_create_kb_instance("fake"),
        manager._get_or_create_kb_instance("fake"),
    )

    assert results == [executor, executor]
    assert construction_count == 1


async def test_delete_database_cleans_resources_before_deleting_record(tmp_path, monkeypatch):
    """delete_database 先清理执行器资源再删除数据库记录，并返回清理结果。"""
    calls = []
    manager = KnowledgeBaseManager(str(tmp_path))

    class FakeExecutor:
        """记录资源清理调用的执行器桩。"""
        async def cleanup_database_resources(self, kb_id: str) -> dict:
            """记录清理调用并返回成功消息。"""
            calls.append(("cleanup", kb_id))
            return {"message": "删除成功"}

    class FakeRepository:
        """记录数据库记录删除调用的仓储桩。"""
        async def delete(self, kb_id: str) -> None:
            """记录删除调用。"""
            calls.append(("delete_record", kb_id))

    async def get_kb_executor(_kb_id: str):
        """返回 FakeExecutor 实例。"""
        return FakeExecutor()

    monkeypatch.setattr(manager, "get_kb_executor", get_kb_executor)
    monkeypatch.setattr(
        "copiaclaw.repositories.knowledge_base_repository.KnowledgeBaseRepository",
        FakeRepository,
    )

    result = await manager.delete_database("kb_1")

    assert result == {"message": "删除成功"}
    assert calls == [("cleanup", "kb_1"), ("delete_record", "kb_1")]


@pytest.mark.parametrize("refresh_stats_fails", [False, True])
async def test_parse_file_refreshes_stats_and_keeps_original_error_after_executor_failure(
    tmp_path, monkeypatch, refresh_stats_fails
):
    """解析失败时仍刷新数据库统计；统计刷新自身失败不会掩盖原始解析异常。"""
    manager = KnowledgeBaseManager(str(tmp_path))
    refreshed = []

    class FakeExecutor:
        """解析必定抛错的执行器桩。"""
        async def parse_file(self, *args, **kwargs):
            """抛出 ValueError 模拟解析失败。"""
            raise ValueError("parse failed")

    async def get_kb_config(_kb_id: str):
        """返回指定 kb 的基础知识库配置。"""
        return KnowledgeBaseConfig(kb_id="kb_1", kb_type="fake")

    if refresh_stats_fails:

        async def refresh_database_stats(_kb_id: str):
            """统计刷新失败桩，抛出 RuntimeError。"""
            raise RuntimeError("stats failed")
    else:

        async def refresh_database_stats(kb_id: str):
            """统计刷新成功桩，记录被刷新的 kb_id。"""
            refreshed.append(kb_id)
            return {}

    monkeypatch.setattr(manager, "get_kb_config", get_kb_config)
    monkeypatch.setattr(manager, "_get_or_create_kb_instance", AsyncMock(return_value=FakeExecutor()))
    monkeypatch.setattr(manager, "_refresh_database_stats", refresh_database_stats)

    with pytest.raises(ValueError, match="parse failed"):
        await manager.parse_file("kb_1", "file_1")

    if not refresh_stats_fails:
        assert refreshed == ["kb_1"]


async def test_update_query_params_delegates_persistence_to_manager(tmp_path, monkeypatch):
    """update_kb_query_params 将 query_params 合并持久化委派给知识库仓储。"""
    manager = KnowledgeBaseManager(str(tmp_path))
    calls = []

    class FakeRepository:
        """记录 query_params 合并调用的仓储桩。"""
        async def merge_query_params_options(self, kb_id: str, params: dict):
            """记录合并调用参数并返回占位对象。"""
            calls.append((kb_id, params))
            return object()

    monkeypatch.setattr(
        "copiaclaw.repositories.knowledge_base_repository.KnowledgeBaseRepository",
        FakeRepository,
    )

    await manager.update_kb_query_params("kb_1", {"top_k": 5})

    assert calls == [("kb_1", {"top_k": 5})]


async def test_consistency_check_delegates_type_resources_to_executor(tmp_path, monkeypatch):
    """detect_data_inconsistencies 将各类型资源检查委派给对应执行器，并汇总缺失统计。"""
    manager = KnowledgeBaseManager(str(tmp_path))
    calls = []

    class FakeExecutor:
        """记录已知/托管 kb 集合的资源检测执行器桩。"""
        async def detect_data_inconsistencies(self, known_kb_ids: set[str], managed_kb_ids: set[str]):
            """记录检测入参并返回空的缺失结果。"""
            calls.append((known_kb_ids, managed_kb_ids))
            return {"missing_collections": [], "missing_files": []}

    class FakeRepository:
        """返回两条不同类型知识库记录的仓储桩。"""
        async def get_all(self):
            """返回 milvus 与 dify 两条知识库记录。"""
            return [
                SimpleNamespace(kb_id="kb_1", kb_type="milvus"),
                SimpleNamespace(kb_id="kb_2", kb_type="dify"),
            ]

    manager.kb_instances["milvus"] = FakeExecutor()
    monkeypatch.setattr(
        "copiaclaw.repositories.knowledge_base_repository.KnowledgeBaseRepository",
        FakeRepository,
    )

    result = await manager.detect_data_inconsistencies()

    assert calls == [({"kb_1", "kb_2"}, {"kb_1"})]
    assert result["total_missing_collections"] == 0
    assert result["total_missing_files"] == 0
