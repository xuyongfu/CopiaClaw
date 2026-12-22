"""覆盖知识库历史虚拟目录迁移服务在任务自有事务中分批执行与结果聚合的单元测试。"""
import pytest

from copiaclaw.services.knowledge_folder_service import KnowledgeFolderService

pytestmark = pytest.mark.asyncio


class FakeContext:
    """记录任务上下文内事务调用次数与最终结果的替身。"""
    def __init__(self) -> None:
        """初始化事务计数与结果字段。"""
        self.transactions = 0
        self.result = None

    async def raise_if_cancelled(self) -> None:
        """模拟未收到取消请求。"""
        return None

    async def run_owned_transaction(self, operation) -> None:
        """统计事务次数并以 owned-session 执行传入操作。"""
        self.transactions += 1
        await operation("owned-session", object())

    async def set_progress(self, progress: float, message: str | None = None) -> None:
        """接受进度上报但不存储。"""
        return None

    async def set_result(self, result: dict) -> None:
        """保存任务结果。"""
        self.result = result


class FakeRepository:
    """按批次返回预置迁移统计并记录所用会话的仓储替身。"""
    def __init__(self) -> None:
        """初始化预置批次结果与已用会话记录。"""
        self.batches = [
            {
                "scanned": 1,
                "processed": 1,
                "created_folders": 1,
                "conflict_file_ids": [],
                "last_file_id": "file-1",
            },
            {"scanned": 0, "processed": 0, "created_folders": 0, "conflict_file_ids": []},
            {"scanned": 0, "processed": 0, "created_folders": 0, "conflict_file_ids": []},
        ]
        self.sessions = []

    async def detect_virtual_folder_data(self, kb_id: str) -> dict:
        """有剩余批次时返回待迁移数据，否则返回已完成。"""
        if self.batches:
            return {"remaining_steps": 1, "file_count": 1}
        return {"remaining_steps": 0, "file_count": 0}

    async def migrate_virtual_folder_batch(self, session, **kwargs) -> dict:
        """记录所用会话并弹出下一批迁移结果。"""
        self.sessions.append(session)
        return self.batches.pop(0)


async def test_virtual_folder_batches_run_inside_task_owned_transaction() -> None:
    """验证虚拟目录迁移每批都在任务自有事务中执行，直到没有可迁移数据并正确聚合批次结果。"""
    repository = FakeRepository()
    context = FakeContext()

    result = await KnowledgeFolderService(repository).migrate_virtual_folder_data(
        context,
        kb_id="kb-1",
        operator_id="user-1",
    )

    assert context.transactions == 3
    assert repository.sessions == ["owned-session"] * 3
    assert result == {
        "processed_steps": 1,
        "created_folders": 1,
        "conflict_files": 0,
        "remaining_files": 0,
    }
