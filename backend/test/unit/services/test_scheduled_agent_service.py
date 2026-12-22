"""覆盖 scheduled_agent_service 的 cron/时区校验、权限检查、执行投影、幂等触发与失败恢复的单元测试。"""
from contextlib import asynccontextmanager
from datetime import datetime
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from copiaclaw.services import scheduled_agent_service as service
from copiaclaw.services.scheduled_agent_service import next_run_at, validate_schedule


def test_next_run_at_uses_timezone_and_returns_utc_naive_datetime():
    """next_run_at 按指定 IANA 时区计算下一次触发并换算为无时区 UTC。"""
    result = next_run_at("0 9 * * *", "Asia/Shanghai", datetime(2026, 8, 26, 0, 0))

    assert result == datetime(2026, 8, 26, 1, 0)
    assert result.tzinfo is None


@pytest.mark.parametrize(
    ("expression", "timezone"),
    [("every day", "Asia/Shanghai"), ("0 9 * * * *", "Asia/Shanghai"), ("0 9 * * *", "Mars/Olympus")],
)
def test_validate_schedule_rejects_invalid_expression_or_timezone(expression, timezone):
    """非法 cron 表达式、非 5 段表达式或无效时区统一以 422 拒绝。"""
    with pytest.raises(HTTPException) as exc_info:
        validate_schedule(expression, timezone)

    assert exc_info.value.status_code == 422


def test_validate_schedule_accepts_five_field_cron_and_iana_timezone():
    """合法 5 段 cron 与 IANA 时区通过校验并原样返回。"""
    assert validate_schedule("*/15 * * * *", "UTC") == ("*/15 * * * *", "UTC")


def test_validate_schedule_rejects_expression_without_future_occurrence():
    """语法合法但无未来触发时间的表达式以 422 拒绝。"""
    with pytest.raises(HTTPException) as exc_info:
        validate_schedule("0 0 31 2 *", "UTC")

    assert exc_info.value.status_code == 422


@pytest.mark.asyncio
async def test_validate_project_rejects_project_owned_by_another_user(monkeypatch):
    """_validate_project 对他人或不可见项目返回 404。"""
    class ProjectRepository:
        """锁定活动项目并模拟无权访问的仓储替身。"""
        def __init__(self, db):
            """忽略数据库会话参数。"""
            del db

        async def lock_active_for_user(self, project_id, uid):
            """断言查询参数并返回 None。"""
            assert (project_id, uid) == ("project-1", "user-2")
            return None

    monkeypatch.setattr(service, "ProjectRepository", ProjectRepository)

    with pytest.raises(HTTPException) as exc_info:
        await service._validate_project("project-1", SimpleNamespace(uid="user-2"), object())

    assert exc_info.value.status_code == 404


@pytest.mark.asyncio
async def test_validate_agent_rejects_agent_outside_user_visibility(monkeypatch):
    """_validate_agent 对用户不可见的智能体返回 404。"""
    class AgentRepository:
        """模拟主智能体对当前用户不可见的仓储替身。"""
        def __init__(self, db):
            """忽略数据库会话参数。"""
            del db

        async def get_visible_by_slug(self, *, slug, user, kind):
            """断言查询参数并返回 None。"""
            assert (slug, user.uid, kind) == ("private-agent", "user-2", "main")
            return None

    monkeypatch.setattr(service, "AgentRepository", AgentRepository)

    with pytest.raises(HTTPException) as exc_info:
        await service._validate_agent("private-agent", SimpleNamespace(uid="user-2"), object())

    assert exc_info.value.status_code == 404


def test_scheduled_run_model_owns_execution_configuration_snapshot():
    """ScheduledAgentRun 表保存每次执行所需的配置快照列。"""
    from copiaclaw.storage.postgres.models_business import ScheduledAgentRun

    assert {"project_id", "agent_slug", "conversation_title", "prompt", "tool_approval_mode", "model_spec"}.issubset(
        ScheduledAgentRun.__table__.c.keys()
    )


def test_scheduled_run_model_uses_unique_thread_per_execution_and_preserves_history():
    """ScheduledAgentJob 项目外键与 ScheduledAgentRun.job 外键均为 CASCADE，且每次执行 thread_id 具有唯一约束。"""
    from copiaclaw.storage.postgres.models_business import ScheduledAgentJob, ScheduledAgentRun

    project_fk = next(
        constraint
        for constraint in ScheduledAgentJob.__table__.foreign_key_constraints
        if constraint.name == "fk_scheduled_agent_jobs_project_uid"
    )
    assert project_fk.ondelete == "CASCADE"
    foreign_key = next(iter(ScheduledAgentRun.__table__.c.job_id.foreign_keys))
    assert foreign_key.ondelete == "CASCADE"
    unique_columns = {
        tuple(constraint.columns.keys())
        for constraint in ScheduledAgentRun.__table__.constraints
        if constraint.__class__.__name__ == "UniqueConstraint"
    }
    assert ("thread_id",) in unique_columns


def test_execution_projection_reads_terminal_status_from_agent_run():
    """执行投影在 Run 已派发时以 AgentRun 的终态、错误与完成时间作为事实源。"""
    scheduled_run = SimpleNamespace(
        status="submitted",
        to_dict=lambda: {
            "status": "submitted",
            "run_id": None,
            "error_message": None,
            "completed_at": None,
        },
    )
    request = SimpleNamespace(status="dispatched", dispatched_run_id="run-1", error_message=None)
    run = SimpleNamespace(
        status="failed",
        error_message="模型不可用",
        finished_at=datetime(2026, 8, 27, 10, 0),
    )

    result = service._execution_to_dict(scheduled_run, request, run)

    assert result == {
        "status": "failed",
        "run_id": "run-1",
        "error_message": "模型不可用",
        "completed_at": "2026-08-27T10:00:00Z",
        "conversation_available": True,
    }


def test_execution_projection_does_not_offer_conversation_before_request_exists():
    """Request 尚未创建时投影不提供对话入口。"""
    scheduled_run = SimpleNamespace(
        status="failed",
        to_dict=lambda: {"status": "failed", "thread_id": "reserved-thread"},
    )

    result = service._execution_to_dict(scheduled_run, None, None)

    assert result["conversation_available"] is False


@pytest.mark.asyncio
async def test_enabling_paused_job_schedules_from_current_time(monkeypatch):
    """重新启用暂停任务时基于当前时间重算 next_run_at 而非沿用历史时间。"""
    now = datetime(2026, 8, 27, 10, 0)
    next_time = datetime(2026, 8, 28, 1, 0)
    job = SimpleNamespace(
        cron_expression="0 9 * * *",
        timezone="Asia/Shanghai",
        enabled=False,
        next_run_at=datetime(2026, 8, 20, 1, 0),
        updated_at=None,
        to_dict=lambda: {"enabled": job.enabled, "next_run_at": job.next_run_at},
    )

    class Repository:
        """锁定并返回目标任务的仓储替身。"""
        async def get_job(self, job_id, uid, *, lock):
            """断言 (job_id, uid, lock=True) 并返回预置任务。"""
            assert (job_id, uid, lock) == ("job-1", "user-1", True)
            return job

    class Db:
        """提供 commit 的数据库替身。"""
        async def commit(self):
            """无副作用地完成提交。"""
            return None

    monkeypatch.setattr(service, "ScheduledAgentRepository", lambda _db: Repository())
    monkeypatch.setattr(service, "utc_now_naive", lambda: now)
    monkeypatch.setattr(service, "next_run_at", lambda expression, timezone, after: next_time)

    result = await service.update_scheduled_job(
        job_id="job-1",
        user=SimpleNamespace(uid="user-1"),
        db=Db(),
        data={"enabled": True},
    )

    assert result == {"enabled": True, "next_run_at": next_time}


@pytest.mark.asyncio
async def test_run_now_rejects_request_id_reused_for_another_job(monkeypatch):
    """立即运行复用属于另一任务的 request_id 时返回 409。"""
    job = SimpleNamespace(id="job-2")
    existing_run = SimpleNamespace(job_id="job-1")

    class Repository:
        """按稳定 request id 查回属于其他任务的执行记录。"""
        async def get_job(self, job_id, uid, *, lock):
            """断言锁定参数并返回目标任务。"""
            assert (job_id, uid, lock) == ("job-2", "user-1", True)
            return job

        async def get_run(self, run_id):
            """断言由稳定身份派生的 run_id 并返回其他任务的执行记录。"""
            assert run_id == service.build_request_id("scheduled-run", "user-1:manual:manual-request-1")
            return existing_run

    monkeypatch.setattr(service, "ScheduledAgentRepository", lambda _db: Repository())

    with pytest.raises(HTTPException) as exc_info:
        await service.run_scheduled_job_now(
            job_id="job-2",
            request_id="manual-request-1",
            user=SimpleNamespace(uid="user-1"),
            db=object(),
        )

    assert exc_info.value.status_code == 409


@pytest.mark.asyncio
async def test_recovery_continues_after_one_dispatch_fails(monkeypatch):
    """恢复扫描逐个派发 dispatching 执行，单个失败不阻断后续记录，返回成功数量。"""
    records = [SimpleNamespace(id="run-failing"), SimpleNamespace(id="run-success")]
    dispatched = []

    class Repository:
        """返回待恢复执行列表的仓储替身。"""
        def __init__(self, db):
            """忽略数据库会话参数。"""
            del db

        async def list_dispatching_runs(self, *, before, limit):
            """断言 limit 并返回待恢复执行列表。"""
            del before
            assert limit == 10
            return records

    @asynccontextmanager
    async def session_context():
        """提供空异步会话上下文。"""
        yield object()

    async def dispatch(*, scheduled_run_id):
        """记录派发顺序并在首个执行上抛出持续异常。"""
        dispatched.append(scheduled_run_id)
        if scheduled_run_id == "run-failing":
            raise RuntimeError("持续失败")
        return {"status": "submitted"}

    monkeypatch.setattr(service.pg_manager, "get_async_session_context", session_context)
    monkeypatch.setattr(service, "ScheduledAgentRepository", Repository)
    monkeypatch.setattr(service, "dispatch_scheduled_run", dispatch)

    assert await service.recover_scheduled_dispatches(limit=10) == 1
    assert dispatched == ["run-failing", "run-success"]


@pytest.mark.asyncio
async def test_due_job_claiming_continues_after_one_dispatch_fails(monkeypatch):
    """到期任务领取循环在单个派发失败后继续领取，直到无候选并返回成功数量。"""
    runs = iter(
        [
            SimpleNamespace(id="run-failing", status="dispatching"),
            SimpleNamespace(id="run-success", status="dispatching"),
            None,
        ]
    )
    dispatched = []

    @asynccontextmanager
    async def session_context():
        """提供空异步会话上下文。"""
        yield object()

    async def claim(*, db, now):
        """依次返回待派发执行，耗尽后返回 None。"""
        del db, now
        return next(runs)

    async def dispatch(*, scheduled_run_id):
        """记录派发顺序并在首个执行上抛出持续异常。"""
        dispatched.append(scheduled_run_id)
        if scheduled_run_id == "run-failing":
            raise RuntimeError("持续失败")
        return {"status": "submitted"}

    monkeypatch.setattr(service.pg_manager, "get_async_session_context", session_context)
    monkeypatch.setattr(service, "_claim_due_run", claim)
    monkeypatch.setattr(service, "dispatch_scheduled_run", dispatch)

    assert await service.claim_and_dispatch_due_jobs(limit=3) == 2
    assert dispatched == ["run-failing", "run-success"]


@pytest.mark.asyncio
async def test_claim_disables_invalid_schedule_and_continues_to_next_job(monkeypatch):
    """领取到期任务时停用 cron/时区非法任务并继续处理下一任务，两个任务各自提交。"""
    invalid = SimpleNamespace(
        id="job-invalid",
        cron_expression="0 9 * * *",
        timezone="Mars/Olympus",
        next_run_at=datetime(2026, 8, 27, 1, 0),
        enabled=True,
        updated_at=None,
    )
    valid = SimpleNamespace(
        id="job-valid",
        cron_expression="0 9 * * *",
        timezone="UTC",
        next_run_at=datetime(2026, 8, 27, 9, 0),
        enabled=True,
        updated_at=None,
    )
    jobs = iter([invalid, valid])
    commits = 0

    class Repository:
        """依次返回非法与合法到期任务的仓储替身。"""
        async def claim_due_job(self, *, now):
            """断言 now 并返回下一个任务。"""
            assert now == datetime(2026, 8, 27, 10, 0)
            return next(jobs)

    class Db:
        """累计 commit 次数的数据库替身。"""
        async def commit(self):
            """累计一次 commit 调用。"""
            nonlocal commits
            commits += 1

    run = SimpleNamespace(id="run-valid")

    async def create_run_record(**kwargs):
        """断言只为合法任务创建执行记录并返回预置 Run。"""
        assert kwargs["job"] is valid
        return run

    monkeypatch.setattr(service, "ScheduledAgentRepository", lambda _db: Repository())
    monkeypatch.setattr(service, "_create_run_record", create_run_record)

    result = await service._claim_due_run(db=Db(), now=datetime(2026, 8, 27, 10, 0))

    assert result is run
    assert invalid.enabled is False
    assert valid.next_run_at == datetime(2026, 8, 28, 9, 0)
    assert commits == 2

def test_scheduled_run_to_dict_omits_nonexistent_derived_columns():
    """ScheduledAgentRun.to_dict 只返回模型实际列，不虚构 run_id/completed_at。"""
    from copiaclaw.storage.postgres.models_business import ScheduledAgentRun

    run = ScheduledAgentRun(
        id="run-1",
        job_id="job-1",
        request_id="req-1",
        thread_id="thread-1",
        trigger="manual",
        occurrence_key="manual:req-1",
        scheduled_for=datetime(2026, 8, 27, 9, 0),
        project_id="project-1",
        agent_slug="chatbot",
        conversation_title="demo",
        prompt="hello",
        tool_approval_mode="default",
        status="dispatching",
        error_message=None,
        created_at=datetime(2026, 8, 27, 9, 0),
    )

    data = run.to_dict()

    assert data["id"] == "run-1"
    assert "run_id" not in data
    assert "completed_at" not in data
