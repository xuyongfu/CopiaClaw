"""AgentRunRequest 仓储。

该模型拥有自增 Integer ``id``（集群主键，仅用于保持 FIFO 顺序稳定）和唯一的 String
``request_id``（与 Message、AgentRun 表共享的幂等键）。所有公开查询均以
``request_id`` 为键。

状态转换使用 ``SELECT … FOR UPDATE`` 对同一行的派发与取消竞争进行串行化。
"""

from __future__ import annotations

from sqlalchemy import and_, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from copiaclaw.storage.postgres.models_business import AgentRunRequest
from copiaclaw.utils.datetime_utils import utc_now_naive


class AgentRunRequestRepository:
    """AgentRunRequest 的持久化查询与状态转换；查询按 request_id 定位，派发转换在行锁内完成。"""

    def __init__(self, db_session: AsyncSession):
        """绑定请求级数据库会话，所有排队查询与状态转换共用该事务。"""
        self.db = db_session

    async def get_by_request_id(self, request_id: str) -> AgentRunRequest | None:
        """按幂等 request_id 读取 AgentRunRequest。"""
        result = await self.db.execute(select(AgentRunRequest).where(AgentRunRequest.request_id == request_id))
        return result.scalar_one_or_none()

    async def lock_by_request_id(self, request_id: str) -> AgentRunRequest | None:
        """按 request_id 执行 ``SELECT ... FOR UPDATE``；由调用方决定状态分支。"""
        result = await self.db.execute(
            select(AgentRunRequest).where(AgentRunRequest.request_id == request_id).with_for_update()
        )
        return result.scalar_one_or_none()

    async def create(
        self,
        *,
        request_id: str,
        uid: str,
        agent_slug: str,
        conversation_thread_id: str,
        source: str = "chat",
        channel: str = "web",
        external_id: str | None = None,
        origin_metadata: dict | None = None,
        queue_policy: str = "enqueue",
        input_message_id: int,
        input_payload: dict | None = None,
        status: str = "queued",
    ) -> AgentRunRequest:
        """构造并 flush 一条新的 AgentRunRequest（默认 queued）；不提交事务，由调用方决定提交。"""
        request = AgentRunRequest(
            request_id=request_id,
            uid=str(uid),
            agent_slug=agent_slug,
            conversation_thread_id=conversation_thread_id,
            source=source,
            channel=channel,
            external_id=external_id,
            origin_metadata=origin_metadata or {},
            queue_policy=queue_policy,
            status=status,
            input_message_id=input_message_id,
            input_payload=input_payload or {},
        )
        self.db.add(request)
        await self.db.flush()
        return request

    def _queued_for_thread_query(
        self,
        *,
        uid: str,
        agent_slug: str,
        conversation_thread_id: str,
    ):
        """返回线程待处理请求；Steer 优先，其余请求保持 FIFO。"""
        return (
            select(AgentRunRequest)
            .where(
                AgentRunRequest.uid == str(uid),
                AgentRunRequest.agent_slug == agent_slug,
                AgentRunRequest.conversation_thread_id == conversation_thread_id,
                AgentRunRequest.status == "queued",
            )
            .order_by(
                (AgentRunRequest.queue_policy != "steer").asc(),
                AgentRunRequest.created_at.asc(),
                AgentRunRequest.id.asc(),
            )
        )

    async def get_pending_steer(
        self,
        *,
        uid: str,
        agent_slug: str,
        conversation_thread_id: str,
    ) -> AgentRunRequest | None:
        """读取线程内尚未派发的 Steer 请求。"""
        result = await self.db.execute(
            select(AgentRunRequest).where(
                AgentRunRequest.uid == str(uid),
                AgentRunRequest.agent_slug == agent_slug,
                AgentRunRequest.conversation_thread_id == conversation_thread_id,
                AgentRunRequest.queue_policy == "steer",
                AgentRunRequest.status == "queued",
            )
        )
        return result.scalar_one_or_none()

    async def get_queue_head(
        self,
        *,
        uid: str,
        agent_slug: str,
        conversation_thread_id: str,
    ) -> AgentRunRequest | None:
        """原子地读取并锁定 FIFO 队头（queued 状态）。"""
        result = await self.db.execute(
            self._queued_for_thread_query(uid=uid, agent_slug=agent_slug, conversation_thread_id=conversation_thread_id)
            .limit(1)
            .with_for_update()
        )
        return result.scalar_one_or_none()

    async def list_queued(
        self,
        *,
        uid: str,
        agent_slug: str,
        conversation_thread_id: str,
    ) -> list[AgentRunRequest]:
        """按 FIFO 顺序列出线程内 queued 请求：Steer 优先，其余按创建时间与自增 id 排序。"""
        result = await self.db.execute(
            self._queued_for_thread_query(uid=uid, agent_slug=agent_slug, conversation_thread_id=conversation_thread_id)
        )
        return list(result.scalars().all())

    async def get_queue_position_for(self, request: AgentRunRequest) -> int:
        """给定已加载的请求对象，返回 1-based FIFO 位置；不在 queued 队列返回 0。"""
        if request.status != "queued":
            return 0
        if request.queue_policy == "steer":
            return 1

        result = await self.db.execute(
            select(func.count())
            .select_from(AgentRunRequest)
            .where(
                AgentRunRequest.uid == request.uid,
                AgentRunRequest.agent_slug == request.agent_slug,
                AgentRunRequest.conversation_thread_id == request.conversation_thread_id,
                AgentRunRequest.status == "queued",
                or_(
                    AgentRunRequest.queue_policy == "steer",
                    and_(
                        AgentRunRequest.queue_policy != "steer",
                        (AgentRunRequest.created_at, AgentRunRequest.id) < (request.created_at, request.id),
                    ),
                ),
            )
        )
        return int(result.scalar_one()) + 1

    async def get_queue_position(self, request_id: str) -> int:
        """1-based FIFO 位置；请求不在 queued 队列返回 0。

        用 COUNT(*) 统计排在前面的 queued 请求，O(1) 行扫描而非拉全量。
        """
        request = await self.get_by_request_id(request_id)
        if request is None:
            return 0
        return await self.get_queue_position_for(request)

    async def mark_dispatched(self, request_id: str, *, run_id: str) -> AgentRunRequest | None:
        """在行锁内把 queued 请求标记为 dispatched 并记录 run_id 与时间；不存在或非 queued 时返回 None，
        仅 flush 不提交。"""
        request = await self.lock_by_request_id(request_id)
        if request is None or request.status != "queued":
            return None
        now = utc_now_naive()
        request.status = "dispatched"
        request.dispatched_run_id = run_id
        request.dispatched_at = now
        request.updated_at = now
        await self.db.flush()
        return request
