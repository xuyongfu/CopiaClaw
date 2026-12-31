"""主动上下文压缩的 HTTP 与 PostgreSQL checkpoint 集成测试。"""

from __future__ import annotations

import os
import uuid
from collections.abc import AsyncGenerator
from typing import Annotated, Any, TypedDict

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from server.routers.chat_router import chat
from server.utils.auth_middleware import get_db, get_required_user
from copiaclaw.services import context_compression_service
from copiaclaw.storage.postgres.manager import pg_manager
from copiaclaw.storage.postgres.models_business import Conversation, Project, User

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


class _CheckpointState(TypedDict, total=False):
    """最小 LangGraph state schema，覆盖消息与摘要事件字段。"""
    messages: Annotated[list[AnyMessage], add_messages]
    _summarization_event: dict[str, Any]
    _summarization_session_id: str
    token_usage: dict[str, Any]


class _Context:
    """测试用上下文对象，携带 uid、thread_id 与摘要阈值。"""
    uid = ""
    thread_id = ""
    summary_threshold = 200

    def update_from_dict(self, values):
        """将传入键值逐项写入实例属性，模拟上下文配置应用。"""
        for key, value in values.items():
            setattr(self, key, value)


@pytest_asyncio.fixture(autouse=True)
async def isolated_pg_manager() -> AsyncGenerator[None, None]:
    """为当前事件循环重建并关闭全局 PG 管理器，避免连接池任务跨 loop 泄漏。"""
    if pg_manager._initialized:
        await pg_manager.close()
    pg_manager.initialize()
    try:
        yield
    finally:
        await pg_manager.close()


async def test_compress_thread_persists_canonical_checkpoint_through_http(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """成功 HTTP 请求通过真实 PostgreSQL checkpointer 写入摘要事件。"""
    thread_id = f"pytest-compression-{uuid.uuid4()}"
    uid = f"pytest-user-{uuid.uuid4()}"
    project_id = str(uuid.uuid4())
    engine = create_async_engine(os.environ["POSTGRES_URL"], pool_pre_ping=True)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    checkpointer = await pg_manager.setup_langgraph_checkpointer()

    builder = StateGraph(_CheckpointState)
    builder.add_node("idle", lambda _state: {})
    builder.add_edge(START, "idle")
    builder.set_finish_point("idle")
    graph = builder.compile(checkpointer=checkpointer)
    graph_config = {"configurable": {"uid": uid, "thread_id": thread_id}}
    original_messages = [
        HumanMessage(content="first question"),
        AIMessage(content="first answer"),
        HumanMessage(content="latest question"),
    ]
    await graph.ainvoke({"messages": original_messages}, config=graph_config)

    user = User(username=uid, uid=uid, password_hash="test", role="user")
    async with session_factory() as db:
        db.add(user)
        await db.flush()
        db.add(
            Project(
                id=project_id,
                uid=uid,
                selection_status="implicit",
                workdir_path=f"projects/{project_id}",
                directory_mode="managed",
            )
        )
        await db.flush()
        db.add(
            Conversation(
                thread_id=thread_id,
                uid=uid,
                project_id=project_id,
                agent_id="main",
                status="active",
            )
        )
        await db.commit()

    class Agent:
        """声明上下文压缩能力并返回预编译图的最小 Agent 桩。"""
        capabilities = ["context_compression"]
        context_schema = _Context

        async def get_graph(self, *, context):
            """校验注入上下文携带当前 uid 与 thread_id 后返回共享测试图。"""
            assert context.uid == uid
            assert context.thread_id == thread_id
            return graph

    class AgentRepo:
        """返回固定 ChatbotAgent 配置的仓库桩。"""
        def __init__(self, _db):
            """忽略传入的会话对象，仅满足协作者的构造签名。"""
            pass

        async def get_visible_by_slug(self, **_kwargs):
            """返回可见 agent 条目，仅提供后端 id 与空的 context 配置。"""
            return type("AgentItem", (), {"backend_id": "ChatbotAgent", "config_json": {"context": {}}})()

    class Compressor:
        """模拟摘要中间件，校验输入消息并返回固定摘要事件与统计。"""
        async def aforce_summarize(self, values):
            """断言收到原始三条消息，并返回固定摘要事件与完成统计。"""
            assert [message.content for message in values["messages"]] == [
                "first question",
                "first answer",
                "latest question",
            ]
            return {
                "_summarization_event": {
                    "cutoff_index": 2,
                    "summary_message": AIMessage(content="summary of the first exchange"),
                    "file_path": "/home/gem/user-data/projects/history.md",
                },
                "_summarization_session_id": "session-1",
            }, {
                "status": "completed",
                "before_tokens": 30,
                "after_tokens": 20,
                "compressed_messages": 2,
                "file_path": "/home/gem/user-data/projects/history.md",
            }

    async def normalize(*_args, **_kwargs):
        """返回空 agent context 配置的异步桩。"""
        return {}

    async def resolve_model(*_args, **_kwargs):
        """返回固定模型标识的异步桩。"""
        return "test:model"

    async def workdir(**_kwargs):
        """返回当前测试项目工作目录的异步桩。"""
        return f"projects/{project_id}"

    async def runtime(**_kwargs):
        """供运行时检查与释放替换的空操作异步桩。"""
        return None

    async def build_context(agent_config, *, thread_id, uid):
        """把 agent 配置与 thread_id、uid 合并为注入的上下文。"""
        return {**agent_config, "thread_id": thread_id, "uid": uid}

    monkeypatch.setattr(context_compression_service, "AgentRepository", AgentRepo)
    monkeypatch.setattr(context_compression_service.agent_manager, "get_agent", lambda _backend_id: Agent())
    monkeypatch.setattr(context_compression_service, "normalize_agent_context_config", normalize)
    monkeypatch.setattr(context_compression_service, "resolve_agent_run_model_spec", resolve_model)
    monkeypatch.setattr(context_compression_service, "ensure_conversation_workdir_available", workdir)
    monkeypatch.setattr(context_compression_service, "_ensure_runtime_available", runtime)
    monkeypatch.setattr(context_compression_service, "_release_runtime", runtime)
    monkeypatch.setattr(context_compression_service, "build_agent_input_context", build_context)
    monkeypatch.setattr(context_compression_service, "create_agent_composite_backend", lambda _context: object())
    monkeypatch.setattr(
        context_compression_service,
        "create_summary_middleware_from_context",
        lambda _context, *, backend: Compressor(),
    )

    app = FastAPI()
    app.include_router(chat, prefix="/api")

    async def override_db():
        """FastAPI 依赖覆盖：按请求提供绑定测试数据库的会话。"""
        async with session_factory() as db:
            yield db

    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_required_user] = lambda: user

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            response = await client.post(f"/api/chat/thread/{thread_id}/compress", json={})

        assert response.status_code == 200, response.text
        assert response.json()["status"] == "completed"
        state = await graph.aget_state(graph_config)
        assert [message.content for message in state.values["messages"]] == [
            "first question",
            "first answer",
            "latest question",
        ]
        assert state.values["_summarization_event"]["cutoff_index"] == 2
        assert state.values["_summarization_event"]["summary_message"].content == "summary of the first exchange"
        assert state.values["_summarization_session_id"] == "session-1"
        assert state.values["token_usage"]["summary_trigger_tokens"] == 200 * 1024
    finally:
        await checkpointer.adelete_thread(thread_id)
        async with session_factory() as db:
            await db.execute(delete(Conversation).where(Conversation.thread_id == thread_id))
            await db.execute(delete(Project).where(Project.id == project_id))
            await db.execute(delete(User).where(User.uid == uid))
            await db.commit()
        await engine.dispose()
