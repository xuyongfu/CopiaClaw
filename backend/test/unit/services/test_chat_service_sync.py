"""聊天服务同步与状态恢复单元测试：覆盖智能体上下文/运行时解析、最终 checkpoint 消息与审计对账、中断终态提交、工作区提示词合并及线程状态视图。"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from langchain.messages import AIMessage, HumanMessage, ToolMessage

from copiaclaw.agents import context as agent_context
from copiaclaw.workspace import paths as workspace_paths
from copiaclaw.services import chat_service as svc


def _empty_agent_context(_uid: str) -> str:
    """返回空的工作区智能体上下文字符串。"""
    return ""


async def _fake_normalize_agent_context_config(context, **_kwargs):
    """返回上下文配置的浅拷贝，替代真实规范化逻辑。"""
    return dict(context or {})


async def _resolve_test_workdir(**_kwargs):
    """返回测试 Conversation 的 Project Workdir。"""

    return "projects/11111111-1111-4111-8111-111111111111"


def test_build_agent_context_applies_runtime_input_to_declared_fields() -> None:
    """验证构建智能体上下文时仅写入 schema 已声明字段，未知字段被忽略且不会覆盖 update 方法。"""
    agent = SimpleNamespace(context_schema=agent_context.BaseContext)

    context = svc._build_agent_context(
        agent,
        {
            "thread_id": "thread-1",
            "uid": "user-1",
            "system_prompt": "runtime prompt",
            "unknown_field": "ignored",
            "update": "must not shadow the method",
        },
    )

    assert context.thread_id == "thread-1"
    assert context.uid == "user-1"
    assert context.system_prompt == "runtime prompt"
    assert not hasattr(context, "unknown_field")
    assert callable(context.update)


@pytest.mark.asyncio
@pytest.mark.parametrize("snapshot", [None, {"normalized_context": {"system_prompt": "manifest"}}])
async def test_resolve_agent_runtime_includes_subagents_only_when_requested(
    monkeypatch: pytest.MonkeyPatch, snapshot
) -> None:
    """验证默认仅解析主智能体，显式请求 subagent 时才包含；存在执行快照时跳过重复规范化配置。"""
    calls: list[str] = []

    class FakeAgentRepository:
        """按类型返回子智能体可见定义的仓库替身，并记录查询顺序。"""
        def __init__(self, _db):
            """接收并忽略数据库会话。"""
            pass

        async def get_visible_by_slug(self, *, slug: str, user, kind="main"):
            """按 agent_kind 记录查询；仅 subagent 查询返回预置智能体。"""
            del user
            assert slug == "worker"
            calls.append(kind)
            if kind == "subagent":
                return SimpleNamespace(slug="worker", backend_id="SubAgentBackend", config_json={"context": {}})
            return None

    class FakeConversationRepository:
        """按线程返回预置子智能体会话的仓库替身。"""
        def __init__(self, _db):
            """接收并忽略数据库会话。"""
            pass

        async def get_conversation_by_thread_id(self, thread_id: str):
            """返回绑定线程的预置子智能体会话。"""
            return SimpleNamespace(
                uid="user-1",
                agent_id="worker",
                thread_id=thread_id,
                status="subagent",
                project_id="11111111-1111-4111-8111-111111111111",
            )

    monkeypatch.setattr(svc, "AgentRepository", FakeAgentRepository)
    monkeypatch.setattr(svc, "ConversationRepository", FakeConversationRepository)
    monkeypatch.setattr(svc, "resolve_conversation_workdir_path", _resolve_test_workdir)
    monkeypatch.setattr(svc, "ensure_bound_user_workdir", lambda _uid, _path: None)

    async def normalize(context, **kwargs):
        """有 manifest 快照时重复解析应使回归失败。"""
        assert snapshot is None, "manifest 后不应重复解析随后被丢弃的配置"
        return await _fake_normalize_agent_context_config(context, **kwargs)

    monkeypatch.setattr(svc, "normalize_agent_context_config", normalize)
    monkeypatch.setattr(
        svc.agent_manager,
        "get_agent",
        lambda backend_id: SimpleNamespace(context_schema=None) if backend_id == "SubAgentBackend" else None,
    )

    user = SimpleNamespace(uid="user-1")

    with pytest.raises(ValueError, match="智能体不存在或无权限访问"):
        await svc._resolve_agent_runtime(
            db=object(),
            user=user,
            requested_agent_slug="worker",
            thread_id="child-thread",
            execution_snapshot=snapshot,
        )

    agent_item, backend, agent_config, conversation = await svc._resolve_agent_runtime(
        db=object(),
        user=user,
        requested_agent_slug="worker",
        thread_id="child-thread",
        agent_kind="subagent",
        execution_snapshot=snapshot,
    )

    assert calls == ["main", "subagent"]
    assert agent_item.slug == "worker"
    assert backend.context_schema is None
    assert agent_config == (snapshot["normalized_context"] if snapshot is not None else {})
    assert conversation.thread_id == "child-thread"


class _EmptyModelAuditRepo:
    """返回空模型审计列表的仓库替身。"""
    def __init__(self, _db):
        """接收并忽略数据库会话。"""
        pass

    async def list_for_run(self, _run_id: str):
        """返回空列表。"""
        return []


class _EmptyToolAuditRepo:
    """返回空工具审计列表的仓库替身。"""
    def __init__(self, _db):
        """接收并忽略数据库会话。"""
        pass

    async def list_for_run(self, _run_id: str):
        """返回空列表。"""
        return []


class _FakeConvRepo:
    """内存会话仓库替身：保存按线程新增的消息、工具调用、会话与发布记录。"""
    def __init__(self, _db):
        """初始化消息、工具调用、会话、源消息 ID 与发布记录状态。"""
        self.db = _db
        self.saved_messages: list[dict] = []
        self.tool_calls: list[dict] = []
        self.conversations: dict[str, SimpleNamespace] = {}
        self.source_ids: set[str] = set()
        self.published_message_ids: list[int] = []

    def _conversation(self, thread_id: str) -> SimpleNamespace:
        """按线程获取或创建预置活动会话。"""
        return self.conversations.setdefault(
            thread_id,
            SimpleNamespace(
                id=1,
                uid="user-1",
                agent_id="test-agent",
                thread_id=thread_id,
                status="active",
                extra_metadata={},
            ),
        )

    async def add_message_by_thread_id(
        self,
        *,
        thread_id: str,
        role: str,
        content: str,
        message_type: str = "text",
        extra_metadata: dict | None = None,
        image_content: str | None = None,
        run_id: str | None = None,
        request_id: str | None = None,
        commit: bool = True,
    ):
        """记录按线程新增消息字段并返回带 ID 的消息对象。"""
        self.saved_messages.append(
            {
                "thread_id": thread_id,
                "role": role,
                "content": content,
                "message_type": message_type,
                "extra_metadata": extra_metadata,
                "image_content": image_content,
                "run_id": run_id,
                "request_id": request_id,
                "commit": commit,
            }
        )
        return SimpleNamespace(
            id=1,
            conversation_id=1,
            message_type=message_type,
            extra_metadata=extra_metadata or {},
        )

    async def get_conversation_by_thread_id(self, thread_id: str):
        """返回指定线程的预置会话。"""
        return self._conversation(thread_id)

    async def get_messages_by_thread_id(self, _thread_id: str):
        """返回空历史消息列表。"""
        return []

    async def get_message_source_ids_by_thread_id(self, _thread_id: str):
        """返回已记录的源消息 ID 集合。"""
        return set(self.source_ids)

    async def publish_assistant_output(self, message) -> None:
        """将消息类型设为 text 并记录已发布消息 ID。"""
        message.message_type = "text"
        self.published_message_ids.append(message.id)

    async def add_tool_call(
        self,
        *,
        message_id: int,
        tool_name: str,
        tool_input: dict | None = None,
        status: str = "pending",
        langgraph_tool_call_id: str | None = None,
        commit: bool = True,
    ):
        """记录工具调用字段并返回递增 ID 的工具调用对象。"""
        self.tool_calls.append(
            {
                "message_id": message_id,
                "tool_name": tool_name,
                "tool_input": tool_input,
                "status": status,
                "langgraph_tool_call_id": langgraph_tool_call_id,
                "commit": commit,
            }
        )
        return SimpleNamespace(id=len(self.tool_calls))

    async def create_conversation(self, *, uid: str, agent_id: str, thread_id: str, metadata: dict | None = None):
        """按用户、智能体与线程创建并缓存活动会话。"""
        conversation = SimpleNamespace(
            id=1,
            uid=uid,
            agent_id=agent_id,
            thread_id=thread_id,
            status="active",
            extra_metadata=metadata or {},
        )
        self.conversations[thread_id] = conversation
        return conversation

    async def get_attachments_by_request_id(self, conversation_id: int, request_id: str):
        """返回空附件列表，模拟无请求绑定附件。"""
        return []

    async def bind_attachments_to_request(self, conversation_id: int, request_id: str, file_ids: list[str]):
        """返回空列表，模拟无需绑定的附件。"""
        return []


@pytest.mark.asyncio
async def test_save_messages_from_langgraph_state_handles_dict_tool_call_blocks() -> None:
    """验证字典格式的 assistant tool_call 块被保存为消息内容元数据，同时登记 pending 工具调用。"""
    class FakeGraph:
        """提供预置字典消息状态的假图。"""
        async def aget_state(self, _config):
            """返回包含 assistant tool_call 块的状态。"""
            return SimpleNamespace(
                values={
                    "messages": [
                        {
                            "id": "ai-tool-call",
                            "role": "assistant",
                            "content": [
                                {
                                    "type": "tool_call",
                                    "id": "call-task-1",
                                    "name": "task",
                                    "args": {"description": "write file", "subagent_slug": "worker"},
                                }
                            ],
                        }
                    ]
                }
            )

    conv_repo = _FakeConvRepo(None)

    await svc.save_messages_from_langgraph_state(
        state=await FakeGraph().aget_state({}),
        thread_id="thread-1",
        conv_repo=conv_repo,
        trace_info=None,
    )

    assert conv_repo.saved_messages[0]["content"] == ""
    assert conv_repo.saved_messages[0]["extra_metadata"]["content"][0]["id"] == "call-task-1"
    assert conv_repo.saved_messages[0]["commit"] is True
    assert conv_repo.tool_calls == [
        {
            "message_id": 1,
            "tool_name": "task",
            "tool_input": {"description": "write file", "subagent_slug": "worker"},
            "status": "pending",
            "langgraph_tool_call_id": "call-task-1",
            "commit": True,
        }
    ]


@pytest.mark.asyncio
async def test_save_messages_from_langgraph_state_backfills_run_output_message(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证保存最终状态时回填 Run 的输出消息绑定，并在单次提交中持久化消息与 trace 元数据。"""
    class FakeDB:
        """统计提交次数并支持回滚的会话替身。"""
        def __init__(self):
            """初始化提交次数。"""
            self.commit_count = 0

        async def commit(self):
            """记录一次提交。"""
            self.commit_count += 1

        async def rollback(self):
            """空实现，模拟回滚。"""
            pass

    class FakeGraph:
        """提供预置消息列表状态的假图。"""
        async def aget_state(self, _config):
            """返回包含测试问答消息的状态。"""
            return SimpleNamespace(values={"messages": [HumanMessage(content="question"), AIMessage(content="answer")]})

    fake_db = FakeDB()
    conv_repo = _FakeConvRepo(fake_db)
    captured: dict[str, object] = {}

    class FakeRunRepo:
        """记录输出锁定与绑定参数的 Run 仓库替身。"""
        def __init__(self, db):
            """断言传入数据库会话与用例会话一致。"""
            assert db is fake_db

        async def lock_output_persistence(
            self,
            run_id: str,
            *,
            worker_id: str,
            conversation_thread_id: str,
            request_id: str,
        ):
            """记录锁定时传递的 Run、worker、线程与请求信息并返回锁对象。"""
            captured["locked"] = (run_id, worker_id, conversation_thread_id, request_id)
            return object()

        async def set_output_message(self, run_id: str, message_id: int, *, worker_id: str):
            """记录输出消息绑定参数并返回更新对象。"""
            captured["run_id"] = run_id
            captured["message_id"] = message_id
            captured["worker_id"] = worker_id
            return object()

    monkeypatch.setattr(svc, "AgentRunRepository", FakeRunRepo)
    monkeypatch.setattr(svc, "ModelMessageAuditRepository", _EmptyModelAuditRepo)
    monkeypatch.setattr(svc, "ToolMessageAuditRepository", _EmptyToolAuditRepo)

    await svc.save_messages_from_langgraph_state(
        state=await FakeGraph().aget_state({}),
        thread_id="thread-1",
        conv_repo=conv_repo,
        trace_info={"langfuse_trace_id": "trace-1"},
        run_id="run-1",
        request_id="req-1",
        worker_id="worker-1",
    )

    assert conv_repo.saved_messages[0]["content"] == "answer"
    assert conv_repo.saved_messages[0]["run_id"] == "run-1"
    assert conv_repo.saved_messages[0]["request_id"] == "req-1"
    assert conv_repo.saved_messages[0]["commit"] is False
    assert conv_repo.saved_messages[0]["extra_metadata"]["langfuse_trace_id"] == "trace-1"
    assert captured == {
        "locked": ("run-1", "worker-1", "thread-1", "req-1"),
        "run_id": "run-1",
        "message_id": 1,
        "worker_id": "worker-1",
    }
    assert fake_db.commit_count == 1


@pytest.mark.asyncio
async def test_state_fallback_does_not_rebind_hidden_message_from_previous_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证提供 Run 上下文时，历史隐藏/已存消息不会再次保存，且输出绑定只指向当前最终消息。"""
    class FakeDB:
        """仅提供提交与回滚方法的会话替身。"""
        async def commit(self):
            """空实现，模拟提交。"""
            pass

        async def rollback(self):
            """空实现，模拟回滚。"""
            pass

    class FakeGraph:
        """提供新旧模型消息状态的假图。"""
        async def aget_state(self, _config):
            """返回历史隐藏消息与当前最终消息组成的状态。"""
            return SimpleNamespace(
                values={
                    "messages": [
                        AIMessage(content="old intermediate", id="old-model-audit"),
                        AIMessage(content="current answer", id="current-final"),
                    ]
                }
            )

    captured: dict[str, int] = {}

    class FakeRunRepo:
        """记录输出消息绑定的 Run 仓库替身。"""
        def __init__(self, _db):
            """接收并忽略数据库会话。"""
            pass

        async def lock_output_persistence(self, *_args, **_kwargs):
            """返回输出持久化锁对象。"""
            return object()

        async def set_output_message(self, _run_id, message_id, *, worker_id):
            """按 worker 记录绑定的输出消息 ID。"""
            captured[worker_id] = message_id

    fake_db = FakeDB()
    conv_repo = _FakeConvRepo(fake_db)
    conv_repo.source_ids.add("old-model-audit")
    monkeypatch.setattr(svc, "AgentRunRepository", FakeRunRepo)
    monkeypatch.setattr(svc, "ModelMessageAuditRepository", _EmptyModelAuditRepo)
    monkeypatch.setattr(svc, "ToolMessageAuditRepository", _EmptyToolAuditRepo)

    await svc.save_messages_from_langgraph_state(
        state=await FakeGraph().aget_state({}),
        thread_id="thread-1",
        conv_repo=conv_repo,
        run_id="run-current",
        request_id="request-current",
        worker_id="worker-current",
    )

    assert [message["content"] for message in conv_repo.saved_messages] == ["current answer"]
    assert captured == {"worker-current": 1}


def test_root_tool_audit_event_rejects_unrouted_subagent_namespace() -> None:
    """验证根线程工具审计事件仅接受空命名空间，子智能体命名空间或子线程事件被拒绝。"""
    assert svc._is_root_tool_audit_event(
        {"method": "tools", "namespace": [], "data": {}},
        "root-thread",
    )
    assert not svc._is_root_tool_audit_event(
        {"method": "tools", "namespace": ["child:task"], "data": {}},
        "root-thread",
    )
    assert not svc._is_root_tool_audit_event(
        {
            "method": "tools",
            "namespace": ["child:task"],
            "thread_id": "child-thread",
            "data": {},
        },
        "root-thread",
    )


def test_tool_state_only_enriches_running_error_awaiting_terminal() -> None:
    """验证工具状态对账仅在运行中且等待终态的审计行上补全 error，其他状态或成功结果不触发。"""
    running = SimpleNamespace(execution_status="running", extra_metadata={})
    awaiting_error = SimpleNamespace(
        execution_status="running",
        extra_metadata={"awaiting_run_terminal": True},
    )
    completed = SimpleNamespace(execution_status="completed", extra_metadata={})

    assert not svc._should_reconcile_tool_state(running, {"status": "success"})
    assert not svc._should_reconcile_tool_state(awaiting_error, {"status": "success"})
    assert svc._should_reconcile_tool_state(awaiting_error, {"status": "error"})
    assert not svc._should_reconcile_tool_state(completed, {"status": "success"})
    assert not svc._should_reconcile_tool_state(
        completed,
        {"status": "success", "content": "Tool result too large, saved in the filesystem"},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("interrupt_run", "expected"), [(False, ["current error"]), (True, [])])
async def test_state_reconcile_uses_latest_error_unless_run_is_interrupted(
    monkeypatch: pytest.MonkeyPatch,
    interrupt_run: bool,
    expected: list[str],
) -> None:
    """只用最后一条错误补全审计，中断则保留 pending ToolCall 供恢复。"""

    class FakeDB:
        """记录提交与回滚事件的会话替身。"""
        async def commit(self):
            """空实现，模拟提交。"""
            pass

        async def rollback(self):
            """空实现，模拟回滚。"""
            pass

    class FakeGraph:
        """提供重复 tool_call_id 错误消息状态的假图。"""
        async def aget_state(self, _config):
            """返回两条同 tool_call_id 的 ToolMessage 状态。"""
            return SimpleNamespace(
                values={
                    "messages": [
                        ToolMessage(content="old error", tool_call_id="shared-call", status="error"),
                        ToolMessage(content="current error", tool_call_id="shared-call", status="error"),
                    ]
                }
            )

    class FakeRunRepo:
        """提供输出锁定、终态写入与后代取消方法的 Run 仓库替身。"""
        def __init__(self, _db):
            """接收并忽略数据库会话。"""
            pass

        async def lock_output_persistence(self, *_args, **_kwargs):
            """返回带会话 ID 的输出持久化锁对象。"""
            return SimpleNamespace(conversation_id=1)

        async def set_terminal_status(self, *_args, **_kwargs):
            """返回 interrupted 终态与更新标记。"""
            return SimpleNamespace(status="interrupted"), True

        async def cancel_active_execution_tree_descendants(self, _run):
            """返回空列表，模拟无活动后代。"""
            return []

    class FakeToolAuditRepo:
        """返回预置运行中工具审计记录的仓库替身。"""
        def __init__(self, _db):
            """接收并忽略数据库会话。"""
            pass

        async def list_for_run(self, _run_id):
            """返回等待 Run 终态的运行中工具审计行。"""
            return [
                SimpleNamespace(
                    operation_id="shared-call",
                    execution_status="running",
                    extra_metadata={"awaiting_run_terminal": True},
                )
            ]

    reconciled: list[str] = []

    async def reconcile_tool(_conv_repo, **kwargs):
        """记录从状态对账出的错误工具消息内容。"""
        reconciled.append(kwargs["msg_dict"]["content"])

    fake_db = FakeDB()
    monkeypatch.setattr(svc, "AgentRunRepository", FakeRunRepo)
    monkeypatch.setattr(svc, "ModelMessageAuditRepository", _EmptyModelAuditRepo)
    monkeypatch.setattr(svc, "ToolMessageAuditRepository", FakeToolAuditRepo)
    monkeypatch.setattr(svc, "_reconcile_tool_error_from_state", reconcile_tool)

    await svc.save_messages_from_langgraph_state(
        state=await FakeGraph().aget_state({}),
        thread_id="thread-1",
        conv_repo=_FakeConvRepo(fake_db),
        run_id="run-current",
        request_id="request-current",
        worker_id="worker-current",
        interrupt_run=interrupt_run,
    )

    assert reconciled == expected


@pytest.mark.asyncio
async def test_model_state_reconcile_uses_latest_message_when_operation_id_is_reused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """跨 Run 复用 Model operation_id 时不得投影同线程历史 ToolCall。"""

    audit = SimpleNamespace(
        id=11,
        operation_id="shared-model",
        content="",
        extra_metadata={},
        execution_status="running",
        message_type="model_audit",
    )

    class FakeDB:
        """支持提交、回滚与 flush 的会话替身。"""
        async def commit(self):
            """空实现，模拟提交。"""
            pass

        async def rollback(self):
            """空实现，模拟回滚。"""
            pass

        async def flush(self):
            """空实现，模拟刷新。"""
            pass

    class FakeGraph:
        """提供复用 operation_id 模型消息状态的假图。"""
        async def aget_state(self, _config):
            """返回历史与当前同 ID AIMessage 状态。"""
            return SimpleNamespace(
                values={
                    "messages": [
                        AIMessage(
                            content="historical",
                            id="shared-model",
                            tool_calls=[{"id": "old-call", "name": "search", "args": {}}],
                        ),
                        AIMessage(content="current", id="shared-model"),
                    ]
                }
            )

    class FakeModelAuditRepo:
        """保存当前模型审计记录并支持按 operation_id 查询的仓库替身。"""
        def __init__(self, _db):
            """接收并忽略数据库会话。"""
            pass

        async def list_for_run(self, _run_id):
            """返回当前 Run 的模型审计记录列表。"""
            return [audit]

        async def get(self, *, run_id, operation_id):
            """校验 run_id/operation_id 后返回同一模型审计记录。"""
            assert (run_id, operation_id) == ("run-current", "shared-model")
            return audit

    class FakeRunRepo:
        """提供输出锁定与绑定方法的 Run 仓库替身。"""
        def __init__(self, _db):
            """接收并忽略数据库会话。"""
            pass

        async def lock_output_persistence(self, *_args, **_kwargs):
            """返回输出持久化锁对象。"""
            return object()

        async def set_output_message(self, *_args, **_kwargs):
            """空实现，模拟输出消息绑定。"""
            pass

    conv_repo = _FakeConvRepo(FakeDB())
    monkeypatch.setattr(svc, "AgentRunRepository", FakeRunRepo)
    monkeypatch.setattr(svc, "ModelMessageAuditRepository", FakeModelAuditRepo)
    monkeypatch.setattr(svc, "ToolMessageAuditRepository", _EmptyToolAuditRepo)

    await svc.save_messages_from_langgraph_state(
        state=await FakeGraph().aget_state({}),
        thread_id="thread-1",
        conv_repo=conv_repo,
        run_id="run-current",
        request_id="request-current",
        worker_id="worker-current",
    )

    assert audit.content == "current"
    assert audit.extra_metadata["tool_calls"] == []
    assert conv_repo.tool_calls == []


@pytest.mark.asyncio
async def test_completed_run_rejects_unmatched_final_state_message(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证完成 Run 的最终 State 消息若无法匹配当前 Run 审计行则抛出 ValueError，防止错误绑定输出。"""
    audit_message = SimpleNamespace(
        id=9,
        operation_id="known-intermediate",
        content="",
        extra_metadata={},
        execution_status="completed",
        message_type="model_audit",
        conversation_id=1,
    )

    class FakeDB:
        """支持提交、回滚与 flush 的空会话替身。"""
        async def commit(self):
            """空实现，模拟提交。"""
            pass

        async def rollback(self):
            """空实现，模拟回滚。"""
            pass

        async def flush(self):
            """空实现，模拟刷新。"""
            pass

    class FakeGraph:
        """提供已知与未知最终消息状态的假图。"""
        async def aget_state(self, _config):
            """返回已知模型消息与未匹配最终消息状态。"""
            return SimpleNamespace(
                values={
                    "messages": [
                        AIMessage(content="known", id="known-intermediate"),
                        AIMessage(content="unmatched final", id="missing-final"),
                    ]
                }
            )

    class FakeAuditRepo:
        """按 operation_id 查询预置模型审计记录的仓库替身。"""
        def __init__(self, _db):
            """接收并忽略数据库会话。"""
            pass

        async def list_for_run(self, _run_id):
            """返回当前 Run 的已知模型审计记录。"""
            return [audit_message]

        async def get(self, *, run_id, operation_id):
            """仅对已知中间消息返回审计记录，其余返回 None。"""
            assert run_id == "run-1"
            return audit_message if operation_id == "known-intermediate" else None

    class FakeRunRepo:
        """提供输出持久化锁方法的 Run 仓库替身。"""
        def __init__(self, _db):
            """接收并忽略数据库会话。"""
            pass

        async def lock_output_persistence(self, *_args, **_kwargs):
            """返回输出持久化锁对象。"""
            return object()

    fake_db = FakeDB()
    monkeypatch.setattr(svc, "AgentRunRepository", FakeRunRepo)
    monkeypatch.setattr(svc, "ModelMessageAuditRepository", FakeAuditRepo)
    monkeypatch.setattr(svc, "ToolMessageAuditRepository", _EmptyToolAuditRepo)

    with pytest.raises(ValueError, match="最终 State AIMessage"):
        await svc.save_messages_from_langgraph_state(
            state=await FakeGraph().aget_state({}),
            thread_id="thread-1",
            conv_repo=_FakeConvRepo(fake_db),
            run_id="run-1",
            request_id="request-1",
            worker_id="worker-1",
            complete_run=True,
        )


@pytest.mark.asyncio
async def test_interrupted_run_does_not_bind_older_reconciled_model_audit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """State 最后一条 AIMessage 未证明时不得绑定更早审计行。"""
    older_audit = SimpleNamespace(
        id=9,
        operation_id="known-older",
        content="",
        extra_metadata={},
        execution_status="completed",
        message_type="model_audit",
        conversation_id=1,
    )

    class FakeDB:
        """支持提交、回滚与 flush 的空会话替身。"""
        async def commit(self):
            """空实现，模拟提交。"""
            pass

        async def rollback(self):
            """空实现，模拟回滚。"""
            pass

        async def flush(self):
            """空实现，模拟刷新。"""
            pass

    class FakeGraph:
        """提供较早与未匹配中断消息状态的假图。"""
        async def aget_state(self, _config):
            """返回较早模型消息与未匹配中断消息状态。"""
            return SimpleNamespace(
                values={
                    "messages": [
                        AIMessage(content="older", id="known-older"),
                        AIMessage(content="unmatched interrupt", id="missing-current"),
                    ]
                }
            )

    class FakeAuditRepo:
        """按 operation_id 查询较早模型审计记录的仓库替身。"""
        def __init__(self, _db):
            """接收并忽略数据库会话。"""
            pass

        async def list_for_run(self, _run_id):
            """返回较早模型审计记录列表。"""
            return [older_audit]

        async def get(self, *, run_id, operation_id):
            """仅对已知较早消息返回审计记录，其余返回 None。"""
            assert run_id == "run-1"
            return older_audit if operation_id == "known-older" else None

    output_ids: list[int] = []

    class FakeRunRepo:
        """记录输出绑定并支持中断终态与后代取消的 Run 仓库替身。"""
        def __init__(self, _db):
            """接收并忽略数据库会话。"""
            pass

        async def lock_output_persistence(self, *_args, **_kwargs):
            """返回输出持久化锁对象。"""
            return object()

        async def set_output_message(self, _run_id, message_id, *, worker_id):
            """记录绑定的输出消息 ID。"""
            output_ids.append(message_id)

        async def set_terminal_status(self, *_args, **_kwargs):
            """返回 interrupted 终态与更新标记。"""
            return SimpleNamespace(status="interrupted"), True

        async def cancel_active_execution_tree_descendants(self, _run):
            """返回空列表，模拟无活动后代。"""
            return []

    fake_db = FakeDB()
    conv_repo = _FakeConvRepo(fake_db)
    monkeypatch.setattr(svc, "AgentRunRepository", FakeRunRepo)
    monkeypatch.setattr(svc, "ModelMessageAuditRepository", FakeAuditRepo)
    monkeypatch.setattr(svc, "ToolMessageAuditRepository", _EmptyToolAuditRepo)

    committed = await svc.save_messages_from_langgraph_state(
        state=await FakeGraph().aget_state({}),
        thread_id="thread-1",
        conv_repo=conv_repo,
        run_id="run-1",
        request_id="request-1",
        worker_id="worker-1",
        interrupt_run=True,
    )

    assert committed is True
    assert output_ids == []
    assert conv_repo.published_message_ids == []


@pytest.mark.asyncio
async def test_tool_call_interrupt_ignores_historical_same_id_tool_message(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证中断时工具调用审计对账忽略历史同 ID ToolMessage，仅按当前模型消息保留 pending 工具调用。"""
    audit_message = SimpleNamespace(
        id=12,
        operation_id="tool-model",
        content="",
        extra_metadata={},
        execution_status="completed",
        message_type="model_audit",
        conversation_id=1,
    )

    class FakeDB:
        """支持提交、回滚与 flush 的空会话替身。"""
        async def commit(self):
            """空实现，模拟提交。"""
            pass

        async def rollback(self):
            """空实现，模拟回滚。"""
            pass

        async def flush(self):
            """空实现，模拟刷新。"""
            pass

    class FakeGraph:
        """提供历史工具消息与当前待执行工具调用状态的假图。"""
        async def aget_state(self, _config):
            """返回历史 ToolMessage 与当前 AIMessage tool_call 状态。"""
            return SimpleNamespace(
                values={
                    "messages": [
                        ToolMessage(content="historical output", tool_call_id="call-1"),
                        AIMessage(
                            content="",
                            id="tool-model",
                            tool_calls=[{"id": "call-1", "name": "search", "args": {}}],
                        ),
                    ]
                }
            )

    class FakeAuditRepo:
        """始终返回预置已完成模型审计记录的仓库替身。"""
        def __init__(self, _db):
            """接收并忽略数据库会话。"""
            pass

        async def list_for_run(self, _run_id):
            """返回预置模型审计记录列表。"""
            return [audit_message]

        async def get(self, *, run_id, operation_id):
            """按 operation_id 返回同一模型审计记录。"""
            return audit_message

    output_ids: list[int] = []

    class FakeRunRepo:
        """记录输出绑定并支持中断终态与后代取消的 Run 仓库替身。"""
        def __init__(self, _db):
            """接收并忽略数据库会话。"""
            pass

        async def lock_output_persistence(self, *_args, **_kwargs):
            """返回输出持久化锁对象。"""
            return object()

        async def set_output_message(self, _run_id, message_id, *, worker_id):
            """记录绑定的输出消息 ID。"""
            output_ids.append(message_id)

        async def set_terminal_status(self, *_args, **_kwargs):
            """返回 interrupted 终态与更新标记。"""
            return SimpleNamespace(status="interrupted"), True

        async def cancel_active_execution_tree_descendants(self, _run):
            """返回空列表，模拟无活动后代。"""
            return []

    fake_db = FakeDB()
    conv_repo = _FakeConvRepo(fake_db)
    monkeypatch.setattr(svc, "AgentRunRepository", FakeRunRepo)
    monkeypatch.setattr(svc, "ModelMessageAuditRepository", FakeAuditRepo)
    monkeypatch.setattr(svc, "ToolMessageAuditRepository", _EmptyToolAuditRepo)

    committed = await svc.save_messages_from_langgraph_state(
        state=await FakeGraph().aget_state({}),
        thread_id="thread-1",
        conv_repo=conv_repo,
        run_id="run-1",
        request_id="request-1",
        worker_id="worker-1",
        interrupt_run=True,
    )

    assert committed is True
    assert output_ids == [audit_message.id]
    assert audit_message.message_type == "model_audit"
    assert audit_message.extra_metadata["state_reconciled"] is True
    assert conv_repo.published_message_ids == []


@pytest.mark.asyncio
async def test_interrupt_persists_message_and_terminal_status_in_one_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证中断流程按锁定、写消息、写终态、取消后代、提交顺序在单次提交中持久化。"""
    events: list[tuple] = []

    class FakeDB:
        """记录提交与回滚事件的会话替身。"""
        async def commit(self):
            """记录一次提交事件。"""
            events.append(("commit",))

        async def rollback(self):
            """记录一次回滚事件。"""
            events.append(("rollback",))

    class FakeGraph:
        """提供等待中断消息状态的假图。"""
        async def aget_state(self, _config):
            """返回包含等待消息的状态。"""
            return SimpleNamespace(values={"messages": [AIMessage(content="waiting")]})

    class FakeRunRepo:
        """按顺序记录锁定、消息、终态与后代取消事件的 Run 仓库替身。"""
        def __init__(self, _db):
            """接收并忽略数据库会话。"""
            pass

        async def lock_output_persistence(self, *_args, **_kwargs):
            """记录锁定事件并返回锁对象。"""
            events.append(("lock",))
            return object()

        async def set_output_message(self, run_id, message_id, *, worker_id):
            """记录输出消息绑定事件。"""
            events.append(("message", run_id, message_id, worker_id))

        async def set_terminal_status(self, run_id, **kwargs):
            """记录终态写入事件并返回 interrupted 终态。"""
            events.append(("terminal", run_id, kwargs))
            return SimpleNamespace(status="interrupted"), True

        async def cancel_active_execution_tree_descendants(self, _run):
            """记录后代取消事件并返回空列表。"""
            events.append(("descendants",))
            return []

    fake_db = FakeDB()
    monkeypatch.setattr(svc, "AgentRunRepository", FakeRunRepo)
    monkeypatch.setattr(svc, "ModelMessageAuditRepository", _EmptyModelAuditRepo)
    monkeypatch.setattr(svc, "ToolMessageAuditRepository", _EmptyToolAuditRepo)

    terminal_committed = await svc.save_messages_from_langgraph_state(
        state=await FakeGraph().aget_state({}),
        thread_id="thread-1",
        conv_repo=_FakeConvRepo(fake_db),
        run_id="run-1",
        request_id="request-1",
        worker_id="worker-1",
        interrupt_run=True,
        interrupt_error_type="ask_user_question_required",
        interrupt_error_message="请选择",
    )

    assert terminal_committed is True
    assert [event[0] for event in events] == ["lock", "message", "terminal", "descendants", "commit"]
    assert events[-3][2] == {
        "status": "interrupted",
        "error_type": "ask_user_question_required",
        "error_message": "请选择",
        "token_usage": {"available": False},
        "worker_id": "worker-1",
    }


@pytest.mark.asyncio
async def test_build_agent_input_context_excludes_memory_from_shared_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """验证共享上下文的 system_prompt 合并 AGENTS.md 与 USER.md，但排除长期记忆 MEMORY.md。"""
    monkeypatch.setenv("COPIACLAW_USER_DATA_DIR", str(tmp_path / "threads"))
    workspace_paths.ensure_user_workspace("user-1")
    agents_dir = tmp_path / "threads" / "shared" / "user-1" / "workspace" / "agents"
    (agents_dir / "AGENTS.md").write_text("行为约束", encoding="utf-8")
    (agents_dir / "USER.md").write_text("用户信息", encoding="utf-8")
    (agents_dir / "MEMORY.md").write_text("长期记忆", encoding="utf-8")

    context = await agent_context.build_agent_input_context({}, thread_id="thread-1", uid="user-1")

    assert context["system_prompt"] == (
        "用户工作区 agents/AGENTS.md 内容：\n行为约束\n\n用户工作区 agents/USER.md 内容：\n用户信息"
    )
    assert "长期记忆" not in context["system_prompt"]


@pytest.mark.asyncio
async def test_build_agent_input_context_merges_workspace_agent_context(monkeypatch: pytest.MonkeyPatch):
    """验证工作区智能体上下文追加到原始系统提示词后，同时保留其他上下文字段。"""
    def fake_agent_context(_uid: str) -> str:
        """返回固定工作区 AGENTS/USER 上下文字符串。"""
        return (
            "用户工作区 agents/AGENTS.md 内容：\n回答前先读取 AGENTS.md\n\n"
            "用户工作区 agents/USER.md 内容：\n用户偏好中文"
        )

    monkeypatch.setattr(agent_context, "_load_workspace_agent_context", fake_agent_context)

    context = await agent_context.build_agent_input_context(
        {"system_prompt": "原始系统提示词", "temperature": 0.1},
        thread_id="thread-1",
        uid="user-1",
    )

    assert context["system_prompt"] == (
        "原始系统提示词\n\n"
        "用户工作区 agents/AGENTS.md 内容：\n回答前先读取 AGENTS.md\n\n"
        "用户工作区 agents/USER.md 内容：\n用户偏好中文"
    )
    assert context["temperature"] == 0.1
    assert context["thread_id"] == "thread-1"
    assert context["uid"] == "user-1"


@pytest.mark.asyncio
async def test_manifest_snapshot_prompt_keeps_workspace_agent_context(monkeypatch: pytest.MonkeyPatch):
    """验证清单快照提示词路径仍通过工作区智能体上下文加载并追加 AGENTS.md 内容。"""
    async def fake_to_thread(func, *args):
        """替代线程执行，直接返回工作区上下文标记文本。"""
        del func, args
        return "用户工作区 agents/AGENTS.md 内容：\nWORKSPACE-MARKER"

    monkeypatch.setattr(agent_context.asyncio, "to_thread", fake_to_thread)
    config = {"system_prompt": "MANIFEST-CONFIG"}

    context = await agent_context.build_agent_input_context(config, thread_id="thread-1", uid="user-1")

    assert context["system_prompt"] == "MANIFEST-CONFIG\n\n用户工作区 agents/AGENTS.md 内容：\nWORKSPACE-MARKER"
    assert context["thread_id"] == "thread-1"
    assert context["uid"] == "user-1"


@pytest.mark.asyncio
async def test_get_agent_state_view_rejects_async_subagent_without_child_conversation(
    monkeypatch: pytest.MonkeyPatch,
):
    """验证异步子智能体缺少对应子会话时返回 404，且不按父 Run 直接读取状态。"""
    child_thread_id = "missing-child-conversation"

    class ConvRepo:
        """按线程返回不存在会话的仓库替身。"""
        def __init__(self, _db):
            """接收并忽略数据库会话。"""
            pass

        async def get_conversation_by_thread_id(self, thread_id: str):
            """总是返回 None，模拟缺失子会话。"""
            del thread_id
            return None

    class RunRepo:
        """按线程返回预置子智能体 Run 的仓库替身。"""
        def __init__(self, _db):
            """接收并忽略数据库会话。"""
            pass

        async def get_latest_subagent_run_by_thread_for_user(self, thread_id: str, uid: str):
            """校验线程与用户后返回预置运行中子智能体 Run。"""
            assert thread_id == child_thread_id
            assert uid == "user-1"
            return SimpleNamespace(
                id="child-run",
                conversation_thread_id=child_thread_id,
                agent_slug="worker",
                status="running",
                created_by_run_id="parent-run",
                subagent_thread_relation_id=77,
                input_payload={"runtime": {"tool_call_id": "tool-1"}},
            )

        async def get_run_for_user(self, run_id: str, uid: str):
            """若被调用则断言失败，证明异步子智能体状态必须经由子会话关系加载。"""
            del run_id, uid
            raise AssertionError("async subagent state must be loaded through child conversation relation")

    monkeypatch.setattr(svc, "ConversationRepository", ConvRepo)
    monkeypatch.setattr(svc, "resolve_conversation_workdir_path", _resolve_test_workdir)
    monkeypatch.setattr(svc, "AgentRunRepository", RunRepo)

    with pytest.raises(HTTPException) as exc:
        await svc.get_agent_state_view(
            thread_id=child_thread_id,
            current_user=SimpleNamespace(uid="user-1"),
            db=object(),
            include_messages=True,
        )

    assert exc.value.status_code == 404


@pytest.mark.asyncio
async def test_get_agent_state_view_returns_interrupted_checkpoint_payload(monkeypatch: pytest.MonkeyPatch):
    """验证线程状态视图从 checkpoint 中断解析出人工审批载荷，并使用会话绑定模型与工作目录读取状态。"""
    thread_id = "thread-1"

    class ConvRepo:
        """按线程返回预置会话的仓库替身。"""
        def __init__(self, _db):
            """接收并忽略数据库会话。"""
            pass

        async def get_conversation_by_thread_id(self, requested_thread_id: str):
            """校验请求线程后返回带会话模型规格的会话。"""
            assert requested_thread_id == thread_id
            return SimpleNamespace(
                id=20,
                uid="user-1",
                agent_id="main",
                status="active",
                project_id="11111111-1111-4111-8111-111111111111",
                extra_metadata={"model_spec": "provider:conversation-model"},
            )

    class AgentRepo:
        """按 slug 返回预置主智能体的仓库替身。"""
        def __init__(self, _db):
            """接收并忽略数据库会话。"""
            pass

        async def get_by_slug(self, slug: str):
            """校验 slug 后返回 ChatBot 智能体配置。"""
            assert slug == "main"
            return SimpleNamespace(backend_id="ChatBot", config_json={"context": {}})

    class ThreadRepo:
        """查询子智能体线程关系并返回空结果的仓库替身。"""
        def __init__(self, _db):
            """接收并忽略数据库会话。"""
            pass

        async def get_by_child_conversation_for_user(self, conversation_id: int, uid: str):
            """校验会话与用户后返回 None。"""
            assert conversation_id == 20
            assert uid == "user-1"
            return None

    class RunRepo:
        """返回预置中断 Run 的仓库替身。"""
        def __init__(self, _db):
            """接收并忽略数据库会话。"""
            pass

        async def get_latest_run_by_thread_for_user(self, requested_thread_id: str, uid: str):
            """校验线程与用户后返回含过期模型规格的中断 Run。"""
            assert requested_thread_id == thread_id
            assert uid == "user-1"
            return SimpleNamespace(
                id="run-1",
                status="interrupted",
                input_payload={"model_spec": "provider:stale-run-model"},
            )

    class Context:
        """初始化线程与用户标识的上下文替身。"""
        def __init__(self, *, thread_id="", uid=""):
            """保存线程与用户标识。"""
            self.thread_id = thread_id
            self.uid = uid

        def update(self, data: dict):
            """按字段更新上下文属性。"""
            for key, value in data.items():
                setattr(self, key, value)

    class Agent:
        """返回测试图的智能体替身。"""
        context_schema = Context

        async def get_graph(self, *, context):
            """校验上下文线程标识后返回图对象。"""
            assert context.thread_id == thread_id
            return SimpleNamespace(
                aget_state=lambda _config: None,
            )

    checkpoint_state = SimpleNamespace(
        values={},
        tasks=[
            SimpleNamespace(
                interrupts=[
                    SimpleNamespace(
                        value={
                            "action_requests": [{"name": "execute", "args": {"command": "pytest -q"}}],
                            "review_configs": [{"action_name": "execute", "allowed_decisions": ["approve", "reject"]}],
                        }
                    )
                ]
            )
        ],
    )

    async def read_checkpoint_state(*_args, context, **_kwargs):
        """校验上下文模型与工作目录后返回预置中断 checkpoint 状态。"""
        assert context.runtime_scope_id == thread_id
        assert context.model == "provider:conversation-model"
        assert context.workdir_relative_path == "projects/11111111-1111-4111-8111-111111111111"
        assert context.workdir_path == "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111"
        return checkpoint_state

    monkeypatch.setattr(svc, "ConversationRepository", ConvRepo)
    monkeypatch.setattr(svc, "resolve_conversation_workdir_path", _resolve_test_workdir)
    monkeypatch.setattr(svc, "AgentRepository", AgentRepo)
    monkeypatch.setattr(svc, "SubagentThreadRepository", ThreadRepo)
    monkeypatch.setattr(svc, "AgentRunRepository", RunRepo)
    monkeypatch.setattr(svc, "normalize_agent_context_config", _fake_normalize_agent_context_config)
    monkeypatch.setattr(svc, "_read_checkpoint_state", read_checkpoint_state)
    monkeypatch.setattr(svc.agent_manager, "get_agent", lambda backend_id: Agent())

    result = await svc.get_agent_state_view(
        thread_id=thread_id,
        current_user=SimpleNamespace(uid="user-1"),
        db=object(),
    )

    assert result["interrupt"]["status"] == "human_approval_required"
    assert result["interrupt"]["run_id"] == "run-1"
    assert result["interrupt"]["approval"]["action_requests"][0]["name"] == "execute"


@pytest.mark.asyncio
async def test_get_agent_state_view_rejects_conversation_without_workdir(monkeypatch: pytest.MonkeyPatch):
    """验证会话绑定的项目工作目录缺失时直接传播错误，不读取 checkpoint。"""
    class ConvRepo:
        """按线程返回缺少项目引用的会话的仓库替身。"""
        def __init__(self, _db):
            """接收并忽略数据库会话。"""
            pass

        async def get_conversation_by_thread_id(self, thread_id: str):
            """校验线程后返回带缺失项目 ID 的活动会话。"""
            assert thread_id == "thread-1"
            return SimpleNamespace(
                id=20,
                uid="user-1",
                agent_id="main",
                status="active",
                project_id="missing-project",
            )

    class AgentRepo:
        """按 slug 返回预置主智能体的仓库替身。"""
        def __init__(self, _db):
            """接收并忽略数据库会话。"""
            pass

        async def get_by_slug(self, slug: str):
            """校验 slug 后返回 ChatBot 智能体配置。"""
            assert slug == "main"
            return SimpleNamespace(backend_id="ChatBot", config_json={"context": {}})

    class RunRepo:
        """返回空最新 Run 的仓库替身。"""
        def __init__(self, _db):
            """接收并忽略数据库会话。"""
            pass

        async def get_latest_run_by_thread_for_user(self, thread_id: str, uid: str):
            """校验线程与用户后返回 None。"""
            assert thread_id == "thread-1"
            assert uid == "user-1"
            return None

    class Context:
        """初始化线程与用户标识的上下文替身。"""
        def __init__(self, *, thread_id="", uid=""):
            """保存线程与用户标识。"""
            self.thread_id = thread_id
            self.uid = uid

        def update(self, data: dict):
            """按字段更新上下文属性。"""
            for key, value in data.items():
                setattr(self, key, value)

    class Agent:
        """仅持有测试上下文 schema 的智能体替身。"""
        context_schema = Context

    async def unexpected_checkpoint_read(*_args, **_kwargs):
        """若被调用则断言失败，证明缺少 Workdir 时提前中止。"""
        raise AssertionError("缺少 Workdir 时不得读取 checkpoint")

    async def missing_workdir(**_kwargs):
        """模拟会话绑定 Project 缺失并抛出运行时错误。"""
        raise RuntimeError("Conversation 绑定的 Project 不存在")

    monkeypatch.setattr(svc, "ConversationRepository", ConvRepo)
    monkeypatch.setattr(svc, "resolve_conversation_workdir_path", missing_workdir)
    monkeypatch.setattr(svc, "AgentRepository", AgentRepo)
    monkeypatch.setattr(svc, "AgentRunRepository", RunRepo)
    monkeypatch.setattr(svc, "normalize_agent_context_config", _fake_normalize_agent_context_config)
    monkeypatch.setattr(svc, "_read_checkpoint_state", unexpected_checkpoint_read)
    monkeypatch.setattr(svc.agent_manager, "get_agent", lambda backend_id: Agent())

    with pytest.raises(RuntimeError, match="Project 不存在"):
        await svc.get_agent_state_view(
            thread_id="thread-1",
            current_user=SimpleNamespace(uid="user-1"),
            db=object(),
        )


@pytest.mark.asyncio
async def test_get_agent_state_view_includes_subagent_thread_relation(monkeypatch: pytest.MonkeyPatch):
    """验证子智能体线程状态视图返回父子线程关系、子 Run 信息、checkpoint artifact 与消息列表。"""
    child_thread_id = "child-thread"

    class ConvRepo:
        """按线程或 ID 返回预置父子会话的仓库替身。"""
        def __init__(self, _db):
            """接收并忽略数据库会话。"""
            pass

        async def get_conversation_by_thread_id(self, thread_id: str):
            """对子线程返回子智能体会话，其余返回 None。"""
            if thread_id == child_thread_id:
                return SimpleNamespace(
                    id=20,
                    uid="user-1",
                    agent_id="worker",
                    status="subagent",
                    project_id="11111111-1111-4111-8111-111111111111",
                )
            return None

        async def get_conversation_by_id(self, conversation_id: int):
            """校验父会话 ID 后返回父会话记录。"""
            assert conversation_id == 11
            return SimpleNamespace(id=11, thread_id="parent-thread", uid="user-1", status="active")

    class AgentRepo:
        """按 slug 返回预置子智能体的仓库替身。"""
        def __init__(self, _db):
            """接收并忽略数据库会话。"""
            pass

        async def get_by_slug(self, slug: str):
            """校验 slug 后返回 SubAgentBackend 智能体配置。"""
            assert slug == "worker"
            return SimpleNamespace(
                backend_id="SubAgentBackend",
                config_json={"context": {}},
            )

    class ThreadRepo:
        """返回预置子智能体线程关系记录的仓库替身。"""
        def __init__(self, _db):
            """接收并忽略数据库会话。"""
            pass

        async def get_by_child_conversation_for_user(self, child_conversation_id: int, uid: str):
            """校验子会话与用户后返回线程关系记录。"""
            assert child_conversation_id == 20
            assert uid == "user-1"
            return SimpleNamespace(
                id=77,
                parent_conversation_id=11,
                child_conversation_id=20,
                child_thread_id=child_thread_id,
                subagent_slug="worker",
                to_dict=lambda: {
                    "id": 77,
                    "parent_conversation_id": 11,
                    "child_conversation_id": 20,
                    "child_thread_id": child_thread_id,
                    "subagent_slug": "worker",
                },
            )

    class RunRepo:
        """返回预置父子 Run 记录的仓库替身。"""
        def __init__(self, _db):
            """接收并忽略数据库会话。"""
            pass

        async def get_latest_run_by_thread_for_user(self, thread_id: str, uid: str):
            """校验线程与用户后返回带运行时 scope 与模型规格的父 Run。"""
            assert thread_id == child_thread_id
            assert uid == "user-1"
            return SimpleNamespace(
                status="running",
                runtime_scope_id="parent-thread",
                input_payload={"model_spec": "provider:run-model"},
            )

        async def get_latest_subagent_run_by_thread_for_user(self, thread_id: str, uid: str):
            """校验线程与用户后返回预置子智能体 Run。"""
            assert thread_id == child_thread_id
            assert uid == "user-1"
            return SimpleNamespace(
                id="child-run",
                conversation_thread_id=child_thread_id,
                agent_slug="worker",
                uid="user-1",
                status="running",
                created_by_run_id="parent-run",
                subagent_thread_relation_id=77,
                input_payload={
                    "runtime": {
                        "tool_call_id": "tool-1",
                        "subagent_name": "Worker",
                        "description": "do work",
                    },
                },
                error_message=None,
                created_at=None,
                finished_at=None,
                to_dict=lambda: {"created_at": "2026-06-21T01:00:00Z", "finished_at": None},
            )

    class Graph:
        """校验线程配置并返回预置消息与 artifact 状态的图。"""
        async def aget_state(self, config):
            """校验线程标识后返回含消息与 artifact 的状态。"""
            assert config["configurable"]["thread_id"] == child_thread_id
            return SimpleNamespace(
                values={
                    "messages": [HumanMessage(content="do work"), AIMessage(content="working")],
                    "artifacts": ["out.txt"],
                }
            )

    class Context:
        """保存线程、用户与模型上下文的替身。"""
        def __init__(self, *, thread_id="", uid=""):
            """初始化上下文字段。"""
            self.thread_id = thread_id
            self.uid = uid
            self.model = ""

        def update(self, data: dict):
            """按字段更新上下文属性。"""
            for key, value in data.items():
                setattr(self, key, value)

    class Agent:
        """校验上下文并返回图对象的测试智能体。"""
        context_schema = Context

        async def get_graph(self, *, context):
            """校验子线程、用户、模型、父 scope 与工作目录后返回图。"""
            assert context.thread_id == child_thread_id
            assert context.uid == "user-1"
            assert context.model == "provider:run-model"
            assert context.runtime_scope_id == "parent-thread"
            assert context.workdir_relative_path == "projects/11111111-1111-4111-8111-111111111111"
            assert context.workdir_path == "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111"
            return Graph()

    monkeypatch.setattr(svc, "ConversationRepository", ConvRepo)
    monkeypatch.setattr(svc, "resolve_conversation_workdir_path", _resolve_test_workdir)
    monkeypatch.setattr(svc, "AgentRepository", AgentRepo)
    monkeypatch.setattr(svc, "SubagentThreadRepository", ThreadRepo)
    monkeypatch.setattr(svc, "AgentRunRepository", RunRepo)
    monkeypatch.setattr(svc, "normalize_agent_context_config", _fake_normalize_agent_context_config)
    monkeypatch.setattr(svc.agent_manager, "get_agent", lambda backend_id: Agent())

    result = await svc.get_agent_state_view(
        thread_id=child_thread_id,
        current_user=SimpleNamespace(uid="user-1"),
        db=object(),
        include_messages=True,
    )

    assert result["parent_thread_id"] == "parent-thread"
    assert result["subagent_thread"]["id"] == 77
    assert result["subagent_run"]["run_id"] == "child-run"
    assert result["agent_state"]["artifacts"] == ["out.txt"]
    assert [message["type"] for message in result["messages"]] == ["human", "ai"]


@pytest.mark.asyncio
async def test_get_agent_state_view_reports_malformed_subagent_run_as_server_error(
    monkeypatch: pytest.MonkeyPatch,
):
    """验证子智能体 Run 记录格式异常时返回 500 与明确错误信息。"""
    child_thread_id = "child-thread"

    class ConvRepo:
        """按线程或 ID 返回预置父子会话的仓库替身。"""
        def __init__(self, _db):
            """接收并忽略数据库会话。"""
            pass

        async def get_conversation_by_thread_id(self, thread_id: str):
            """校验线程后返回子智能体会话。"""
            assert thread_id == child_thread_id
            return SimpleNamespace(
                id=20,
                uid="user-1",
                agent_id="worker",
                status="subagent",
                project_id="11111111-1111-4111-8111-111111111111",
            )

        async def get_conversation_by_id(self, conversation_id: int):
            """校验父会话 ID 后返回父会话记录。"""
            assert conversation_id == 11
            return SimpleNamespace(id=11, thread_id="parent-thread", uid="user-1", status="active")

    class AgentRepo:
        """按 slug 返回预置子智能体的仓库替身。"""
        def __init__(self, _db):
            """接收并忽略数据库会话。"""
            pass

        async def get_by_slug(self, slug: str):
            """校验 slug 后返回 SubAgentBackend 智能体配置。"""
            assert slug == "worker"
            return SimpleNamespace(backend_id="SubAgentBackend", config_json={"context": {}})

    class ThreadRepo:
        """返回预置线程关系记录的仓库替身。"""
        def __init__(self, _db):
            """接收并忽略数据库会话。"""
            pass

        async def get_by_child_conversation_for_user(self, child_conversation_id: int, uid: str):
            """校验子会话与用户后返回最小线程关系记录。"""
            assert child_conversation_id == 20
            assert uid == "user-1"
            return SimpleNamespace(
                id=77,
                parent_conversation_id=11,
                to_dict=lambda: {"id": 77},
            )

    class RunRepo:
        """返回子 Run 记录的仓库替身。"""
        def __init__(self, _db):
            """接收并忽略数据库会话。"""
            pass

        async def get_latest_run_by_thread_for_user(self, thread_id: str, uid: str):
            """校验线程与用户后返回 None。"""
            assert thread_id == child_thread_id
            assert uid == "user-1"
            return None

        async def get_latest_subagent_run_by_thread_for_user(self, thread_id: str, uid: str):
            """校验线程与用户后返回格式不完整的子智能体 Run。"""
            assert thread_id == child_thread_id
            assert uid == "user-1"
            return SimpleNamespace(
                id="child-run",
                conversation_thread_id=child_thread_id,
                agent_slug="worker",
                status="running",
                input_payload={"runtime": {}},
            )

    class Graph:
        """提供空状态的测试图。"""
        async def aget_state(self, _config):
            """返回空 state 值。"""
            return SimpleNamespace(values={})

    class Context:
        """保存线程与用户标识的上下文替身。"""
        def __init__(self, *, thread_id="", uid=""):
            """保存上下文标识。"""
            self.thread_id = thread_id
            self.uid = uid

        def update(self, data: dict):
            """按字段更新上下文属性。"""
            for key, value in data.items():
                setattr(self, key, value)

    class Agent:
        """返回空状态测试图的智能体替身。"""
        context_schema = Context

        async def get_graph(self, *, context):
            """校验上下文后返回测试图。"""
            assert context.thread_id == child_thread_id
            assert context.uid == "user-1"
            return Graph()

    monkeypatch.setattr(svc, "ConversationRepository", ConvRepo)
    monkeypatch.setattr(svc, "resolve_conversation_workdir_path", _resolve_test_workdir)
    monkeypatch.setattr(svc, "AgentRepository", AgentRepo)
    monkeypatch.setattr(svc, "SubagentThreadRepository", ThreadRepo)
    monkeypatch.setattr(svc, "AgentRunRepository", RunRepo)
    monkeypatch.setattr(svc, "normalize_agent_context_config", _fake_normalize_agent_context_config)
    monkeypatch.setattr(svc.agent_manager, "get_agent", lambda _backend_id: Agent())

    with pytest.raises(HTTPException) as exc:
        await svc.get_agent_state_view(
            thread_id=child_thread_id,
            current_user=SimpleNamespace(uid="user-1"),
            db=object(),
        )

    assert exc.value.status_code == 500
    assert exc.value.detail == "子智能体运行记录格式异常"


@pytest.mark.asyncio
async def test_build_agent_input_context_keeps_prompt_when_workspace_agent_context_empty(
    monkeypatch: pytest.MonkeyPatch,
):
    """验证工作区智能体上下文为空时保留原始系统提示词不变。"""
    monkeypatch.setattr(agent_context, "_load_workspace_agent_context", _empty_agent_context)

    context = await agent_context.build_agent_input_context(
        {"system_prompt": "原始系统提示词"},
        thread_id="thread-1",
        uid="user-1",
    )

    assert context["system_prompt"] == "原始系统提示词"
