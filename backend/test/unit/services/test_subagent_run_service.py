"""Subagent Run 服务单元测试：覆盖子线程关系创建/续接、父子运行归属校验、busy 冲突与持久化结构。"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import HTTPException

import copiaclaw.services.agent_run_service as agent_run_service
import copiaclaw.services.subagent_run_service as service_module
from copiaclaw.services.input_message_service import build_chat_input_message
from copiaclaw.services.subagent_run_service import SubagentRunBusy, SubagentRunService
from copiaclaw.utils.hash_utils import subagent_child_thread_id


def make_child_thread_id(parent_thread_id: str, agent_slug: str, tool_call_id: str) -> str:
    """生成并返回父线程、智能体与 tool_call 派生的稳定子线程 ID。"""
    return subagent_child_thread_id(parent_thread_id, agent_slug, tool_call_id)


class _FakeDB:
    """模拟异步数据库会话的测试替身，记录 flush/add/delete/commit 以及 run 创建与查询状态。"""
    def __init__(self):
        """初始化数据库交互记录、消息 ID 计数器与 run 查询桩字段。"""
        self.flushes = 0
        self.added = []
        self.deleted = []
        self.committed = False
        self.created_run = None
        self.created_run_kwargs = None
        self.request_id_lookups: list[str] = []
        self.active_run_lookup = None
        self.active_run = None
        self.existing_run = None
        self._message_id = 10

    async def flush(self):
        """累加 flush 次数并为尚无 id 的已添加消息分配递增 ID。"""
        self.flushes += 1
        for item in self.added:
            if getattr(item, "id", None) is None:
                item.id = self._message_id

    async def execute(self, stmt):
        """忽略语句参数并返回可读取固定用户行的执行结果桩。"""
        del stmt
        return SimpleNamespace(scalar_one_or_none=lambda: SimpleNamespace(uid="user-1", role="user"))

    def add(self, item):
        """记录待持久化对象。"""
        self.added.append(item)

    async def commit(self):
        """标记会话已提交。"""
        self.committed = True

    async def rollback(self):
        """回滚桩，行为为空操作。"""
        pass

    async def delete(self, item):
        """记录被删除对象。"""
        self.deleted.append(item)

    def begin_nested(self):
        """返回支持异步上下文协议的嵌套事务桩。"""
        class NestedTransaction:
            """单个嵌套事务的异步上下文桩。"""
            async def __aenter__(self):
                """进入嵌套事务并返回自身。"""
                return self

            async def __aexit__(self, exc_type, exc, tb):
                """退出嵌套事务且不抑制异常。"""
                return False

        return NestedTransaction()


def _agent(slug: str = "worker"):
    """构造带 slug 与显示名的子智能体描述对象。"""
    return SimpleNamespace(slug=slug, name="Worker")


def _parent_run():
    """构造默认聊天父运行快照。"""
    return SimpleNamespace(
        id="parent-run",
        conversation_thread_id="parent-thread",
        runtime_scope_id="parent-thread",
        conversation_id=10,
        run_type="chat",
    )


def _relation(
    *,
    child_thread_id: str = "child-thread",
    parent_conversation_id: int = 10,
    subagent_slug: str = "worker",
):
    """构造可覆盖子线程、父对话与智能体 slug 的子线程关系快照。"""
    return SimpleNamespace(
        id=77,
        parent_conversation_id=parent_conversation_id,
        child_conversation_id=20,
        child_thread_id=child_thread_id,
        subagent_slug=subagent_slug,
    )


def _child_run(*, relation_id: int = 77, created_by_run_id: str = "parent-run"):
    """构造可覆盖关系与创建者归属的子运行快照。"""
    return SimpleNamespace(
        id="child-run",
        run_type="subagent",
        conversation_thread_id="child-thread",
        conversation_id=20,
        created_by_run_id=created_by_run_id,
        subagent_thread_relation_id=relation_id,
    )


def _patch_repos(
    monkeypatch: pytest.MonkeyPatch,
    *,
    captured: dict[str, object] | None = None,
    parent_run=None,
    child_run=None,
    child_conversation=None,
    existing_child_conversation=None,
    existing_relation=None,
    created_relation=None,
    relation_by_id=None,
    parent_status: str = "active",
    active_project: bool = True,
):
    """用内存仓库替换服务依赖的 run、对话、项目与子线程关系仓库，并捕获调用参数。"""
    captured = captured if captured is not None else {}
    parent_run = parent_run or _parent_run()
    child_conversation = child_conversation or SimpleNamespace(
        id=20,
        uid="user-1",
        agent_id="worker",
        status="active",
        project_id="project-1",
    )
    parent_conversation = SimpleNamespace(
        id=10,
        uid="user-1",
        thread_id="parent-thread",
        project_id="project-1",
        status=parent_status,
    )

    class RunRepo:
        """模拟 AgentRunRepository 的查询与归属校验接口。"""
        def __init__(self, _db):
            """忽略数据库会话初始化仓库桩。"""
            pass

        async def get_run_for_user(self, run_id: str, uid: str):
            """断言用户一致后按 ID 返回父运行或子运行快照。"""
            assert uid == "user-1"
            return {"parent-run": parent_run, "child-run": child_run}.get(run_id)

        async def lock_run_for_user(self, run_id: str, uid: str):
            """复用 get_run_for_user 返回锁定视图。"""
            return await self.get_run_for_user(run_id, uid)

        async def get_subagent_run_with_creator(self, *, uid: str, created_by_run_id: str, run_id: str):
            """校验当前用户、父子 run 关联、关系 ID、父对话与子线程一致后返回父子运行对，否则返回 None。"""
            assert uid == "user-1"
            captured["get_subagent_run_with_creator"] = {
                "uid": uid,
                "created_by_run_id": created_by_run_id,
                "run_id": run_id,
            }
            creator_run = await self.get_run_for_user(created_by_run_id, uid)
            run = await self.get_run_for_user(run_id, uid)
            if not creator_run or not run or run.run_type != "subagent":
                return None
            if run.created_by_run_id != creator_run.id:
                return None
            relation_id = run.subagent_thread_relation_id
            if not relation_id or not relation_by_id or relation_by_id.id != relation_id:
                return None
            if relation_by_id.parent_conversation_id != creator_run.conversation_id:
                return None
            if relation_by_id.child_thread_id != run.conversation_thread_id:
                return None
            return creator_run, run

    class ConvRepo:
        """模拟 ConversationRepository 的对话查询与创建接口。"""
        def __init__(self, _db):
            """忽略数据库会话初始化仓库桩。"""
            pass

        async def get_conversation_by_thread_id(self, thread_id: str):
            """记录线程查询并按预置子对话线程匹配返回或无结果。"""
            captured["lookup_thread_id"] = thread_id
            if existing_child_conversation and getattr(existing_child_conversation, "thread_id", None) == thread_id:
                return existing_child_conversation
            return None

        async def lock_conversation_by_thread_id(self, thread_id: str):
            """父线程返回锁定的父对话，其余线程回退到普通查询。"""
            if thread_id == parent_conversation.thread_id:
                captured["locked_conversation_thread_id"] = thread_id
                return parent_conversation
            return await self.get_conversation_by_thread_id(thread_id)

        async def get_conversation_by_id(self, conversation_id: int):
            """按对话 ID 返回预置父/子对话。"""
            if conversation_id == parent_conversation.id:
                return parent_conversation
            if conversation_id == child_conversation.id:
                return child_conversation
            return None

        async def add_conversation(
            self,
            *,
            uid: str,
            agent_id: str,
            title: str,
            thread_id: str,
            metadata: dict,
            project_id: str,
        ):
            """捕获新对话参数并回填子对话的线程与项目 ID。"""
            captured["conversation"] = {
                "uid": uid,
                "agent_id": agent_id,
                "title": title,
                "thread_id": thread_id,
                "metadata": metadata,
                "project_id": project_id,
            }
            child_conversation.thread_id = thread_id
            child_conversation.project_id = project_id
            return child_conversation

    class ThreadRepo:
        """模拟 SubagentThreadRepository 的关系查询与创建接口。"""
        def __init__(self, _db):
            """忽略数据库会话初始化仓库桩。"""
            pass

        async def get_by_child_thread_for_user(self, child_thread_id: str, uid: str):
            """断言用户一致并记录线程查询，返回匹配的子线程关系或 None。"""
            assert uid == "user-1"
            captured["relation_lookup_thread_id"] = child_thread_id
            if existing_relation and existing_relation.child_thread_id != child_thread_id:
                return None
            return existing_relation

        async def create(self, **kwargs):
            """捕获创建参数并返回带指定子线程 ID 的关系快照。"""
            captured["relation"] = kwargs
            relation = created_relation or _relation(child_thread_id=kwargs["child_thread_id"])
            relation.child_thread_id = kwargs["child_thread_id"]
            return relation

        async def get_for_user(self, relation_id: int, uid: str):
            """断言关系 ID 与用户一致并返回预置关系。"""
            assert relation_id == 77
            assert uid == "user-1"
            return relation_by_id

    class ProjectRepo:
        """模拟 ProjectRepository 的活跃项目锁查询接口。"""
        def __init__(self, _db):
            """忽略数据库会话初始化仓库桩。"""
            pass

        async def lock_active_for_user(self, project_id: str, uid: str):
            """记录项目锁参数，并按 active_project 返回活跃项目或 None。"""
            captured["project_lock"] = {
                "project_id": project_id,
                "uid": uid,
            }
            return SimpleNamespace(id=project_id, status="active") if active_project else None

    monkeypatch.setattr(service_module, "AgentRunRepository", RunRepo)
    monkeypatch.setattr(service_module, "ConversationRepository", ConvRepo)
    monkeypatch.setattr(service_module, "ProjectRepository", ProjectRepo)
    monkeypatch.setattr(service_module, "SubagentThreadRepository", ThreadRepo)


def _patch_run_record_creation(
    monkeypatch: pytest.MonkeyPatch,
    db: _FakeDB,
    *,
    missing_subagent: bool = False,
    active_run=None,
):
    """替换运行记录创建依赖的系统选项、模型缓存、仓库与 Agent 管理器，供直接测试 _create_run_record。"""
    db.active_run = active_run

    async def get_system_options(_option, _db=None):
        """提供默认系统模型选项桩。"""
        return {"default_model": "system-default:model"}

    monkeypatch.setattr(type(agent_run_service.system_options), "get", get_system_options)
    monkeypatch.setattr(
        agent_run_service.model_cache,
        "get_model_info",
        lambda _spec: SimpleNamespace(model_type="chat"),
    )

    class _FakeContext:
        """支持将运行上下文配置写回属性的上下文替身。"""
        def __init__(self):
            """初始化默认 model 值。"""
            self.model = "agent-default-model"

        def update_from_dict(self, data: dict):
            """把字典中已存在的属性值写入上下文。"""
            for key, value in data.items():
                if hasattr(self, key):
                    setattr(self, key, value)

    class _FakeBackend:
        """暴露 context_schema 的 Agent backend 替身。"""
        context_schema = _FakeContext

    class ConvRepo:
        """固定返回 subagent 状态子对话的会话仓库替身。"""
        def __init__(self, db_session):
            """忽略数据库会话参数。"""
            del db_session

        async def get_conversation_by_thread_id(self, thread_id: str):
            """固定返回预置子对话快照。"""
            del thread_id
            return SimpleNamespace(id=20, uid="user-1", status="subagent", agent_id="worker")

        async def lock_conversation_by_thread_id(self, thread_id: str):
            """复用普通查询返回同一子对话快照。"""
            return await self.get_conversation_by_thread_id(thread_id)

    class AgentRepo:
        """按 kind 查找可见子智能体的 Agent 仓库替身。"""
        def __init__(self, db_session):
            """忽略数据库会话参数。"""
            del db_session

        async def get_visible_by_slug(self, *, slug: str, user, kind="main"):
            """断言查询 kind 为 subagent，缺失时返回 None，否则返回可序列化的子智能体定义。"""
            del user
            assert kind == "subagent"
            if missing_subagent:
                return None
            return SimpleNamespace(
                slug=slug,
                name="Worker",
                backend_id="SubAgentBackend",
                config_json={"context": {}},
                is_subagent=True,
            )

    class RunRepo:
        """记录请求查询、活跃 run 查询与 create_run 参数的运行仓库替身。"""
        def __init__(self, db_session):
            """保存数据库替身引用以写入捕获状态。"""
            self.db = db_session

        async def get_run_by_request_id(self, request_id: str):
            """记录请求 ID 查询并返回预置已有 run。"""
            self.db.request_id_lookups.append(request_id)
            return self.db.existing_run

        async def get_active_run_by_thread_for_user(self, *, agent_slug: str, conversation_thread_id: str, uid: str):
            """记录线程活跃 run 查询参数并返回预置活跃 run。"""
            self.db.active_run_lookup = {
                "agent_slug": agent_slug,
                "conversation_thread_id": conversation_thread_id,
                "uid": uid,
            }
            return self.db.active_run

        async def create_run(self, **kwargs):
            """记录创建参数并构造 pending 状态的子运行快照。"""
            self.db.created_run_kwargs = kwargs
            self.db.created_run = SimpleNamespace(
                id=kwargs["run_id"],
                conversation_thread_id=kwargs["conversation_thread_id"],
                agent_slug=kwargs["agent_slug"],
                status="pending",
                request_id=kwargs["request_id"],
                uid=kwargs["uid"],
                run_type=kwargs["run_type"],
                created_by_run_id=kwargs.get("created_by_run_id"),
                subagent_thread_relation_id=kwargs.get("subagent_thread_relation_id"),
            )
            return self.db.created_run

    monkeypatch.setattr(agent_run_service.agent_manager, "get_agent", lambda backend_id: _FakeBackend())
    monkeypatch.setattr(agent_run_service, "ConversationRepository", ConvRepo)
    monkeypatch.setattr(agent_run_service, "AgentRepository", AgentRepo)
    monkeypatch.setattr(agent_run_service, "AgentRunRepository", RunRepo)


def _fake_create_run_record(captured: dict[str, object], *, run_id: str = "child-run"):
    """生成用于替代 _create_run_record 的假实现工厂。"""
    async def fake_create_run_record(_self, **kwargs):
        """捕获创建参数并返回带父运行与关系归属的 pending 子运行及新建标志。"""
        captured["create_run_record"] = kwargs
        return (
            SimpleNamespace(
                id=run_id,
                conversation_thread_id="child-thread",
                agent_slug="worker",
                status="pending",
                created_by_run_id=kwargs["creator_run"].id,
                subagent_thread_relation_id=kwargs["relation"].id,
                input_payload={
                    "runtime": {
                        "tool_call_id": kwargs["tool_call_id"],
                    },
                },
            ),
            True,
        )

    return fake_create_run_record


@pytest.mark.asyncio
async def test_subagent_run_service_creates_child_relation_run_and_enqueue(monkeypatch: pytest.MonkeyPatch):
    """首次启动子智能体时创建或复用子对话、写入父子线程关系与父会话项目归属，并以新建子运行入队。"""
    db = _FakeDB()
    captured: dict[str, object] = {}
    enqueued: list[str] = []
    child_conversation = SimpleNamespace(
        id=20,
        uid="user-1",
        agent_id="worker",
        status="active",
        project_id="project-1",
    )
    relation = _relation(child_thread_id="")

    _patch_repos(
        monkeypatch,
        captured=captured,
        child_conversation=child_conversation,
        created_relation=relation,
    )

    async def fake_enqueue(run_id: str):
        """记录被入队的子运行 ID。"""
        enqueued.append(run_id)

    monkeypatch.setattr(SubagentRunService, "_create_run_record", _fake_create_run_record(captured))
    monkeypatch.setattr(service_module.agent_run_service, "enqueue_agent_run", fake_enqueue)

    result = await SubagentRunService(db).start(
        uid="user-1",
        created_by_run_id="parent-run",
        agent_item=_agent(),
        input_message=build_chat_input_message("run in background"),
        tool_call_id="tool-1",
        model_spec="provider:model",
    )

    child_thread_id = make_child_thread_id("parent-thread", "worker", "tool-1")
    assert result.created is True
    assert result.continuing is False
    assert result.relation.child_thread_id == child_thread_id
    assert result.relation is relation
    assert child_conversation.status == "subagent"
    assert child_conversation.project_id == "project-1"
    assert captured["conversation"]["project_id"] == "project-1"
    assert captured["conversation"]["metadata"]["parent_conversation_id"] == 10
    assert captured["project_lock"] == {
        "project_id": "project-1",
        "uid": "user-1",
    }
    assert captured["locked_conversation_thread_id"] == "parent-thread"
    assert captured["relation"] == {
        "uid": "user-1",
        "parent_conversation_id": 10,
        "child_conversation_id": 20,
        "child_thread_id": child_thread_id,
        "subagent_slug": "worker",
        "created_by_run_id": "parent-run",
    }
    assert captured["create_run_record"]["relation"].id == 77
    assert captured["create_run_record"]["model_spec"] == "provider:model"
    assert captured["create_run_record"]["creator_run"].id == "parent-run"
    assert captured["create_run_record"]["input_message"].content == "run in background"
    assert captured["create_run_record"]["input_message"].raw_message()["type"] == "human"
    assert captured["create_run_record"]["input_message"].raw_message()["content"] == "run in background"
    assert db.committed is True
    assert enqueued == ["child-run"]


@pytest.mark.asyncio
async def test_subagent_run_service_continues_existing_relation(monkeypatch: pytest.MonkeyPatch):
    """指定已有子线程续接时复用原关系并创建新的子运行，不重复创建关系。"""
    db = _FakeDB()
    captured: dict[str, object] = {}
    relation = _relation()
    _patch_repos(monkeypatch, captured=captured, existing_relation=relation)

    async def fake_enqueue(run_id: str):
        """把入队 ID 写入捕获字典。"""
        captured["enqueued"] = run_id

    monkeypatch.setattr(
        SubagentRunService,
        "_create_run_record",
        _fake_create_run_record(captured, run_id="child-run-2"),
    )
    monkeypatch.setattr(service_module.agent_run_service, "enqueue_agent_run", fake_enqueue)

    result = await SubagentRunService(db).start(
        uid="user-1",
        created_by_run_id="parent-run",
        agent_item=_agent(),
        input_message=build_chat_input_message("continue"),
        tool_call_id="tool-2",
        requested_thread_id="child-thread",
    )

    assert result.continuing is True
    assert result.relation is relation
    assert captured["relation_lookup_thread_id"] == "child-thread"
    assert captured["create_run_record"]["creator_run"].id == "parent-run"
    assert captured["create_run_record"]["input_message"].content == "continue"
    assert captured["create_run_record"]["input_message"].raw_message()["type"] == "human"
    assert captured["create_run_record"]["input_message"].raw_message()["content"] == "continue"
    assert captured["enqueued"] == "child-run-2"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("parent_status", "active_project", "message"),
    [
        ("deleted", True, "父运行任务的 Conversation 不存在"),
        ("active", False, "父运行任务的 Project 不存在"),
    ],
)
async def test_subagent_run_service_rejects_deleted_parent_scope(
    monkeypatch: pytest.MonkeyPatch,
    parent_status: str,
    active_project: bool,
    message: str,
):
    """父对话已删除或父项目不再活跃时，在创建子对话前拒绝建立子线程关系。"""
    db = _FakeDB()
    captured: dict[str, object] = {}
    _patch_repos(
        monkeypatch,
        captured=captured,
        parent_status=parent_status,
        active_project=active_project,
    )

    with pytest.raises(ValueError, match=message):
        await SubagentRunService(db)._ensure_thread_relation(
            child_thread_id="child-thread",
            uid="user-1",
            agent_item=_agent(),
            creator_run=_parent_run(),
            continuing=False,
        )

    assert "conversation" not in captured


@pytest.mark.asyncio
async def test_subagent_run_service_rejects_deleted_existing_child_conversation(
    monkeypatch: pytest.MonkeyPatch,
):
    """续接的子线程对应对话已删除时拒绝继续，并在创建任何新对象前报错。"""
    db = _FakeDB()
    captured: dict[str, object] = {}
    _patch_repos(
        monkeypatch,
        captured=captured,
        existing_relation=_relation(),
        child_conversation=SimpleNamespace(
            id=20,
            uid="user-1",
            agent_id="worker",
            status="deleted",
            project_id="project-1",
        ),
    )

    with pytest.raises(ValueError, match="子智能体线程不存在"):
        await SubagentRunService(db)._ensure_thread_relation(
            child_thread_id="child-thread",
            uid="user-1",
            agent_item=_agent(),
            creator_run=_parent_run(),
            continuing=True,
        )

    assert "conversation" not in captured


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("relation_kwargs", "expected_error"),
    [
        ({"parent_conversation_id": 99}, "线程不属于当前对话"),
        ({"subagent_slug": "other"}, "属于子智能体 other"),
    ],
)
async def test_subagent_run_service_rejects_thread_from_unrelated_relation(
    monkeypatch: pytest.MonkeyPatch,
    relation_kwargs,
    expected_error,
):
    """请求的子线程关系属于其他父对话或其他子智能体时拒绝续接。"""
    _patch_repos(monkeypatch, existing_relation=_relation(**relation_kwargs))

    with pytest.raises(ValueError, match=expected_error):
        await SubagentRunService(_FakeDB()).start(
            uid="user-1",
            created_by_run_id="parent-run",
            agent_item=_agent(),
            input_message=build_chat_input_message("continue"),
            tool_call_id="tool-2",
            requested_thread_id="child-thread",
        )


@pytest.mark.asyncio
async def test_subagent_run_service_rejects_parent_run_without_conversation_before_child_creation(
    monkeypatch: pytest.MonkeyPatch,
):
    """父运行缺少 conversation_id 时必须在创建子对话或关系前拒绝。"""
    captured: dict[str, object] = {}
    _patch_repos(
        monkeypatch,
        captured=captured,
        parent_run=SimpleNamespace(id="parent-run", conversation_thread_id="parent-thread", conversation_id=None),
    )

    with pytest.raises(ValueError, match="缺少 conversation_id"):
        await SubagentRunService(_FakeDB()).start(
            uid="user-1",
            created_by_run_id="parent-run",
            agent_item=_agent(),
            input_message=build_chat_input_message("new child"),
            tool_call_id="tool-2",
        )

    assert "conversation" not in captured
    assert "relation" not in captured


@pytest.mark.asyncio
async def test_subagent_run_service_rejects_subagent_as_creator(monkeypatch: pytest.MonkeyPatch):
    """子运行不能作为创建者再启动子智能体，应在关系查询前拒绝。"""
    captured: dict[str, object] = {}
    _patch_repos(
        monkeypatch,
        captured=captured,
        parent_run=SimpleNamespace(
            id="parent-run",
            conversation_thread_id="parent-thread",
            conversation_id=10,
            run_type="subagent",
        ),
    )

    with pytest.raises(ValueError, match="子智能体不能创建子智能体"):
        await SubagentRunService(_FakeDB()).start(
            uid="user-1",
            created_by_run_id="parent-run",
            agent_item=_agent(),
            input_message=build_chat_input_message("nested child"),
            tool_call_id="tool-2",
        )

    assert "relation_lookup_thread_id" not in captured
    assert "conversation" not in captured
    assert "relation" not in captured


@pytest.mark.asyncio
async def test_subagent_run_service_rejects_child_creation_after_parent_terminal(
    monkeypatch: pytest.MonkeyPatch,
):
    """父运行已进入终态后禁止再启动新的子运行。"""
    captured: dict[str, object] = {}
    _patch_repos(
        monkeypatch,
        captured=captured,
        parent_run=SimpleNamespace(
            id="parent-run",
            conversation_thread_id="parent-thread",
            conversation_id=10,
            run_type="chat",
            status="completed",
        ),
    )

    with pytest.raises(ValueError, match="父运行已结束"):
        await SubagentRunService(_FakeDB()).start(
            uid="user-1",
            created_by_run_id="parent-run",
            agent_item=_agent(),
            input_message=build_chat_input_message("late child"),
            tool_call_id="tool-late",
        )

    assert "conversation" not in captured
    assert "relation" not in captured


@pytest.mark.asyncio
async def test_subagent_run_service_rejects_child_thread_owned_by_normal_conversation(
    monkeypatch: pytest.MonkeyPatch,
):
    """派生子线程 ID 已被普通对话占用时必须拒绝，且不能创建关系。"""
    captured: dict[str, object] = {}
    child_thread_id = make_child_thread_id("parent-thread", "worker", "tool-2")
    _patch_repos(
        monkeypatch,
        captured=captured,
        existing_child_conversation=SimpleNamespace(
            id=20,
            uid="user-1",
            agent_id="worker",
            thread_id=child_thread_id,
            status="active",
        ),
    )

    with pytest.raises(ValueError, match="普通对话占用"):
        await SubagentRunService(_FakeDB()).start(
            uid="user-1",
            created_by_run_id="parent-run",
            agent_item=_agent(),
            input_message=build_chat_input_message("new child"),
            tool_call_id="tool-2",
        )

    assert captured["lookup_thread_id"] == child_thread_id
    assert "relation" not in captured


@pytest.mark.asyncio
async def test_subagent_run_service_translates_busy_run(monkeypatch: pytest.MonkeyPatch):
    """子线程已有活动运行导致的 409 run_busy 必须转换为携带线程与活动 run ID 的 SubagentRunBusy 异常且不入队。"""
    _patch_repos(monkeypatch, existing_relation=_relation())

    async def fake_create_run_record(_self, **kwargs):
        """模拟运行记录创建返回 run_busy 冲突。"""
        del kwargs
        raise HTTPException(status_code=409, detail={"code": "run_busy", "active_run_id": "active-run"})

    async def fake_enqueue(run_id: str):
        """断言 busy 冲突时不会入队。"""
        del run_id
        raise AssertionError("busy run should not enqueue")

    monkeypatch.setattr(SubagentRunService, "_create_run_record", fake_create_run_record)
    monkeypatch.setattr(service_module.agent_run_service, "enqueue_agent_run", fake_enqueue)

    with pytest.raises(SubagentRunBusy) as exc:
        await SubagentRunService(_FakeDB()).start(
            uid="user-1",
            created_by_run_id="parent-run",
            agent_item=_agent(),
            input_message=build_chat_input_message("continue"),
            tool_call_id="tool-2",
            requested_thread_id="child-thread",
        )

    assert exc.value.thread_id == "child-thread"
    assert exc.value.active_run_id == "active-run"
    assert exc.value.to_payload() == {
        "status": "busy",
        "thread_id": "child-thread",
        "active_run_id": "active-run",
        "active_run_status": None,
        "message": None,
    }


@pytest.mark.asyncio
async def test_subagent_run_service_create_run_record_persists_subagent_context(monkeypatch: pytest.MonkeyPatch):
    """创建子运行记录需保存子消息来源与 raw_message、subagent 运行类型、父运行/关系归属、父线程作用域及继承的审批模式与 tool_call 上下文，且由外层事务统一提交。"""
    db = _FakeDB()
    _patch_run_record_creation(monkeypatch, db)
    creator_run = SimpleNamespace(
        id="parent-run",
        conversation_id=10,
        conversation_thread_id="parent-thread",
        input_payload={"tool_approval_mode": "default"},
    )
    relation = _relation(child_thread_id="child-thread", parent_conversation_id=10, subagent_slug="worker")

    run, created = await SubagentRunService(db)._create_run_record(
        input_message=build_chat_input_message("delegate this"),
        request_id="subagent-req",
        current_uid="user-1",
        model_spec=None,
        creator_run=creator_run,
        relation=relation,
        tool_call_id="tool-1",
    )

    assert created is True
    assert run is db.created_run
    assert db.added[0].content == "delegate this"
    assert db.added[0].extra_metadata["source"] == "subagent"
    assert db.added[0].extra_metadata["raw_message"]["type"] == "human"
    assert db.added[0].extra_metadata["raw_message"]["content"] == "delegate this"
    assert db.created_run_kwargs["run_type"] == "subagent"
    assert db.created_run_kwargs["source"] == "subagent"
    assert db.created_run_kwargs["channel"] == "internal"
    assert db.created_run_kwargs["created_by_run_id"] == "parent-run"
    assert db.created_run_kwargs["subagent_thread_relation_id"] == 77
    assert db.created_run_kwargs["conversation_thread_id"] == "child-thread"
    assert db.created_run_kwargs["runtime_scope_id"] == "parent-thread"
    assert db.created_run_kwargs["input_message_id"] == 10
    assert db.created_run_kwargs["input_payload"] == {
        "model_spec": "agent-default-model",
        "tool_approval_mode": "default",
        "runtime": {
            "tool_call_id": "tool-1",
            "subagent_name": "Worker",
            "parent_thread_id": "parent-thread",
        },
    }
    assert db.committed is False


@pytest.mark.asyncio
async def test_subagent_run_service_create_run_record_uses_creator_runtime_scope(
    monkeypatch: pytest.MonkeyPatch,
):
    """子运行 input_payload 的 runtime 父线程与审批模式必须继承创建者 run 的当前值。"""
    db = _FakeDB()
    _patch_run_record_creation(monkeypatch, db)
    creator_run = SimpleNamespace(
        id="parent-run",
        conversation_id=10,
        conversation_thread_id="current-parent-thread",
        input_payload={"tool_approval_mode": "always_trust"},
    )
    relation = _relation(child_thread_id="child-thread", parent_conversation_id=10, subagent_slug="worker")

    await SubagentRunService(db)._create_run_record(
        input_message=build_chat_input_message("continue this"),
        request_id="subagent-req-2",
        current_uid="user-1",
        model_spec=None,
        creator_run=creator_run,
        relation=relation,
        tool_call_id="tool-2",
    )

    assert db.created_run_kwargs["created_by_run_id"] == "parent-run"
    assert db.created_run_kwargs["input_payload"]["runtime"]["parent_thread_id"] == "current-parent-thread"
    assert db.created_run_kwargs["input_payload"]["tool_approval_mode"] == "always_trust"


@pytest.mark.asyncio
async def test_subagent_run_service_create_run_record_rejects_non_subagent_definition(
    monkeypatch: pytest.MonkeyPatch,
):
    """目标智能体不是可见子智能体定义时创建运行必须返回 404 且不创建记录。"""
    db = _FakeDB()
    _patch_run_record_creation(monkeypatch, db, missing_subagent=True)
    creator_run = SimpleNamespace(id="parent-run", conversation_id=10, conversation_thread_id="parent-thread")
    relation = _relation(child_thread_id="child-thread", parent_conversation_id=10, subagent_slug="worker")

    with pytest.raises(HTTPException) as exc:
        await SubagentRunService(db)._create_run_record(
            input_message=build_chat_input_message("delegate this"),
            request_id="subagent-req",
            current_uid="user-1",
            model_spec=None,
            creator_run=creator_run,
            relation=relation,
            tool_call_id="tool-1",
        )

    assert exc.value.status_code == 404
    assert "智能体不存在" in exc.value.detail
    assert db.created_run_kwargs is None


@pytest.mark.asyncio
async def test_subagent_run_service_create_run_record_rejects_relation_parent_mismatch(
    monkeypatch: pytest.MonkeyPatch,
):
    """子线程关系不属于创建者所在父对话时必须返回 409 且不创建记录。"""
    db = _FakeDB()
    _patch_run_record_creation(monkeypatch, db)
    creator_run = SimpleNamespace(id="parent-run", conversation_id=99, conversation_thread_id="parent-thread")
    relation = _relation(child_thread_id="child-thread", parent_conversation_id=10, subagent_slug="worker")

    with pytest.raises(HTTPException) as exc:
        await SubagentRunService(db)._create_run_record(
            input_message=build_chat_input_message("delegate this"),
            request_id="subagent-req",
            current_uid="user-1",
            model_spec=None,
            creator_run=creator_run,
            relation=relation,
            tool_call_id="tool-1",
        )

    assert exc.value.status_code == 409
    assert "subagent thread relation" in exc.value.detail
    assert db.created_run_kwargs is None


@pytest.mark.asyncio
async def test_subagent_run_service_loads_run_only_for_current_parent_conversation(
    monkeypatch: pytest.MonkeyPatch,
):
    """get_run_for_creator 在归属与关系全部匹配时返回子运行。"""
    parent_run = SimpleNamespace(id="parent-run", conversation_id=10)
    child_run = _child_run()
    _patch_repos(
        monkeypatch,
        parent_run=parent_run,
        child_run=child_run,
        relation_by_id=_relation(),
    )

    run = await SubagentRunService(_FakeDB()).get_run_for_creator(
        uid="user-1",
        created_by_run_id="parent-run",
        run_id="child-run",
    )

    assert run is child_run


@pytest.mark.asyncio
async def test_subagent_run_service_rejects_run_from_another_parent_conversation(
    monkeypatch: pytest.MonkeyPatch,
):
    """关系属于其他父对话时 get_run_for_creator 必须拒绝该子运行。"""
    parent_run = SimpleNamespace(id="parent-run", conversation_id=10)
    _patch_repos(
        monkeypatch,
        parent_run=parent_run,
        child_run=_child_run(),
        relation_by_id=_relation(parent_conversation_id=99),
    )

    with pytest.raises(ValueError, match="不存在或不属于当前父运行"):
        await SubagentRunService(_FakeDB()).get_run_for_creator(
            uid="user-1",
            created_by_run_id="parent-run",
            run_id="child-run",
        )


@pytest.mark.asyncio
async def test_subagent_run_service_rejects_run_from_another_parent_run(
    monkeypatch: pytest.MonkeyPatch,
):
    """子运行由其他父运行创建时 get_run_for_creator 必须拒绝。"""
    parent_run = SimpleNamespace(id="parent-run", conversation_id=10)
    _patch_repos(
        monkeypatch,
        parent_run=parent_run,
        child_run=_child_run(created_by_run_id="previous-parent-run"),
        relation_by_id=_relation(parent_conversation_id=10),
    )

    with pytest.raises(ValueError, match="不存在或不属于当前父运行"):
        await SubagentRunService(_FakeDB()).get_run_for_creator(
            uid="user-1",
            created_by_run_id="parent-run",
            run_id="child-run",
        )
