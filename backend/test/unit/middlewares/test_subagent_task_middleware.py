"""子智能体任务中间件单元测试：覆盖子智能体发现、任务工具委派、异步启动/状态/取消/等待与父 Run 作用域隔离。"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import copiaclaw.agents.middlewares.subagent_task as subagent_task_middleware
import copiaclaw.services.agent_run_service as agent_run_service
import copiaclaw.services.subagent_run_service as subagent_run_service
from langgraph.prebuilt.tool_node import ToolRuntime
from langgraph.types import Command
from copiaclaw.agents.middlewares.subagent_task import CopiaClawSubAgentMiddleware
from copiaclaw.repositories.agent_repository import SUB_AGENT_BACKEND_ID
from copiaclaw.services.input_message_service import AgentRunInputMessage
from copiaclaw.utils.hash_utils import subagent_child_thread_id


def make_child_thread_id(parent_thread_id: str, agent_slug: str, tool_call_id: str) -> str:
    """转调共享哈希工具生成确定性子线程 ID，供测试与实现比对。"""
    return subagent_child_thread_id(parent_thread_id, agent_slug, tool_call_id)


class _SessionContext:
    """提供最小异步数据库会话上下文，进入时返回占位会话对象。"""
    async def __aenter__(self):
        """进入上下文并返回占位会话对象。"""
        return object()

    async def __aexit__(self, exc_type, exc, tb):
        """退出上下文且不抑制异常。"""
        return None


def _patch_session(monkeypatch):
    """将中间件使用的 pg_manager 替换为测试会话上下文。"""
    monkeypatch.setattr(
        subagent_task_middleware,
        "pg_manager",
        SimpleNamespace(get_async_session_context=lambda: _SessionContext()),
    )


def _patch_subagent_run_service(monkeypatch, service_class) -> None:
    """把子智能体运行服务模块替换为提供指定服务类的测试实现。"""
    monkeypatch.setattr(
        subagent_task_middleware,
        "_subagent_run_service_module",
        lambda: SimpleNamespace(
            SubagentRunService=service_class,
            SubagentRunBusy=subagent_run_service.SubagentRunBusy,
            serialize_subagent_run_state=subagent_run_service.serialize_subagent_run_state,
            subagent_run_urls=subagent_run_service.subagent_run_urls,
        ),
    )


def _async_tool_middleware(*, model: str | None = None) -> CopiaClawSubAgentMiddleware:
    """构造父上下文与单个 worker 子智能体的中间件，可按需指定父模型。"""
    parent_context = SimpleNamespace(
        thread_id="parent-thread",
        runtime_scope_id="parent-thread",
        workdir_path="projects/11111111-1111-4111-8111-111111111111",
        uid="user-1",
        run_id="parent-run",
    )
    if model:
        parent_context.model = model
    return CopiaClawSubAgentMiddleware(
        parent_context=parent_context,
        subagents=[
            SimpleNamespace(
                slug="worker",
                name="Worker",
                description="work on scoped tasks",
                backend_id=SUB_AGENT_BACKEND_ID,
                config_json={},
            )
        ],
    )


async def test_fixed_tool_schemas_reused_without_sharing_parent_run(monkeypatch):
    """重复构造不再推导固定参数，实际工具闭包仍使用各自父 Run。"""
    import langchain_core.tools.structured as structured

    first = _async_tool_middleware()
    first.parent_context.run_id = "first-parent"
    first_schemas = {tool.name: tool.tool_call_schema.model_json_schema() for tool in first.tools}

    def reject_inference(*args, **kwargs):
        """禁止在重复构造中间件时重新推导固定工具 Schema。"""
        raise AssertionError("固定的子智能体工具 Schema 不应逐 Run 重新推导")

    monkeypatch.setattr(structured, "create_schema_from_function", reject_inference)
    second = _async_tool_middleware()
    second.parent_context.run_id = "second-parent"

    async def return_parent(self, **kwargs):
        """替代真实启动流程并返回父 Run ID，以验证工具闭包绑定各自的父 Run。"""
        return None, self.parent_context.run_id

    monkeypatch.setattr(CopiaClawSubAgentMiddleware, "_start_subagent", return_parent)
    for left, right in zip(first.tools, second.tools, strict=True):
        assert left is not right
        assert left.args_schema is right.args_schema
        assert right.tool_call_schema.model_json_schema() == first_schemas[right.name]
        assert "runtime" not in first_schemas[right.name]["properties"]

    assert await first.tools[0].coroutine(description="test", subagent_slug="worker", runtime=None) == "first-parent"
    assert await second.tools[0].coroutine(description="test", subagent_slug="worker", runtime=None) == "second-parent"


def _subagent_run(
    *,
    status: str = "running",
    thread_id: str = "child-thread",
    tool_call_id: str = "tool-async",
    subagent_slug: str = "worker",
    subagent_name: str = "Worker",
    description: str = "run in background",
    error_message: str | None = None,
):
    """构造可定制的子智能体 Run 记录，供状态映射与响应断言使用。"""
    return SimpleNamespace(
        id="child-run",
        conversation_thread_id=thread_id,
        agent_slug=subagent_slug,
        status=status,
        created_by_run_id="parent-run",
        subagent_thread_relation_id=77,
        input_payload={
            "runtime": {
                "tool_call_id": tool_call_id,
                "subagent_name": subagent_name,
                "description": description,
            },
        },
        created_at=None,
        finished_at=None,
        error_message=error_message,
    )


def _patch_task_start_and_await(
    monkeypatch,
    captured: dict,
    *,
    status: str = "completed",
    output: str = "child done",
    thread_id: str = "child-thread",
    error_message: str | None = None,
    wait_timeout: bool = False,
):
    """用内存服务与等待结果替换启动和轮询流程，并捕获调用参数。"""
    class _SubagentRunService:
        """记录启动参数并模拟子智能体 Run 的启动与查询状态。"""
        def __init__(self, db):
            """保存捕获字典以记录数据库会话。"""
            captured["db"] = db

        async def start(self, **kwargs):
            """记录启动参数并返回待运行的子 Run、创建标记与线程关系。"""
            captured["start"] = kwargs
            return SimpleNamespace(
                run=_subagent_run(
                    status="pending",
                    thread_id=thread_id,
                    tool_call_id=kwargs["tool_call_id"],
                    subagent_slug=kwargs["agent_item"].slug,
                    subagent_name=kwargs["agent_item"].name,
                    description=kwargs["input_message"].content,
                ),
                created=True,
                continuing=bool(kwargs.get("requested_thread_id")),
                relation=SimpleNamespace(id=77, child_thread_id=thread_id),
            )

        async def get_run_for_creator(self, **kwargs):
            """记录查询范围，并返回指定终态或异常信息的子 Run。"""
            captured["get_run_for_creator"] = kwargs
            started = captured["start"]
            return _subagent_run(
                status=status,
                thread_id=thread_id,
                tool_call_id=started["tool_call_id"],
                subagent_slug=started["agent_item"].slug,
                subagent_name=started["agent_item"].name,
                description=started["input_message"].content,
                error_message=error_message,
            )

    async def fake_await_agent_run_result(*, run_id: str, current_uid: str):
        """记录等待范围并按配置返回结果或抛出等待超时。"""
        captured["await"] = {"run_id": run_id, "current_uid": current_uid}
        result = {
            "status": status,
            "output": output,
            "agent_run_id": run_id,
            "thread_id": thread_id,
        }
        if error_message:
            result["error"] = {"type": "RuntimeError", "message": error_message}
        if wait_timeout:
            raise agent_run_service.AgentRunWaitTimeout(result)
        return result

    _patch_session(monkeypatch)
    _patch_subagent_run_service(monkeypatch, _SubagentRunService)
    monkeypatch.setattr(agent_run_service, "await_agent_run_result", fake_await_agent_run_result)


@pytest.mark.asyncio
async def test_create_task_middleware_loads_all_visible_subagents_when_empty(monkeypatch) -> None:
    """未配置子智能体时按当前用户加载全部可见子智能体，并暴露五个任务工具。"""
    class _UserRepository:
        """按 UID 返回固定测试用户的仓储替身。"""
        async def get_by_uid_with_db(self, _db, uid):
            """校验传入 UID 并返回测试用户。"""
            assert uid == "user-1"
            return SimpleNamespace(uid="user-1", role="user")

    class _AgentRepository:
        """返回固定可见子智能体列表的仓储替身。"""
        def __init__(self, _db):
            """忽略数据库会话，保持构造接口兼容。"""
            pass

        async def list_visible_subagents(self, *, user):
            """校验当前用户并返回唯一 worker 子智能体。"""
            assert user.uid == "user-1"
            return [
                SimpleNamespace(
                    slug="worker",
                    name="Worker",
                    description="work on scoped tasks",
                    backend_id=SUB_AGENT_BACKEND_ID,
                    config_json={},
                ),
            ]

        async def get_visible_by_slug(self, *, slug, user, kind="main"):
            """空子智能体路径不应按 slug 查找，调用即失败。"""
            del slug
            del user
            del kind
            raise AssertionError("empty subagents should load all visible subagents")

    _patch_session(monkeypatch)
    monkeypatch.setattr(subagent_task_middleware, "UserRepository", _UserRepository)
    monkeypatch.setattr(subagent_task_middleware, "AgentRepository", _AgentRepository)

    middleware = await subagent_task_middleware.create_subagent_task_middleware(
        SimpleNamespace(thread_id="parent-thread", uid="user-1", subagents=[]),
    )

    assert isinstance(middleware, CopiaClawSubAgentMiddleware)
    assert {tool.name for tool in middleware.tools} == {
        "task",
        "subagent_start",
        "subagent_status",
        "subagent_cancel",
        "subagent_await",
    }


@pytest.mark.asyncio
async def test_task_tool_rejects_unconfigured_subagent() -> None:
    """子智能体 slug 未配置时任务工具返回可用列表提示而不调用。"""
    middleware = CopiaClawSubAgentMiddleware(
        parent_context=SimpleNamespace(thread_id="parent-thread", uid="user-1", model=""),
        subagents=[
            SimpleNamespace(
                slug="worker",
                name="Worker",
                description="work on scoped tasks",
                backend_id=SUB_AGENT_BACKEND_ID,
                config_json={},
            )
        ],
    )
    runtime = ToolRuntime(
        state={},
        context=None,
        tool_call_id="tool-1",
        store=None,
        stream_writer=lambda _: None,
        config={},
    )

    result = await middleware.tools[0].ainvoke(
        {"description": "do work", "subagent_slug": "missing", "runtime": runtime}
    )

    assert result == "无法调用子智能体 missing，可用子智能体只有：`worker`"


@pytest.mark.asyncio
async def test_task_tool_invokes_subagent_with_child_scope(monkeypatch) -> None:
    """任务工具以父 Run、用户和子线程作用域启动并等待子智能体，返回带子线程头部的 Command。"""
    captured = {}
    _patch_task_start_and_await(monkeypatch, captured, thread_id="child-thread")

    middleware = CopiaClawSubAgentMiddleware(
        parent_context=SimpleNamespace(
            thread_id="child-runtime-thread",
            runtime_scope_id="parent-thread",
            workdir_path="projects/11111111-1111-4111-8111-111111111111",
            uid="user-1",
            run_id="parent-run",
        ),
        subagents=[
            SimpleNamespace(
                slug="worker.agent",
                name="Worker",
                description="work on scoped tasks",
                backend_id=SUB_AGENT_BACKEND_ID,
                config_json={"context": {"model": "provider:model", "subagents": ["nested"]}},
            )
        ],
    )
    runtime = SimpleNamespace(tool_call_id="tool-1", state={}, config={})

    result = await middleware.tools[0].coroutine(
        description="write a report",
        subagent_slug="worker.agent",
        runtime=runtime,
    )

    assert isinstance(result, Command)
    assert result.update["messages"][0].content == "> 子智能体线程 ID: child-thread\n\n---\n\nchild done"
    assert result.update["messages"][0].tool_call_id == "tool-1"
    assert captured["start"]["uid"] == "user-1"
    assert captured["start"]["created_by_run_id"] == "parent-run"
    assert captured["start"]["requested_thread_id"] is None
    assert captured["start"]["model_spec"] is None
    assert captured["await"] == {"run_id": "child-run", "current_uid": "user-1"}
    assert result.update["subagent_runs"][0]["run_id"] == "child-run"
    assert result.update["subagent_runs"][0]["child_thread_id"] == "child-thread"
    assert result.update["subagent_runs"][0]["status"] == "completed"


@pytest.mark.asyncio
async def test_task_tool_inherits_parent_model_when_subagent_model_empty(monkeypatch) -> None:
    """子智能体未配置模型时任务工具继承父上下文模型规格。"""
    captured = {}
    _patch_task_start_and_await(monkeypatch, captured)

    middleware = CopiaClawSubAgentMiddleware(
        parent_context=SimpleNamespace(
            thread_id="parent-thread",
            runtime_scope_id="parent-thread",
            workdir_path="projects/11111111-1111-4111-8111-111111111111",
            uid="user-1",
            run_id="parent-run",
            model="parent:model",
        ),
        subagents=[
            SimpleNamespace(
                slug="worker",
                name="Worker",
                description="work on scoped tasks",
                backend_id=SUB_AGENT_BACKEND_ID,
                config_json={"context": {"model": ""}},
            )
        ],
    )

    await middleware.tools[0].coroutine(
        description="write a report",
        subagent_slug="worker",
        runtime=SimpleNamespace(tool_call_id="tool-1", state={}, config={}),
    )

    assert captured["start"]["model_spec"] == "parent:model"


@pytest.mark.asyncio
async def test_task_tool_records_failed_subagent_run(monkeypatch) -> None:
    """子智能体失败时任务工具仍返回 Command，并在消息与 subagent_runs 中记录错误。"""
    captured = {}
    _patch_task_start_and_await(monkeypatch, captured, status="failed", output="", error_message="child boom")

    middleware = CopiaClawSubAgentMiddleware(
        parent_context=SimpleNamespace(
            thread_id="parent-thread",
            runtime_scope_id="parent-thread",
            workdir_path="projects/11111111-1111-4111-8111-111111111111",
            uid="user-1",
            run_id="parent-run",
            model="",
        ),
        subagents=[
            SimpleNamespace(
                slug="worker",
                name="Worker",
                description="work on scoped tasks",
                backend_id=SUB_AGENT_BACKEND_ID,
                config_json={},
            )
        ],
    )

    result = await middleware.tools[0].coroutine(
        description="write a report",
        subagent_slug="worker",
        runtime=SimpleNamespace(tool_call_id="tool-1", state={}, config={}),
    )

    assert isinstance(result, Command)
    assert result.update["messages"][0].content == "> 子智能体线程 ID: child-thread\n\n---\n\nchild boom"
    assert result.update["subagent_runs"][0]["status"] == "failed"
    assert result.update["subagent_runs"][0]["error"] == "child boom"


@pytest.mark.asyncio
async def test_task_tool_reports_running_subagent_after_wait_timeout(monkeypatch) -> None:
    """等待超时后任务工具报告子智能体仍在运行，避免宣称任务已完成。"""
    captured = {}
    _patch_task_start_and_await(monkeypatch, captured, status="running", output="", wait_timeout=True)

    middleware = CopiaClawSubAgentMiddleware(
        parent_context=SimpleNamespace(
            thread_id="parent-thread",
            runtime_scope_id="parent-thread",
            workdir_path="projects/11111111-1111-4111-8111-111111111111",
            uid="user-1",
            run_id="parent-run",
            model="",
        ),
        subagents=[
            SimpleNamespace(
                slug="worker",
                name="Worker",
                description="work on scoped tasks",
                backend_id=SUB_AGENT_BACKEND_ID,
                config_json={},
            )
        ],
    )

    result = await middleware.tools[0].coroutine(
        description="write a long report",
        subagent_slug="worker",
        runtime=SimpleNamespace(tool_call_id="tool-1", state={}, config={}),
    )

    assert isinstance(result, Command)
    content = result.update["messages"][0].content
    assert "子智能体仍在运行" in content
    assert "run_id: child-run" in content
    assert "不要把当前结果视为任务已完成" in content
    assert "子智能体已完成任务" not in content
    assert result.update["subagent_runs"][0]["status"] == "running"


@pytest.mark.asyncio
async def test_task_tool_continues_existing_subagent_thread(monkeypatch) -> None:
    """传入已有 thread_id 时任务工具请求继续该子线程并回传相同子线程 ID。"""
    captured = {}
    _patch_task_start_and_await(monkeypatch, captured, output="continued done", thread_id="child-thread")

    middleware = CopiaClawSubAgentMiddleware(
        parent_context=SimpleNamespace(
            thread_id="parent-thread",
            runtime_scope_id="parent-thread",
            workdir_path="projects/11111111-1111-4111-8111-111111111111",
            uid="user-1",
            run_id="parent-run",
            model="",
        ),
        subagents=[
            SimpleNamespace(
                slug="worker.agent",
                name="Worker",
                description="work on scoped tasks",
                backend_id=SUB_AGENT_BACKEND_ID,
                config_json={},
            )
        ],
    )

    result = await middleware.tools[0].coroutine(
        description="continue the report",
        subagent_slug="worker.agent",
        runtime=SimpleNamespace(tool_call_id="tool-2", state={}, config={}),
        thread_id="child-thread",
    )

    assert isinstance(result, Command)
    assert result.update["messages"][0].content == "> 子智能体线程 ID: child-thread\n\n---\n\ncontinued done"
    assert captured["start"]["requested_thread_id"] == "child-thread"
    assert result.update["subagent_runs"][0]["child_thread_id"] == "child-thread"


@pytest.mark.asyncio
async def test_task_tool_rejects_invalid_continuation_thread(monkeypatch) -> None:
    """继续未知子线程时任务工具把服务校验错误作为普通工具结果返回。"""
    class _SubagentRunService:
        """启动时抛出线程不可继续的服务校验错误。"""
        def __init__(self, db):
            """忽略数据库会话，保持构造接口兼容。"""
            del db

        async def start(self, **kwargs):
            """模拟服务拒绝未知子线程继续。"""
            raise ValueError(f"无法继续子智能体线程 {kwargs['requested_thread_id']}：当前对话中没有找到对应的运行记录")

    _patch_session(monkeypatch)

    _patch_subagent_run_service(monkeypatch, _SubagentRunService)
    middleware = CopiaClawSubAgentMiddleware(
        parent_context=SimpleNamespace(
            thread_id="parent-thread",
            runtime_scope_id="parent-thread",
            workdir_path="projects/11111111-1111-4111-8111-111111111111",
            uid="user-1",
            run_id="parent-run",
        ),
        subagents=[
            SimpleNamespace(
                slug="worker",
                name="Worker",
                description="work on scoped tasks",
                backend_id=SUB_AGENT_BACKEND_ID,
                config_json={},
            )
        ],
    )

    unknown_thread_id = "opaque-child-thread"
    runtime = SimpleNamespace(tool_call_id="tool-2", state={}, config={})
    result = await middleware.tools[0].coroutine(
        description="continue",
        subagent_slug="worker",
        runtime=runtime,
        thread_id=unknown_thread_id,
    )

    assert result == f"无法继续子智能体线程 {unknown_thread_id}：当前对话中没有找到对应的运行记录"


@pytest.mark.asyncio
async def test_subagent_start_creates_child_run_and_enqueues(monkeypatch) -> None:
    """subagent_start 创建后台子 Run，传入结构化输入消息并输出含事件 URL 的启动载荷。"""
    captured: dict[str, object] = {}

    class _SubagentRunService:
        """返回新建子 Run 与线程关系，并记录启动参数。"""
        def __init__(self, db):
            """记录数据库会话到捕获字典。"""
            captured["db"] = db

        async def start(self, **kwargs):
            """生成确定性子线程 ID，返回新建 Run、创建标记与线程关系。"""
            captured["start"] = kwargs
            child_thread_id = make_child_thread_id("parent-thread", "worker", "tool-async")
            return SimpleNamespace(
                run=_subagent_run(status="pending", thread_id=child_thread_id),
                created=True,
                continuing=False,
                relation=SimpleNamespace(id=77, child_thread_id=child_thread_id),
            )

    _patch_session(monkeypatch)
    _patch_subagent_run_service(monkeypatch, _SubagentRunService)

    middleware = _async_tool_middleware(model="provider:parent-model")
    runtime = SimpleNamespace(tool_call_id="tool-async", state={}, config={})
    tool = next(item for item in middleware.tools if item.name == "subagent_start")

    result = await tool.coroutine(
        description="run in background",
        subagent_slug="worker",
        runtime=runtime,
    )

    child_thread_id = make_child_thread_id("parent-thread", "worker", "tool-async")
    assert isinstance(result, Command)
    payload = json.loads(result.update["messages"][0].content)
    assert payload["status"] == "started"
    assert payload["run_id"] == "child-run"
    assert payload["thread_id"] == child_thread_id
    assert payload["events_url"] == "/api/agent/runs/child-run/events"
    assert payload["subagent_thread_relation_id"] == 77
    assert captured["start"]["uid"] == "user-1"
    assert captured["start"]["created_by_run_id"] == "parent-run"
    assert isinstance(captured["start"]["input_message"], AgentRunInputMessage)
    assert captured["start"]["input_message"].content == "run in background"
    assert captured["start"]["input_message"].raw_message()["type"] == "human"
    assert captured["start"]["input_message"].raw_message()["content"] == "run in background"
    assert "description" not in captured["start"]
    assert captured["start"]["requested_thread_id"] is None
    assert captured["start"]["model_spec"] == "provider:parent-model"
    assert result.update["subagent_runs"][0]["child_thread_id"] == child_thread_id
    assert result.update["subagent_runs"][0]["run_id"] == "child-run"


@pytest.mark.asyncio
async def test_subagent_start_replay_reuses_existing_run_without_file_checkpoint(monkeypatch) -> None:

    """重复启动重放时服务返回已有 Run，工具输出 existing 状态且不依赖文件 checkpoint。"""
    class _SubagentRunService:
        """模拟启动重放命中已有子 Run。"""
        def __init__(self, db):
            """忽略数据库会话，保持构造接口兼容。"""
            del db

        async def start(self, **kwargs):
            """返回已有 Run、created=False 与线程关系，模拟幂等重放。"""
            run = _subagent_run(status="pending")
            return SimpleNamespace(
                run=run,
                created=False,
                continuing=False,
                relation=SimpleNamespace(id=77, child_thread_id=run.conversation_thread_id),
            )

    _patch_session(monkeypatch)

    _patch_subagent_run_service(monkeypatch, _SubagentRunService)

    tool = next(item for item in _async_tool_middleware().tools if item.name == "subagent_start")
    result = await tool.coroutine(
        description="replayed task",
        subagent_slug="worker",
        runtime=SimpleNamespace(tool_call_id="tool-async", state={}, config={}),
    )

    assert json.loads(result.update["messages"][0].content)["status"] == "existing"


@pytest.mark.asyncio
async def test_subagent_status_returns_terminal_result(monkeypatch) -> None:
    """subagent_status 在子 Run 终态时同时返回进度与最终结果，并输出绑定资源 URL。"""
    captured: dict[str, object] = {}

    class _SubagentRunService:
        """返回指定终态子 Run 并记录查询范围。"""
        def __init__(self, db):
            """记录数据库会话到捕获字典。"""
            captured["db"] = db

        async def get_run_for_creator(self, **kwargs):
            """记录查询范围并返回已完成子 Run。"""
            captured["get_run_for_creator"] = kwargs
            return _subagent_run(status="completed")

    async def fake_get_agent_run_result(*, run_id: str, current_uid: str, db):
        """记录结果查询参数并返回固定终态结果。"""
        captured["get_agent_run_result"] = {"run_id": run_id, "current_uid": current_uid, "db": db}
        return {"status": "completed", "output": "final result"}

    async def fake_get_agent_run_progress(run_id: str):
        """记录进度查询并返回固定事件序列。"""
        captured["get_agent_run_progress"] = run_id
        return {
            "last_seq": "3-0",
            "messages": [{"seq": "3-0", "kind": "assistant_message", "message_id": "msg-1", "content": "working"}],
        }

    _patch_session(monkeypatch)
    _patch_subagent_run_service(monkeypatch, _SubagentRunService)
    monkeypatch.setattr(agent_run_service, "get_agent_run_result", fake_get_agent_run_result)
    monkeypatch.setattr(agent_run_service, "get_agent_run_progress", fake_get_agent_run_progress)

    tool = next(item for item in _async_tool_middleware().tools if item.name == "subagent_status")
    result = await tool.coroutine(run_id="child-run", runtime=SimpleNamespace(tool_call_id="status-call"))

    assert isinstance(result, Command)
    payload = json.loads(result.update["messages"][0].content)
    assert payload["status"] == "completed"
    assert payload["progress"]["messages"][0]["content"] == "working"
    assert payload["result"]["output"] == "final result"
    assert captured["get_agent_run_progress"] == "child-run"
    assert captured["get_run_for_creator"] == {
        "uid": "user-1",
        "created_by_run_id": "parent-run",
        "run_id": "child-run",
    }
    assert captured["get_agent_run_result"]["current_uid"] == "user-1"
    assert result.update["subagent_runs"] == [
        {
            "id": "tool-async",
            "run_id": "child-run",
            "subagent_slug": "worker",
            "subagent_name": "Worker",
            "child_thread_id": "child-thread",
            "status": "completed",
            "events_url": "/api/agent/runs/child-run/events",
            "result_url": "/api/agent/runs/child-run/result",
        }
    ]


@pytest.mark.asyncio
async def test_subagent_status_returns_progress_for_running_run(monkeypatch) -> None:
    """子 Run 仍在运行时只返回进度事件，不读取终态结果。"""
    captured: dict[str, object] = {}

    class _SubagentRunService:
        """返回运行中的子 Run 并记录查询范围。"""
        def __init__(self, db):
            """记录数据库会话到捕获字典。"""
            captured["db"] = db

        async def get_run_for_creator(self, **kwargs):
            """记录查询范围并返回运行中子 Run。"""
            captured["get_run_for_creator"] = kwargs
            return _subagent_run(status="running")

    async def fake_get_agent_run_result(**kwargs):
        """运行中状态不应调用终态结果读取，调用即失败。"""
        raise AssertionError(f"running status should not load terminal result: {kwargs}")

    async def fake_get_agent_run_progress(run_id: str):
        """记录进度查询并返回工具调用与助手消息进度。"""
        captured["get_agent_run_progress"] = run_id
        return {
            "last_seq": "9-0",
            "messages": [
                {"seq": "8-0", "kind": "tool_call", "tool_call_id": "call-1", "content": "调用工具 read_file"},
                {"seq": "9-0", "kind": "assistant_message", "message_id": "msg-2", "content": "正在整理结果"},
            ],
        }

    _patch_session(monkeypatch)
    _patch_subagent_run_service(monkeypatch, _SubagentRunService)
    monkeypatch.setattr(agent_run_service, "get_agent_run_result", fake_get_agent_run_result)
    monkeypatch.setattr(agent_run_service, "get_agent_run_progress", fake_get_agent_run_progress)

    tool = next(item for item in _async_tool_middleware().tools if item.name == "subagent_status")
    result = await tool.coroutine(run_id="child-run", runtime=SimpleNamespace(tool_call_id="status-call"))

    payload = json.loads(result.update["messages"][0].content)
    assert payload["status"] == "running"
    assert "result" not in payload
    assert payload["progress"]["last_seq"] == "9-0"
    assert [item["content"] for item in payload["progress"]["messages"]] == ["调用工具 read_file", "正在整理结果"]
    assert captured["get_run_for_creator"] == {
        "uid": "user-1",
        "created_by_run_id": "parent-run",
        "run_id": "child-run",
    }


@pytest.mark.asyncio
async def test_subagent_cancel_and_await_use_parent_run_scope(monkeypatch) -> None:
    """subagent_cancel 与 subagent_await 先按父 Run 作用域验证子 Run，再以当前用户请求取消或等待。"""
    captured: dict[str, object] = {"loads": []}

    async def fake_get_verified_subagent_run(self, *, run_id: str, uid: str, created_by_run_id: str):
        """记录每次验证范围并返回已完成子 Run。"""
        del self
        captured["loads"].append(
            {
                "run_id": run_id,
                "uid": uid,
                "created_by_run_id": created_by_run_id,
            }
        )
        return _subagent_run(status="completed")

    async def fake_request_cancel_agent_run(*, run_id: str, current_uid: str, db):
        """记录取消请求参数并返回取消中子 Run。"""
        captured["cancel"] = {"run_id": run_id, "current_uid": current_uid, "db": db}
        return _subagent_run(status="cancelling")

    async def fake_await_agent_run_result(*, run_id: str, current_uid: str):
        """记录等待参数并返回固定终态结果。"""
        captured["await"] = {"run_id": run_id, "current_uid": current_uid}
        return {"status": "completed", "output": "awaited result"}

    _patch_session(monkeypatch)
    monkeypatch.setattr(CopiaClawSubAgentMiddleware, "_get_verified_subagent_run", fake_get_verified_subagent_run)
    monkeypatch.setattr(agent_run_service, "request_cancel_agent_run", fake_request_cancel_agent_run)
    monkeypatch.setattr(agent_run_service, "await_agent_run_result", fake_await_agent_run_result)

    tools = {item.name: item for item in _async_tool_middleware().tools}

    cancel_result = await tools["subagent_cancel"].coroutine(
        run_id="child-run",
        runtime=SimpleNamespace(tool_call_id="cancel-call"),
    )
    cancel_payload = json.loads(cancel_result.update["messages"][0].content)
    assert cancel_payload["status"] == "cancelling"
    assert captured["cancel"]["current_uid"] == "user-1"

    await_result = await tools["subagent_await"].coroutine(
        run_id="child-run",
        runtime=SimpleNamespace(tool_call_id="await-call"),
    )
    await_payload = json.loads(await_result.update["messages"][0].content)
    assert await_payload["result"]["output"] == "awaited result"
    assert captured["await"] == {"run_id": "child-run", "current_uid": "user-1"}
    assert captured["loads"]
    assert all(
        load == {"run_id": "child-run", "uid": "user-1", "created_by_run_id": "parent-run"}
        for load in captured["loads"]
    )


@pytest.mark.asyncio
async def test_subagent_await_reports_timeout_when_run_is_still_active(monkeypatch) -> None:
    """子 Run 仍活跃导致等待超时时，工具返回运行中状态与超时提示而非失败。"""
    captured: dict[str, object] = {"loads": []}

    async def fake_get_verified_subagent_run(self, *, run_id: str, uid: str, created_by_run_id: str):
        """记录验证范围并返回运行中的子 Run。"""
        del self
        captured["loads"].append(
            {
                "run_id": run_id,
                "uid": uid,
                "created_by_run_id": created_by_run_id,
            }
        )
        return _subagent_run(status="running")

    async def fake_await_agent_run_result(*, run_id: str, current_uid: str):
        """记录等待参数并抛出携带运行中结果的等待超时。"""
        captured["await"] = {"run_id": run_id, "current_uid": current_uid}
        raise agent_run_service.AgentRunWaitTimeout(
            {"status": "running", "agent_run_id": run_id, "thread_id": "child-thread", "output": ""}
        )

    _patch_session(monkeypatch)
    monkeypatch.setattr(CopiaClawSubAgentMiddleware, "_get_verified_subagent_run", fake_get_verified_subagent_run)
    monkeypatch.setattr(agent_run_service, "await_agent_run_result", fake_await_agent_run_result)

    result = await {item.name: item for item in _async_tool_middleware().tools}["subagent_await"].coroutine(
        run_id="child-run",
        runtime=SimpleNamespace(tool_call_id="await-call"),
    )

    payload = json.loads(result.update["messages"][0].content)
    assert payload["status"] == "running"
    assert payload["wait_timed_out"] is True
    assert payload["message"] == "子智能体仍在运行，等待最终结果超时；请稍后继续查询。"
    assert payload["result"]["status"] == "running"
    assert captured["await"] == {"run_id": "child-run", "current_uid": "user-1"}
    assert len(captured["loads"]) == 2
