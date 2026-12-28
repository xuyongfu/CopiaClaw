"""沙盒后端组件的测试。"""

from __future__ import annotations

import base64
import gc
import hashlib
import json
import subprocess
import threading
import weakref
from types import MethodType, SimpleNamespace

import pytest
import copiaclaw.agents.backends.sandbox.backend as sandbox_backend_module
from deepagents.backends import CompositeBackend
from deepagents.backends.protocol import ExecuteResponse, GlobResult, GrepResult, ReadResult
from deepagents.backends.sandbox import MAX_BINARY_BYTES
from langchain_core.messages import ToolMessage
from langgraph.prebuilt.tool_node import ToolRuntime
from copiaclaw.agents.backends.composite import (
    create_agent_composite_backend,
    create_agent_filesystem_middleware,
    sync_agent_context_skills,
)
from copiaclaw.agents.backends.sandbox import ProvisionerSandboxProvider, sandbox_id_for_thread
from copiaclaw.agents.backends.sandbox.backend import ProvisionerSandboxBackend
from copiaclaw.agents.backends.sandbox.provider import SandboxIdentityMismatchError
from copiaclaw.agents.middlewares.skills import SkillsMiddleware
from copiaclaw.agents.backends.paths import workdir_runtime_paths

WORKDIR_RELATIVE_PATH = "projects/11111111-1111-4111-8111-111111111111"
WORKDIR_PATH = "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111"
VIRTUAL_PATH_LARGE_TOOL_RESULTS, VIRTUAL_PATH_CONVERSATION_HISTORY = workdir_runtime_paths(WORKDIR_PATH)


class _OwnedAsyncHttpClient:
    """模拟拥有生命周期的异步 HTTP 客户端，用于验证关闭行为。"""
    def __init__(self):
        """初始化未关闭状态。"""
        self.closed = False

    async def __aenter__(self):
        """返回自身作为异步上下文客户端。"""
        return self

    async def __aexit__(self, *_args):
        """退出上下文时标记客户端已关闭。"""
        self.closed = True


def _install_async_file_client(monkeypatch, backend, file_client):
    """注入模拟 provider 与受控异步 HTTP 客户端，以便测试异步文件读取。"""
    backend._provider = SimpleNamespace(get=lambda *_args, **_kwargs: SimpleNamespace(sandbox_url="http://sandbox"))
    http_client = _OwnedAsyncHttpClient()
    monkeypatch.setattr(sandbox_backend_module.httpx, "AsyncClient", lambda **_kwargs: http_client)

    def build_async_client(_url, owning_http_client):
        """校验复用受控 HTTP 客户端并返回带指定文件接口的占位客户端。"""
        assert owning_http_client is http_client
        return SimpleNamespace(file=file_client)

    monkeypatch.setattr(backend, "_build_async_client", build_async_client)
    return http_client


def _runtime(
    *,
    thread_id: str | None = "thread-1",
    uid: str | None = "user-1",
):
    """构造带线程、用户与工作目录配置的最小运行时上下文。"""
    configurable = (
        {
            "thread_id": thread_id,
            "runtime_scope_id": thread_id,
            "workdir_relative_path": WORKDIR_RELATIVE_PATH,
            "workdir_path": WORKDIR_PATH,
            "uid": uid,
        }
        if thread_id and uid
        else {}
    )
    return SimpleNamespace(
        config={"configurable": configurable},
        context=SimpleNamespace(
            uid=uid,
            thread_id=thread_id,
            runtime_scope_id=thread_id,
            workdir_relative_path=WORKDIR_RELATIVE_PATH if thread_id and uid else None,
            workdir_path=WORKDIR_PATH if thread_id and uid else None,
        ),
    )


def _make_provider(client) -> ProvisionerSandboxProvider:
    """绕过 __init__ 构造注入假客户端的 ProvisionerSandboxProvider 供单元测试使用。"""
    provider = ProvisionerSandboxProvider.__new__(ProvisionerSandboxProvider)
    provider._client = client
    provider._lock = threading.Lock()
    provider._thread_locks = {}
    provider._connections = {}
    provider._last_touch_at = {}
    provider._touch_interval_seconds = 30
    return provider


def test_create_agent_composite_backend_uses_sandbox_filesystem(monkeypatch):
    """验证组合后端默认路由到可创建 Sandbox 文件系统，产物根目录指向 workdir 下的 outputs。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())

    backend = create_agent_composite_backend(_runtime().context)

    assert isinstance(backend.default, ProvisionerSandboxBackend)
    assert backend.default._create_if_missing is True
    assert backend.routes == {}
    assert backend.artifacts_root == f"{WORKDIR_PATH}/outputs"


def test_create_agent_composite_backend_derives_virtual_workdir_from_relative_path(monkeypatch):
    """验证虚拟工作目录由相对路径推导，忽略上下文中的过时 workdir_path。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    context = _runtime().context
    context.workdir_path = "/home/gem/user-data/projects/stale"

    backend = create_agent_composite_backend(context)

    assert backend.artifacts_root == f"{WORKDIR_PATH}/outputs"


def test_sandbox_provider_release_deletes_sandbox_and_clears_cache():
    """验证 release 按缓存 generation 删除 Sandbox，并清理连接与最近 touch 缓存。"""
    deleted: list[tuple[str, str | None]] = []
    provider = object.__new__(ProvisionerSandboxProvider)
    provider._lock = threading.Lock()
    provider._thread_locks = {}
    provider._connections = {}
    provider._last_touch_at = {}
    provider._client = SimpleNamespace(
        delete=lambda sandbox_id, *, expected_generation=None: deleted.append((sandbox_id, expected_generation))
    )
    connection = SimpleNamespace(
        sandbox_id="sandbox-1",
        workdir_path=None,
        generation="generation-1",
    )
    cache_key = "user-1::thread-1"
    provider._connections[cache_key] = connection
    provider._last_touch_at[cache_key] = 1.0

    provider.release("thread-1", uid="user-1")

    assert deleted == [("sandbox-1", "generation-1")]
    assert cache_key not in provider._connections
    assert cache_key not in provider._last_touch_at


def test_sandbox_provider_discards_unused_thread_locks():
    """验证无线程持有时弱引用线程锁可被回收，且相同键复用同一锁实例。"""
    provider = object.__new__(ProvisionerSandboxProvider)
    provider._lock = threading.Lock()
    provider._thread_locks = weakref.WeakValueDictionary()

    lock = provider._thread_lock("user-1::thread-1")
    lock_ref = weakref.ref(lock)
    assert provider._thread_lock("user-1::thread-1") is lock

    del lock
    gc.collect()

    assert lock_ref() is None
    assert not provider._thread_locks


def test_sandbox_provider_waiter_keeps_shared_thread_lock_alive():
    """验证等待线程仍持有线程锁时弱引用锁保持存活，释放后可正常继续。"""
    provider = object.__new__(ProvisionerSandboxProvider)
    provider._lock = threading.Lock()
    provider._thread_locks = weakref.WeakValueDictionary()
    cache_key = "user-1::thread-1"
    first_lock = provider._thread_lock(cache_key)
    waiter_ready = threading.Event()
    waiter_acquired = threading.Event()

    def wait_for_lock() -> None:
        """在等待线程中获取共享线程锁并设置事件标记。"""
        waiting_lock = provider._thread_lock(cache_key)
        assert waiting_lock is first_lock
        waiter_ready.set()
        with waiting_lock:
            waiter_acquired.set()

    first_lock.acquire()
    waiter = threading.Thread(target=wait_for_lock)
    waiter.start()
    assert waiter_ready.wait(timeout=1)
    assert provider._thread_lock(cache_key) is first_lock
    assert not waiter_acquired.is_set()

    first_lock.release()
    waiter.join(timeout=1)

    assert waiter_acquired.is_set()


@pytest.mark.parametrize("clear_cache_on_delete_failure", [False, True])
def test_sandbox_provider_release_on_delete_failure(clear_cache_on_delete_failure):
    """验证删除失败时向上抛出错误，并按参数决定是否清除本地缓存。"""
    provider = object.__new__(ProvisionerSandboxProvider)
    provider._lock = threading.Lock()
    provider._thread_locks = {}
    provider._connections = {}
    provider._last_touch_at = {}

    def fail_delete(_sandbox_id, *, expected_generation=None):
        """模拟删除 Sandbox 失败。"""
        _ = expected_generation
        raise RuntimeError("delete failed")

    provider._client = SimpleNamespace(delete=fail_delete)
    connection = SimpleNamespace(
        sandbox_id="sandbox-1",
        workdir_path=None,
        generation="generation-1",
    )
    cache_key = "user-1::thread-1"
    provider._connections[cache_key] = connection
    provider._last_touch_at[cache_key] = 1.0

    with pytest.raises(RuntimeError, match="delete failed"):
        provider.release(
            "thread-1",
            uid="user-1",
            clear_cache_on_delete_failure=clear_cache_on_delete_failure,
        )

    if clear_cache_on_delete_failure:
        assert cache_key not in provider._connections
        assert cache_key not in provider._last_touch_at
    else:
        assert provider._connections[cache_key] is connection
        assert provider._last_touch_at[cache_key] == 1.0


@pytest.mark.asyncio
async def test_sync_agent_context_skills_projects_all_user_authorized_skills(monkeypatch):
    """Run 初始化应同步用户授权的全部 Skill，不将选中集合作为文件权限。"""
    calls = []

    async def refresh_user_skill_projection_async(uid):
        """记录同步调用并返回包含未选中 Skill 的投影映射。"""
        calls.append(uid)
        return {
            "worker-skill": "/tmp/worker-skill",
            "authorized-unselected": "/tmp/authorized-unselected",
        }

    monkeypatch.setattr(
        "copiaclaw.agents.backends.composite.refresh_user_skill_projection_async",
        refresh_user_skill_projection_async,
    )
    context = SimpleNamespace(
        thread_id="child-thread",
        runtime_scope_id="parent-thread",
        workdir_relative_path=WORKDIR_RELATIVE_PATH,
        workdir_path=WORKDIR_PATH,
        uid="user-1",
    )

    await sync_agent_context_skills(context)

    assert calls == ["user-1"]


def test_create_agent_composite_backend_requires_thread_id():
    """验证缺少 thread_id 时创建组合后端被拒绝。"""
    with pytest.raises(ValueError, match="thread_id is required"):
        create_agent_composite_backend(_runtime(thread_id=None).context)


def test_create_agent_filesystem_middleware_uses_context_scope(monkeypatch):
    """验证文件系统中间件按 runtime_scope_id 而非子线程 ID 绑定 Sandbox 线程。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    context = SimpleNamespace(
        thread_id="child-thread",
        runtime_scope_id="parent-thread",
        workdir_relative_path=WORKDIR_RELATIVE_PATH,
        workdir_path=WORKDIR_PATH,
        uid="user-1",
    )

    middleware = create_agent_filesystem_middleware(
        backend=create_agent_composite_backend(context),
    )

    assert middleware.backend.default._thread_id == "parent-thread"


def test_context_backend_construction_does_not_sync_skill_projection(monkeypatch, tmp_path) -> None:
    """每轮模型调用重建 backend 时不得扫描或复制 Skill。"""
    from copiaclaw.agents.skills import service as skill_service

    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    monkeypatch.setenv("COPIACLAW_USER_DATA_DIR", str(tmp_path / "threads"))
    source_dir = tmp_path / "source" / "shared-skill"
    source_dir.mkdir(parents=True)
    (source_dir / "SKILL.md").write_text("# Shared", encoding="utf-8")
    context = SimpleNamespace(
        thread_id="thread-1",
        runtime_scope_id="thread-1",
        workdir_relative_path=WORKDIR_RELATIVE_PATH,
        workdir_path=WORKDIR_PATH,
        uid="user-1",
    )

    create_agent_composite_backend(context)
    create_agent_composite_backend(context)

    user_skill = skill_service.get_user_skills_root_dir("user-1") / "shared-skill"
    assert not user_skill.exists()


def test_create_agent_filesystem_middleware_uses_outputs_for_internal_artifacts() -> None:
    """验证中间件的中转产物前缀与路径均落在 outputs 下的运行期目录。"""
    class _Backend:
        """提供最小占位后端。"""
        pass

    middleware = create_agent_filesystem_middleware(
        500,
        backend=CompositeBackend(default=_Backend(), routes={}, artifacts_root=f"{WORKDIR_PATH}/outputs"),
    )

    assert middleware._tool_token_limit_before_evict == 500
    assert middleware._large_tool_results_prefix == VIRTUAL_PATH_LARGE_TOOL_RESULTS
    assert middleware._conversation_history_prefix == VIRTUAL_PATH_CONVERSATION_HISTORY


def test_filesystem_middleware_evicts_large_non_read_file_tool_result() -> None:
    """验证非内建读取工具的超大结果被写入大结果文件路径并在消息中替换为引用。"""
    class _Backend:
        """记录写入内容以断言大结果落盘位置。"""
        def __init__(self):
            """初始化写入记录。"""
            self.writes: list[tuple[str, str]] = []

        def write(self, path: str, content: str):
            """记录路径与内容并返回成功结果。"""
            self.writes.append((path, content))
            return SimpleNamespace(error=None, path=path)

    backend = _Backend()
    middleware = create_agent_filesystem_middleware(
        1,
        backend=CompositeBackend(default=backend, routes={}, artifacts_root=f"{WORKDIR_PATH}/outputs"),
    )
    request = SimpleNamespace(tool_call={"name": "query_kb"}, runtime=SimpleNamespace())
    content = "BEGIN\n" + ("middle\n" * 5000) + "END"

    result = middleware.wrap_tool_call(
        request,
        lambda _: ToolMessage(content=content, name="query_kb", tool_call_id="call-kb"),
    )

    assert backend.writes == [(f"{VIRTUAL_PATH_LARGE_TOOL_RESULTS}/call-kb", content)]
    assert isinstance(result, ToolMessage)
    assert len(result.content) < len(content)
    assert f"{VIRTUAL_PATH_LARGE_TOOL_RESULTS}/call-kb" in result.content


def test_filesystem_middleware_keeps_builtin_fs_tool_result_inline() -> None:
    """0.7 上游语义：内建文件工具自带截断（分页/max_count），不再做结果 eviction。"""

    class _Backend:
        """记录写入以断言内建文件工具结果不被驱逐。"""
        def __init__(self):
            """初始化写入记录。"""
            self.writes: list[tuple[str, str]] = []

        def write(self, path: str, content: str):
            """记录路径与内容并返回成功结果。"""
            self.writes.append((path, content))
            return SimpleNamespace(error=None, path=path)

    backend = _Backend()
    middleware = create_agent_filesystem_middleware(
        1,
        backend=CompositeBackend(default=backend, routes={}, artifacts_root=f"{WORKDIR_PATH}/outputs"),
    )
    content = "BEGIN\n" + ("middle\n" * 5000) + "END"

    for tool_name in ("grep", "glob", "ls", "edit_file", "write_file"):
        request = SimpleNamespace(tool_call={"name": tool_name}, runtime=SimpleNamespace())
        result = middleware.wrap_tool_call(
            request,
            lambda _: ToolMessage(content=content, name=tool_name, tool_call_id=f"call-{tool_name}"),
        )
        assert result.content == content

    assert backend.writes == []


def test_filesystem_middleware_keeps_read_file_result_inline_to_avoid_evict_loop() -> None:
    """验证 read_file 结果保持内联，避免读取大结果文件触发重复驱逐循环。"""
    class _Backend:
        """记录写入以断言 read_file 结果不被落盘。"""
        def __init__(self):
            """初始化写入记录。"""
            self.writes: list[tuple[str, str]] = []

        def write(self, path: str, content: str):
            """记录路径与内容并返回成功结果。"""
            self.writes.append((path, content))
            return SimpleNamespace(error=None)

    backend = _Backend()
    middleware = create_agent_filesystem_middleware(
        1,
        backend=CompositeBackend(default=backend, routes={}, artifacts_root=f"{WORKDIR_PATH}/outputs"),
    )
    request = SimpleNamespace(tool_call={"name": "read_file"}, runtime=SimpleNamespace())
    content = "x" * 100

    result = middleware.wrap_tool_call(
        request,
        lambda _: ToolMessage(content=content, name="read_file", tool_call_id="call-read"),
    )

    assert backend.writes == []
    assert result.content == content


def test_filesystem_middleware_keeps_kb_document_result_inline() -> None:
    """验证知识库文档读取工具结果保持内联，不落盘驱逐。"""
    class _Backend:
        """记录写入以断言知识库文档结果不被落盘。"""
        def __init__(self):
            """初始化写入记录。"""
            self.writes: list[tuple[str, str]] = []

        def write(self, path: str, content: str):
            """记录路径与内容并返回成功结果。"""
            self.writes.append((path, content))
            return SimpleNamespace(error=None)

    backend = _Backend()
    middleware = create_agent_filesystem_middleware(
        1,
        backend=CompositeBackend(default=backend, routes={}, artifacts_root=f"{WORKDIR_PATH}/outputs"),
    )
    request = SimpleNamespace(tool_call={"name": "open_kb_document"}, runtime=SimpleNamespace())
    content = "x" * 100

    result = middleware.wrap_tool_call(
        request,
        lambda _: ToolMessage(content=content, name="open_kb_document", tool_call_id="call-kb"),
    )

    assert backend.writes == []
    assert result.content == content


def test_filesystem_middleware_tool_allowlist_excludes_delete() -> None:
    """验证文件系统工具白名单排除 delete，同时保留核心读写与执行工具。"""
    class _Backend:
        """提供最小占位后端。"""
        pass

    middleware = create_agent_filesystem_middleware(
        backend=CompositeBackend(default=_Backend(), routes={}, artifacts_root=f"{WORKDIR_PATH}/outputs"),
    )

    tool_names = {tool.name for tool in middleware.tools}
    assert "delete" not in tool_names
    assert {"ls", "read_file", "write_file", "edit_file", "glob", "grep", "execute"} <= tool_names


def test_official_composite_glob_only_searches_routes_from_root() -> None:
    """验证官方组合后端在非根路径 glob 时只搜索默认后端，不触碰路由。"""
    class _Backend:
        """记录 glob 调用并返回匹配文件。"""
        def __init__(self, name: str):
            """初始化名称与调用记录。"""
            self.name = name
            self.calls: list[tuple[str, str]] = []

        def glob(self, pattern: str, path: str = "/") -> GlobResult:
            """记录 pattern 与 path 并返回带名称的匹配结果。"""
            self.calls.append((pattern, path))
            return GlobResult(matches=[{"path": f"{path.rstrip('/')}/{self.name}.md"}])

    default = _Backend("default")
    routed = _Backend("skill")
    backend = CompositeBackend(default=default, routes={"/skills/": routed})

    result = backend.glob("**/*.md", path="/home/gem/user-data")

    assert result.error is None
    assert default.calls == [("**/*.md", "/home/gem/user-data")]
    assert routed.calls == []


def test_official_composite_root_glob_merges_routes_and_propagates_truncated() -> None:
    """验证根路径 glob 合并默认与路由结果，并传播任一后端的 truncated 标记。"""
    class _Backend:
        """返回固定匹配并按需标记截断。"""
        def __init__(self, name: str, *, truncated: bool = False):
            """初始化名称与截断标志。"""
            self.name = name
            self.truncated = truncated

        def glob(self, pattern: str, path: str | None = None) -> GlobResult:
            """返回以名称命名的匹配项并带上截断标记。"""
            return GlobResult(matches=[{"path": f"/{self.name}.md"}], truncated=self.truncated)

    default = _Backend("default")
    routed = _Backend("skill", truncated=True)
    backend = CompositeBackend(default=default, routes={"/skills/": routed})

    result = backend.glob("**/*.md", path="/")

    assert result.error is None
    assert [item["path"] for item in result.matches] == ["/default.md", "/skills/skill.md"]
    assert result.truncated is True


def test_skills_middleware_extracts_slug_for_new_paths() -> None:
    """验证 Skills 中间件声明新旧技能源路径并能从 SKILL.md 路径提取 skill slug。"""
    middleware = SkillsMiddleware()
    assert middleware.skills_sources_for_prompt == [
        "/home/gem/skills/",
        "/home/gem/user-data/agents/skills/",
    ]
    assert middleware._extract_skill_slug_from_skill_md_path("/home/gem/skills/demo-skill/SKILL.md") == "demo-skill"
    assert (
        middleware._extract_skill_slug_from_skill_md_path("/home/gem/user-data/agents/skills/personal-skill/SKILL.md")
        == "personal-skill"
    )


def test_sandbox_id_for_thread_is_stable():
    """验证线程 Sandbox ID 对同一线程稳定、不同线程不同且固定为 12 位。"""
    sid1 = sandbox_id_for_thread("thread-1")
    sid2 = sandbox_id_for_thread("thread-1")
    sid3 = sandbox_id_for_thread("thread-2")
    assert sid1 == sid2
    assert sid1 != sid3
    assert len(sid1) == 12


def test_provider_revalidates_runtime_generation_after_keepalive(monkeypatch) -> None:
    """验证 keepalive 间隔到达后 Provider 通过 discover 重新校验并刷新连接 generation 与 URL。"""
    class FakeClient:
        """首次创建 generation-1，discover 返回 generation-2。"""
        def create(self, sandbox_id, *_args, **kwargs):
            """返回首次创建的 Sandbox 记录。"""
            return SimpleNamespace(
                sandbox_id=sandbox_id,
                sandbox_url="http://sandbox/generation-1",
                generation="generation-1",
                workdir_path=kwargs["workdir_path"],
            )

        def touch(self, _sandbox_id):
            """声明 keepalive 成功。"""
            return True

        def discover(self, sandbox_id):
            """返回更新后的 generation 与 URL。"""
            return SimpleNamespace(
                sandbox_id=sandbox_id,
                sandbox_url="http://sandbox/generation-2",
                generation="generation-2",
                workdir_path="projects/11111111-1111-4111-8111-111111111111",
            )

    provider = _make_provider(FakeClient())
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.provider.load_user_agent_env", lambda _uid: {})
    provider.get(
        "root-thread",
        uid="user-1",
        workdir_path="projects/11111111-1111-4111-8111-111111111111",
        create_if_missing=True,
    )
    connection = next(iter(provider._connections.values()))
    provider._last_touch_at[connection.cache_key] = 0

    refreshed = provider.get("root-thread", uid="user-1", workdir_path="projects/11111111-1111-4111-8111-111111111111")

    assert refreshed is connection
    assert refreshed.generation == "generation-2"
    assert refreshed.sandbox_url == "http://sandbox/generation-2"


def test_provider_recreates_cross_process_deleted_generation_before_touch_interval(monkeypatch) -> None:
    """验证缓存尚新时仍会校验 generation，发现被跨进程删除后重新创建 Sandbox。"""
    created = 0

    class FakeClient:
        """每次 create 递增 generation，discover 表示 Sandbox 已不存在。"""
        def create(self, sandbox_id, *_args, **kwargs):
            """记录创建次数并返回递增 generation 的记录。"""
            nonlocal created
            created += 1
            return SimpleNamespace(
                sandbox_id=sandbox_id,
                sandbox_url=f"http://sandbox/generation-{created}",
                generation=f"generation-{created}",
                workdir_path=kwargs["workdir_path"],
            )

        def discover(self, _sandbox_id):
            """返回 None 表示 Sandbox 缺失。"""
            return None

        def touch(self, _sandbox_id):
            """断言新缓存不应走 keepalive touch。"""
            raise AssertionError("fresh cache must revalidate generation without keepalive touch")

    provider = _make_provider(FakeClient())
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.provider.load_user_agent_env", lambda _uid: {})
    provider.get(
        "root-thread",
        uid="user-1",
        workdir_path="projects/11111111-1111-4111-8111-111111111111",
        create_if_missing=True,
    )

    refreshed = provider.get(
        "root-thread",
        uid="user-1",
        workdir_path="projects/11111111-1111-4111-8111-111111111111",
        create_if_missing=True,
    )

    assert created == 2
    assert refreshed.generation == "generation-2"
    assert refreshed.sandbox_url == "http://sandbox/generation-2"


def test_provider_rejects_project_workdir_drift_after_keepalive(monkeypatch) -> None:
    """验证 keepalive 后 discover 返回的 workdir 漂移时拒绝复用并抛出身份不匹配错误。"""
    class FakeClient:
        """创建指定 workdir，discover 返回不同 workdir 的新 generation。"""
        def create(self, sandbox_id, *_args, **kwargs):
            """返回首次创建的 Sandbox 记录。"""
            return SimpleNamespace(
                sandbox_id=sandbox_id,
                sandbox_url="http://sandbox/generation-1",
                generation="generation-1",
                workdir_path=kwargs["workdir_path"],
            )

        def touch(self, _sandbox_id):
            """声明 keepalive 成功。"""
            return True

        def discover(self, sandbox_id):
            """返回 workdir 已变化的记录。"""
            return SimpleNamespace(
                sandbox_id=sandbox_id,
                sandbox_url="http://sandbox/generation-2",
                generation="generation-2",
                workdir_path="projects/22222222-2222-4222-8222-222222222222",
            )

    provider = _make_provider(FakeClient())
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.provider.load_user_agent_env", lambda _uid: {})
    provider.get(
        "root-thread",
        uid="user-1",
        workdir_path="projects/11111111-1111-4111-8111-111111111111",
        create_if_missing=True,
    )
    connection = next(iter(provider._connections.values()))
    provider._last_touch_at[connection.cache_key] = 0

    with pytest.raises(SandboxIdentityMismatchError, match="changed"):
        provider.get("root-thread", uid="user-1", workdir_path="projects/11111111-1111-4111-8111-111111111111")


def test_provider_rejects_rebinding_cached_runtime_to_another_workdir(monkeypatch) -> None:
    """验证同一运行时作用域不允许被重新绑定到不同 workdir，且不会触发第二次创建。"""
    created: list[str | None] = []

    class FakeClient:
        """记录创建时传入的 workdir。"""
        def create(self, sandbox_id, *_args, **kwargs):
            """记录 workdir 并返回占位 Sandbox 记录。"""
            created.append(kwargs["workdir_path"])
            return SimpleNamespace(
                sandbox_id=sandbox_id,
                sandbox_url="http://sandbox",
                generation="generation-1",
                workdir_path=kwargs["workdir_path"],
            )

    provider = _make_provider(FakeClient())
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.provider.load_user_agent_env", lambda _uid: {})
    provider.get(
        "root-thread",
        uid="user-1",
        workdir_path="projects/11111111-1111-4111-8111-111111111111",
        create_if_missing=True,
    )

    with pytest.raises(SandboxIdentityMismatchError, match="existing runtime scope"):
        provider.get(
            "root-thread",
            uid="user-1",
            workdir_path="projects/22222222-2222-4222-8222-222222222222",
            create_if_missing=True,
        )

    assert created == ["projects/11111111-1111-4111-8111-111111111111"]


def test_provider_release_uses_cached_generation() -> None:
    """验证 release 将缓存记录的 generation 作为删除前置条件传给 provisioner。"""
    deleted: list[tuple[str, str | None]] = []

    class FakeClient:
        """记录删除调用的 sandbox_id 与 expected_generation。"""
        def delete(self, sandbox_id, *, expected_generation=None):
            """记录删除参数。"""
            deleted.append((sandbox_id, expected_generation))

    provider = _make_provider(FakeClient())
    cache_key = "user-1::root-thread"
    provider._connections[cache_key] = SimpleNamespace(
        sandbox_id="sandbox-1",
        uid="user-1",
        workdir_path="projects/11111111-1111-4111-8111-111111111111",
        generation="generation-1",
    )

    provider.release("root-thread", uid="user-1", workdir_path="projects/11111111-1111-4111-8111-111111111111")

    assert deleted == [("sandbox-1", "generation-1")]


def test_provider_uses_distinct_sandbox_scope_for_different_uid(monkeypatch) -> None:
    """验证同一线程在不同 uid 下使用不同 Sandbox ID 与用户环境，避免跨用户共享。"""
    created = []

    class FakeClient:
        """记录创建参数并返回按 uid 区分的 Sandbox URL。"""
        def create(self, sandbox_id, thread_id, uid, env, **kwargs):
            """记录创建参数并返回占位记录。"""
            created.append((sandbox_id, thread_id, uid, env))
            return SimpleNamespace(
                sandbox_id=sandbox_id,
                sandbox_url=f"http://sandbox/{uid}",
                generation="generation-1",
                workdir_path=kwargs["workdir_path"],
            )

        def touch(self, _sandbox_id):
            """声明 keepalive 成功。"""
            return True

    provider = _make_provider(FakeClient())
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.provider.load_user_agent_env", lambda uid: {"A": uid})

    sandbox_1 = provider.get(
        "child-thread",
        uid="user-1",
        create_if_missing=True,
    )
    sandbox_2 = provider.get(
        "child-thread",
        uid="user-2",
        create_if_missing=True,
    )

    assert sandbox_1.sandbox_id != sandbox_2.sandbox_id
    assert created[0][2] == "user-1"
    assert created[1][2] == "user-2"


def test_provider_maps_external_uid_only_at_provisioner_filesystem_boundary(monkeypatch) -> None:
    """验证外部逻辑 uid 仅在 provisioner 文件系统边界映射为目录名，用户环境仍携带原始逻辑 uid。"""
    from copiaclaw.workspace.paths import workspace_uid_dirname

    calls = []

    class FakeClient:
        """记录 provisioner 收到的 uid 与用户环境。"""
        def create(self, sandbox_id, thread_id, uid, env, **kwargs):
            """记录创建参数并返回占位记录。"""
            calls.append((uid, env))
            return SimpleNamespace(
                sandbox_id=sandbox_id,
                sandbox_url="http://sandbox",
                generation="generation-1",
                workdir_path=kwargs["workdir_path"],
            )

        def touch(self, _sandbox_id):
            """声明 keepalive 成功。"""
            return True

    provider = _make_provider(FakeClient())
    logical_uid = "oidc:12345678-1234-1234-1234-123456789abc"
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.provider.load_user_agent_env", lambda uid: {"OWNER": uid})

    provider.get("thread-1", uid=logical_uid, create_if_missing=True)

    assert calls == [(workspace_uid_dirname(logical_uid), {"OWNER": logical_uid})]
    assert calls[0][0].startswith("uid-")
    assert ":" not in calls[0][0]


def test_provider_get_create_if_missing_ensures_expected_runtime_scope(monkeypatch) -> None:
    """验证 create_if_missing 时直接按期望线程 ID 创建 Sandbox，而不走 discover。"""
    calls = []

    class FakeClient:
        """记录 create 参数并断言 discover 不被调用。"""
        def create(self, sandbox_id, thread_id, uid, env, **kwargs):
            """记录创建参数并返回占位记录。"""
            calls.append((sandbox_id, thread_id, uid, env))
            return SimpleNamespace(
                sandbox_id=sandbox_id,
                sandbox_url="http://sandbox",
                generation="generation-1",
                workdir_path=kwargs["workdir_path"],
            )

        def discover(self, _sandbox_id):
            """断言 create_if_missing 路径不应发现已有 Sandbox。"""
            raise AssertionError("create_if_missing should ensure sandbox through provisioner create")

    provider = _make_provider(FakeClient())
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.provider.load_user_agent_env", lambda uid: {"A": uid})

    connection = provider.get(
        "child-thread",
        uid="user-1",
        create_if_missing=True,
    )

    sandbox_id = sandbox_id_for_thread("child-thread", uid="user-1")
    assert connection.sandbox_id == sandbox_id
    assert calls == [
        (
            sandbox_id,
            "child-thread",
            "user-1",
            {"A": "user-1"},
        )
    ]


def test_provider_can_create_sandbox_without_environment(monkeypatch) -> None:
    """验证 inherit_env=False 时不加载用户环境变量并传递空环境。"""
    calls = []

    class FakeClient:
        """记录传入环境与 inherit_env 标志。"""
        def create(self, sandbox_id, thread_id, uid, env, **kwargs):
            """记录环境参数并返回占位记录。"""
            calls.append((env, kwargs["inherit_env"]))
            return SimpleNamespace(
                sandbox_id=sandbox_id,
                sandbox_url="http://sandbox",
                generation="generation-1",
                workdir_path=kwargs["workdir_path"],
            )

    provider = _make_provider(FakeClient())
    monkeypatch.setattr(
        "copiaclaw.agents.backends.sandbox.provider.load_user_agent_env",
        lambda _uid: pytest.fail("隔离 Sandbox 不应加载用户环境变量"),
    )

    provider.get("remote-skill-test", uid="remote-skill-test", create_if_missing=True, inherit_env=False)

    assert calls == [({}, False)]


def test_provisioner_uses_runtime_scope_directly(monkeypatch) -> None:
    """验证 ProvisionerSandboxBackend 直接以自身线程 ID、uid 与工作目录参数向 Provider 获取 Sandbox。"""
    provider_calls = []

    class FakeProvider:
        """记录 Provider.get 的调用参数并返回占位连接。"""
        def get(self, thread_id, **kwargs):
            """记录 thread_id 与关键字参数并返回带 sandbox_url 的连接。"""
            provider_calls.append((thread_id, kwargs))
            return SimpleNamespace(sandbox_url="http://sandbox")

    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: FakeProvider())

    backend = ProvisionerSandboxBackend(
        thread_id="child-thread",
        uid="user-1",
    )
    backend._build_client = MethodType(lambda self, sandbox_url: SimpleNamespace(url=sandbox_url), backend)

    client = backend._get_client()

    assert client.url == "http://sandbox"
    assert provider_calls == [
        (
            "child-thread",
            {
                "uid": "user-1",
                "create_if_missing": True,
                "inherit_env": True,
                "workdir_path": None,
            },
        )
    ]


def test_provisioner_denies_reads_outside_allowed_roots(monkeypatch) -> None:
    """验证读取允许根目录之外的路径被拒绝并返回 permission denied。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(
        thread_id="thread-1", uid="user-1", workdir_path="projects/11111111-1111-4111-8111-111111111111"
    )

    result = backend.read("/etc/passwd")

    assert result.error == "permission denied for read on '/etc/passwd'"


def test_provisioner_rejects_skill_projection_writes(monkeypatch) -> None:
    """验证对 Skill 投影目录的 write/edit/upload 全部被拒绝。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")
    skill_path = "/home/gem/skills/demo/SKILL.md"

    assert "permission denied" in backend.write(skill_path, "content").error
    assert "permission denied" in backend.edit(skill_path, "old", "new").error
    assert backend.upload_files([(skill_path, b"content")])[0].error == "permission_denied"


def test_provisioner_allows_project_upload_writes(monkeypatch) -> None:
    """验证项目 uploads 目录写入与上传成功并落到目标路径。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(
        thread_id="thread-1", uid="user-1", workdir_path="projects/11111111-1111-4111-8111-111111111111"
    )
    written: list[str] = []

    def read_file(**kwargs):
        """模拟目标文件不存在以走新写入路径。"""
        del kwargs
        raise FileNotFoundError

    def write_file(**kwargs):
        """记录写入文件路径并返回成功。"""
        written.append(kwargs["file"])
        return SimpleNamespace(success=True, message=None)

    client = SimpleNamespace(file=SimpleNamespace(read_file=read_file, write_file=write_file))
    monkeypatch.setattr(backend, "_get_client", lambda: client)
    monkeypatch.setattr(backend, "_ensure_parent_directory", lambda _path: None)

    root = "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/uploads"
    write_result = backend.write(f"{root}/note.txt", "content")
    upload_result = backend.upload_files([(f"{root}/data.bin", b"content")])

    assert write_result.error is None
    assert upload_result[0].error is None
    assert written == [f"{root}/note.txt", f"{root}/data.bin"]


def test_provisioner_creates_write_parent_without_following_symlinks(monkeypatch) -> None:
    """验证创建写入父目录时以分段 O_NOFOLLOW 方式建目录，防止跟随符号链接。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")
    commands: list[str] = []

    def execute(command: str, **_kwargs):
        """记录执行命令并返回成功。"""
        commands.append(command)
        return SimpleNamespace(exit_code=0, output="")

    monkeypatch.setattr(backend, "execute", execute)

    backend._ensure_parent_directory(f"{WORKDIR_PATH}/outputs/reports/result.md")

    encoded = commands[0].split("b64decode('", 1)[1].split("')", 1)[0]
    script = base64.b64decode(encoded).decode()
    assert "('projects', '11111111-1111-4111-8111-111111111111', 'outputs', 'reports')" in script
    assert "os.O_NOFOLLOW" in script


def test_provisioner_rejects_parent_directory_symlink_failure(monkeypatch) -> None:
    """验证父目录创建遇到符号链接错误时转换为 PermissionError。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")
    monkeypatch.setattr(
        backend,
        "execute",
        lambda *_args, **_kwargs: SimpleNamespace(exit_code=1, output="Too many levels of symbolic links"),
    )

    with pytest.raises(PermissionError, match="symbolic links"):
        backend._ensure_parent_directory(f"{WORKDIR_PATH}/outputs/result.md")


def test_provisioner_allows_outputs_writes(monkeypatch) -> None:
    """验证 outputs 目录允许写入并返回正确路径。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")

    def _missing_file(path, offset=0, limit=None):
        """模拟待写文件不存在。"""
        raise FileNotFoundError

    monkeypatch.setattr(backend, "_read_binary", _missing_file)

    calls = []

    def _write_file(**kwargs):
        """记录写入参数并返回成功。"""
        calls.append(kwargs)
        return SimpleNamespace(success=True, message="")

    fake_client = SimpleNamespace(file=SimpleNamespace(write_file=_write_file))
    backend._get_client = MethodType(lambda self: fake_client, backend)
    backend._ensure_parent_directory = MethodType(lambda self, _path: None, backend)

    result = backend.write("/home/gem/user-data/outputs/report.md", "ok")

    assert result.error is None
    assert result.path == "/home/gem/user-data/outputs/report.md"
    assert calls[0]["file"] == "/home/gem/user-data/outputs/report.md"


def test_provisioner_glob_root_searches_readable_roots(monkeypatch) -> None:
    """验证根路径 glob 搜索可读根目录（用户数据与技能），并合并排序后的匹配结果。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")
    calls = []

    def _find_files(**kwargs):
        """记录搜索参数并返回指定目录下的匹配文件。"""
        calls.append(kwargs)
        return SimpleNamespace(data=SimpleNamespace(files=[f"{kwargs['path']}/match.md"]))

    fake_client = SimpleNamespace(file=SimpleNamespace(find_files=_find_files))
    backend._get_client = MethodType(lambda self: fake_client, backend)

    result = backend.glob("**/*.md")

    assert [call["path"] for call in calls] == ["/home/gem/user-data", "/home/gem/skills"]
    assert [item["path"] for item in result.matches] == [
        "/home/gem/skills/match.md",
        "/home/gem/user-data/match.md",
    ]


@pytest.mark.parametrize(
    ("encoding", "expected"),
    [
        (None, b"SGVsbG8="),
        ("base64", b"Hello"),
    ],
)
def test_provisioner_read_binary_preserves_or_decodes_base64_content(monkeypatch, encoding, expected) -> None:
    """验证文件 API 返回的 base64 内容在 encoding 为空时保持原样、为 base64 时解码。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")

    fake_client = SimpleNamespace(
        file=SimpleNamespace(
            read_file=lambda **_kwargs: SimpleNamespace(data=SimpleNamespace(content="SGVsbG8=", encoding=encoding))
        )
    )
    backend._get_client = MethodType(lambda self: fake_client, backend)

    assert backend._read_binary("/home/gem/user-data/outputs/file.bin") == expected


def test_provisioner_read_file_base64_reads_temp_file_not_shell_output(monkeypatch) -> None:
    """验证二进制读取通过沙盒临时文件读取 base64，而不是信任可能被截断的 shell 输出，并清理临时文件。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")
    expected = base64.b64encode(b"\x89PNG\r\n\x1a\nimage-bytes").decode("ascii")
    shell_calls = []

    def _exec_command(**kwargs):
        """记录 shell 调用并返回被截断的 shell 输出。"""
        shell_calls.append(kwargs)
        return SimpleNamespace(
            data=SimpleNamespace(
                exit_code=0,
                output="broken\n[... Observation truncated due to length ...]\nbase64",
            )
        )

    def _read_file(**kwargs):
        """断言读取沙盒临时文件并返回 base64 内容。"""
        assert kwargs["file"].startswith("/tmp/copiaclaw-read-file-")
        return SimpleNamespace(data=SimpleNamespace(content=expected))

    fake_client = SimpleNamespace(
        shell=SimpleNamespace(exec_command=_exec_command),
        file=SimpleNamespace(read_file=_read_file),
    )
    backend._get_client = MethodType(lambda self: fake_client, backend)

    result = backend._read_file_base64("/home/gem/user-data/image.png")

    assert result == expected
    assert len(shell_calls) == 2
    assert shell_calls[0]["command"].startswith("python3 -c")
    assert shell_calls[1]["command"].startswith("rm -f /tmp/copiaclaw-read-file-")


@pytest.mark.parametrize(
    ("path", "base64_content"),
    [
        ("/home/gem/user-data/image.png", "iVBORw0KGgo="),
        ("/home/gem/user-data/image.gif", "R0lGODlh"),
    ],
)
def test_provisioner_read_treats_image_files_as_base64(monkeypatch, path, base64_content) -> None:
    """验证图片类文件走 base64 读取路径并返回多模态文件数据。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")
    monkeypatch.setattr(backend, "_file_size_bytes", lambda _path: 6)
    monkeypatch.setattr(backend, "_read_binary", lambda path, offset=0, limit=None: pytest.fail("file API used"))
    monkeypatch.setattr(backend, "_read_file_base64", lambda _path: base64_content)

    result = backend.read(path)

    assert result.file_data == {"content": base64_content, "encoding": "base64"}


def test_provisioner_read_rejects_large_known_binary_before_read(monkeypatch) -> None:
    """验证已知图片文件超过预览上限时直接报错且不读取内容。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")
    read_calls: list[tuple[str, int, int | None]] = []
    monkeypatch.setattr(backend, "_file_size_bytes", lambda _path: MAX_BINARY_BYTES + 1)

    def _read_binary(path, offset=0, limit=None):
        """记录二进制读取参数并返回图片头。"""
        read_calls.append((path, offset, limit))
        return b"\x89PNG\r\n\x1a\n"

    monkeypatch.setattr(backend, "_read_binary", _read_binary)
    monkeypatch.setattr(backend, "_read_file_base64", lambda _path: pytest.fail("binary file was read"))

    result = backend.read("/home/gem/user-data/large.png")

    assert result.file_data is None
    assert result.error == f"Binary file exceeds maximum preview size of {MAX_BINARY_BYTES} bytes"
    assert read_calls == []


def test_provisioner_read_rejects_unknown_binary(monkeypatch) -> None:
    """验证未知扩展名且内容为二进制时拒绝读取并返回不支持提示。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")
    read_calls: list[tuple[str, int, int | None]] = []

    def _read_binary(path, offset=0, limit=None):
        """记录读取参数并返回二进制前缀。"""
        read_calls.append((path, offset, limit))
        return b"\x00binary prefix"

    monkeypatch.setattr(backend, "_read_binary", _read_binary)

    result = backend.read("/home/gem/user-data/large.unknown")

    assert result.file_data is None
    assert result.error == "read_file only supports UTF-8 text and image files. This file type is not supported."
    assert read_calls == [("/home/gem/user-data/large.unknown", 0, 2000)]


def test_provisioner_read_rejects_unknown_file_on_sandbox_utf8_decode_failure(monkeypatch) -> None:
    """验证未知文件读取因 UTF-8 解码失败时返回不支持提示而非泄漏底层异常。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")

    def _read_binary_raises(path, offset=0, limit=None):
        """模拟沙盒读取时 UTF-8 解码失败。"""
        raise RuntimeError("'utf-8' codec can't decode byte 0x89 in position 0")

    monkeypatch.setattr(backend, "_read_binary", _read_binary_raises)

    result = backend.read("/home/gem/user-data/uploaded.bin")

    assert result.file_data is None
    assert result.error == "read_file only supports UTF-8 text and image files. This file type is not supported."


@pytest.mark.parametrize("extension", ["pdf", "doc", "docx", "ppt", "pptx", "xls", "xlsx"])
def test_provisioner_read_routes_documents_to_ocr(monkeypatch, extension: str) -> None:
    """验证 PDF/Office 文档读取被引导到 OCR 工具而非直接读取。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")
    monkeypatch.setattr(backend, "_file_size_bytes", lambda _path: 8)
    monkeypatch.setattr(backend, "_read_binary", lambda *_args, **_kwargs: pytest.fail("document was read"))

    result = backend.read(f"/home/gem/user-data/uploads/document.{extension}")

    assert result.file_data is None
    assert result.error == (
        "read_file does not support PDF or Office documents. Use ocr_parse_file to convert the file to Markdown first."
    )


@pytest.mark.parametrize("extension", ["mp3", "mp4", "wav"])
def test_provisioner_read_rejects_other_known_modalities(monkeypatch, extension: str) -> None:
    """验证音视频等已知非文本非图片类型被拒绝读取。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")
    monkeypatch.setattr(backend, "_file_size_bytes", lambda _path: 8)
    monkeypatch.setattr(backend, "_read_file_base64", lambda _path: pytest.fail("binary file was read"))

    result = backend.read(f"/home/gem/user-data/uploads/media.{extension}")

    assert result.file_data is None
    assert result.error == "read_file only supports UTF-8 text and image files. This file type is not supported."


def test_read_file_tool_returns_multimodal_block_for_small_binary() -> None:
    """验证 read_file 工具对小图片返回多模态图片块及路径/媒体类型元数据。"""
    class _Backend:
        """返回预设图片 base64 数据的后端。"""
        def read(self, path: str, offset: int = 0, limit: int = 100):
            """返回 base64 文件预览结果。"""
            return ReadResult(file_data={"content": "R0lGODlh", "encoding": "base64"})

    middleware = create_agent_filesystem_middleware(
        None,
        backend=CompositeBackend(default=_Backend(), routes={}, artifacts_root=f"{WORKDIR_PATH}/outputs"),
    )
    read_tool = next(tool for tool in middleware.tools if tool.name == "read_file")
    runtime = ToolRuntime(
        state={},
        context=None,
        config={},
        stream_writer=lambda _: None,
        tool_call_id="call-read",
        store=None,
    )

    result = read_tool.func(file_path="/home/gem/user-data/uploads/image.gif", runtime=runtime)

    assert result.status == "success"
    assert result.content_blocks == [{"type": "image", "base64": "R0lGODlh", "mime_type": "image/gif"}]
    assert result.additional_kwargs == {
        "read_file_path": "/home/gem/user-data/uploads/image.gif",
        "read_file_media_type": "image/gif",
    }


def test_provisioner_read_reports_invalid_path(monkeypatch) -> None:
    """验证不是以 / 开头的路径被报告为无效路径。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")

    result = backend.read("secret.txt")

    assert result.error == "Invalid path 'secret.txt': path must start with /"


def test_provisioner_read_reports_path_traversal(monkeypatch) -> None:
    """验证包含 `..` 的路径穿越被拒绝并报告 traversal 错误。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")

    result = backend.read("/home/gem/user-data/../secret.txt")

    assert result.error == "Invalid path '/home/gem/user-data/../secret.txt': path traversal is not allowed"


def test_provisioner_read_returns_pagination_window(monkeypatch) -> None:
    """验证按 offset/limit 返回正确行窗口、行号与 next_offset。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")
    lines = [f"line-{index}" for index in range(10)]
    read_calls: list[tuple[int, int | None]] = []

    def _read_binary(path, offset=0, limit=None):
        """记录分页参数并返回指定行窗口内容。"""
        read_calls.append((offset, limit))
        window = lines[offset : offset + limit if limit is not None else None]
        return ("\n".join(window) + "\n").encode("utf-8")

    monkeypatch.setattr(backend, "_read_binary", _read_binary)

    result = backend.read("/home/gem/user-data/outputs/report.md", offset=2, limit=3)

    assert read_calls == [(2, 3)]
    assert result.error is None
    assert result.start_line == 3
    assert result.end_line == 5
    assert result.next_offset == 5
    assert result.total_lines is None


def test_provisioner_read_non_positive_limit_reports_no_lines_requested(monkeypatch) -> None:
    """验证 limit <= 0 时返回未请求行标记且不读取文件。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")
    monkeypatch.setattr(backend, "_read_binary", lambda *_args, **_kwargs: pytest.fail("file was inspected"))

    result = backend.read("/home/gem/user-data/outputs/report.md", offset=0, limit=0)

    assert result.no_lines_requested is True
    assert result.file_data is None


def test_provisioner_read_negative_offset_clamps_to_first_line(monkeypatch) -> None:
    """验证负 offset 被钳制到第一行并正确计算行号与下一页偏移。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")
    read_calls: list[tuple[int, int | None]] = []

    def _read_binary(path, offset=0, limit=None):
        """记录读取参数并返回两行文本。"""
        read_calls.append((offset, limit))
        return b"first\nsecond\n"

    monkeypatch.setattr(backend, "_read_binary", _read_binary)

    result = backend.read("/home/gem/user-data/outputs/report.md", offset=-5, limit=2)

    assert read_calls == [(0, 2)]
    assert result.start_line == 1
    assert result.end_line == 2
    assert result.next_offset == 2


@pytest.mark.asyncio
async def test_provisioner_aread_rejects_outside_path_before_async_client(monkeypatch) -> None:
    """验证异步读取在路径越界时先拒绝，不构造 async HTTP 客户端。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")
    monkeypatch.setattr(
        sandbox_backend_module.httpx,
        "AsyncClient",
        lambda **_kwargs: pytest.fail("unauthorized path constructed async client"),
    )

    result = await backend.aread("/tmp/preview_check.jpg")

    assert result.error == "permission denied for read on '/tmp/preview_check.jpg'"


@pytest.mark.asyncio
async def test_provisioner_aread_returns_pagination_and_closes_http_client(monkeypatch) -> None:
    """验证异步读取请求正确的行区间、返回分页结果并关闭拥有的 HTTP 客户端。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")
    read_calls: list[dict] = []

    async def read_file(**kwargs):
        """记录异步读取请求并返回指定文本行。"""
        read_calls.append(kwargs)
        return SimpleNamespace(data=SimpleNamespace(content="line-2\nline-3\nline-4\n", encoding="utf-8"))

    owned_http_client = _install_async_file_client(
        monkeypatch,
        backend,
        SimpleNamespace(read_file=read_file),
    )

    result = await backend.aread("/home/gem/user-data/outputs/report.md", offset=2, limit=3)

    assert read_calls == [
        {
            "file": "/home/gem/user-data/outputs/report.md",
            "start_line": 2,
            "end_line": 5,
        }
    ]
    assert result.file_data == {"content": "line-2\nline-3\nline-4\n", "encoding": "utf-8"}
    assert result.start_line == 3
    assert result.end_line == 5
    assert result.next_offset == 5
    assert owned_http_client.closed is True


@pytest.mark.asyncio
async def test_provisioner_aread_image_streams_native_download_without_shell(monkeypatch) -> None:
    """验证异步读取图片时通过原生文件流下载并在内存中拼装 base64，不调用 shell。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")
    download_calls: list[dict] = []

    async def download_file(**kwargs):
        """记录下载参数并分块产出图片字节流。"""
        download_calls.append(kwargs)
        yield b"\x89PNG"
        yield b"image-bytes"

    _install_async_file_client(monkeypatch, backend, SimpleNamespace(download_file=download_file))

    result = await backend.aread("/home/gem/user-data/uploads/image.png")

    assert result.file_data == {
        "content": base64.b64encode(b"\x89PNGimage-bytes").decode("ascii"),
        "encoding": "base64",
    }
    assert download_calls == [
        {
            "path": "/home/gem/user-data/uploads/image.png",
            "request_options": {"timeout_in_seconds": backend._command_timeout_seconds},
        }
    ]


@pytest.mark.asyncio
async def test_provisioner_aread_image_rejects_stream_over_limit(monkeypatch) -> None:
    """验证异步图片流超过大小上限时中途拒绝并返回大小限制错误。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    monkeypatch.setattr(sandbox_backend_module, "MAX_BINARY_BYTES", 5)
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")

    async def download_file(**_kwargs):
        """分块产出超过测试上限的字节流。"""
        yield b"1234"
        yield b"567"

    _install_async_file_client(monkeypatch, backend, SimpleNamespace(download_file=download_file))

    result = await backend.aread("/home/gem/user-data/uploads/large.png")

    assert result.file_data is None
    assert result.error == f"Binary file exceeds maximum preview size of {MAX_BINARY_BYTES} bytes"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("path", "expected_error"),
    [
        (
            "/home/gem/user-data/uploads/document.pdf",
            "read_file does not support PDF or Office documents. "
            "Use ocr_parse_file to convert the file to Markdown first.",
        ),
        (
            "/home/gem/user-data/uploads/audio.mp3",
            "read_file only supports UTF-8 text and image files. This file type is not supported.",
        ),
    ],
)
async def test_provisioner_aread_preserves_known_binary_type_errors(monkeypatch, path, expected_error) -> None:
    """验证异步读取对 PDF/音频等已知类型保留与同步读取一致的拒绝提示。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")

    async def download_file(**_kwargs):
        """产出简单占位内容流。"""
        yield b"content"

    _install_async_file_client(monkeypatch, backend, SimpleNamespace(download_file=download_file))

    result = await backend.aread(path)

    assert result.file_data is None
    assert result.error == expected_error


@pytest.mark.asyncio
async def test_provisioner_aread_rejects_unknown_binary_decode_failure(monkeypatch) -> None:
    """验证异步读取未知文件遇到 UTF-8 解码失败时返回不支持提示。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")

    async def read_file(**_kwargs):
        """模拟异步读取触发 UTF-8 解码失败。"""
        raise RuntimeError("'utf-8' codec can't decode byte 0x89 in position 0")

    _install_async_file_client(monkeypatch, backend, SimpleNamespace(read_file=read_file))

    result = await backend.aread("/home/gem/user-data/uploads/data.unknown")

    assert result.file_data is None
    assert result.error == "read_file only supports UTF-8 text and image files. This file type is not supported."


def test_provisioner_grep_applies_global_max_count_across_roots(monkeypatch) -> None:
    """验证跨根目录 grep 按剩余全局 max_count 递减调用，并在截断时传播标记。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")
    grep_calls: list[dict] = []

    def _grep_path(self, pattern, search_path, glob, max_count):
        """模拟单根 grep，按路径返回匹配项并按 max_count 截断。"""
        grep_calls.append({"path": search_path, "max_count": max_count})
        count = 3 if search_path == "/home/gem/user-data" else 2
        matches = [{"path": f"{search_path}/file-{index}.md", "line": 1, "text": pattern} for index in range(count)]
        truncated = False
        if max_count is not None and len(matches) > max_count:
            matches = matches[:max_count]
            truncated = True
        return GrepResult(matches=matches, truncated=truncated)

    monkeypatch.setattr(ProvisionerSandboxBackend, "_grep_path", _grep_path)

    result = backend.grep("NEEDLE", path="/", max_count=4)

    assert grep_calls == [{"path": "/home/gem/user-data", "max_count": 4}, {"path": "/home/gem/skills", "max_count": 1}]
    assert len(result.matches) == 4
    assert result.truncated is True


def _install_local_grep_execute(monkeypatch, backend, root) -> None:
    """把沙盒执行替换为本地 shell，并模拟传输层剥离 NUL 字节。"""
    monkeypatch.setattr(backend, "_readable_search_paths", lambda _path: [str(root)])
    monkeypatch.setattr(backend, "_filter_readable_matches", lambda matches: matches)

    def execute(command):
        """在本地执行包装后的 grep 命令，并删除返回输出中的 NUL。"""
        completed = subprocess.run(command, shell=True, capture_output=True, text=True, check=False)
        return ExecuteResponse(output=completed.stdout.replace("\0", ""), exit_code=completed.returncode)

    monkeypatch.setattr(backend, "execute", execute)


def test_provisioner_grep_survives_sandbox_nul_stripping(monkeypatch, tmp_path) -> None:
    """验证传输层剥离 NUL 后 grep 仍能正确解析路径、行号与含冒号文件名。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")
    first_file = tmp_path / "first.md"
    colon_file = tmp_path / "report:2025.md"
    first_file.write_text("intro\nNEEDLE 2025\n", encoding="utf-8")
    colon_file.write_text("NEEDLE line\nsecond NEEDLE\n", encoding="utf-8")
    _install_local_grep_execute(monkeypatch, backend, tmp_path)

    result = backend.grep("NEEDLE", path=str(tmp_path))

    assert result.error is None
    assert sorted(result.matches or [], key=lambda item: (item["path"], item["line"])) == [
        {"path": str(first_file), "line": 2, "text": "NEEDLE 2025"},
        {"path": str(colon_file), "line": 1, "text": "NEEDLE line"},
        {"path": str(colon_file), "line": 2, "text": "second NEEDLE"},
    ]


@pytest.mark.asyncio
async def test_provisioner_agrep_survives_sandbox_nul_stripping(monkeypatch, tmp_path) -> None:
    """验证异步 grep 复用同一编码协议，不因传输层剥离 NUL 返回解析错误。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")
    needle_file = tmp_path / "async.md"
    needle_file.write_text("heading\nNEEDLE async\n", encoding="utf-8")
    _install_local_grep_execute(monkeypatch, backend, tmp_path)

    result = await backend.agrep("NEEDLE", path=str(tmp_path))

    assert result.error is None
    assert result.matches == [{"path": str(needle_file), "line": 2, "text": "NEEDLE async"}]


@pytest.mark.asyncio
async def test_provisioner_agrep_applies_global_max_count_across_roots(monkeypatch) -> None:
    """验证异步 grep 同样按剩余全局 max_count 逐根执行并传播截断标记。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")
    grep_calls: list[dict] = []

    def _grep_path(self, pattern, search_path, glob, max_count):
        """模拟单根 grep，按路径返回匹配项并按 max_count 截断。"""
        grep_calls.append({"path": search_path, "max_count": max_count})
        count = 3 if search_path == "/home/gem/user-data" else 2
        matches = [{"path": f"{search_path}/file-{index}.md", "line": 1, "text": pattern} for index in range(count)]
        truncated = max_count is not None and len(matches) > max_count
        if truncated:
            matches = matches[:max_count]
        return GrepResult(matches=matches, truncated=truncated)

    monkeypatch.setattr(ProvisionerSandboxBackend, "_grep_path", _grep_path)

    result = await backend.agrep("NEEDLE", path="/", max_count=4)

    assert grep_calls == [{"path": "/home/gem/user-data", "max_count": 4}, {"path": "/home/gem/skills", "max_count": 1}]
    assert len(result.matches or []) == 4
    assert result.truncated is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("path", "error_marker"),
    [("relative/path", "Invalid path"), ("/etc", "permission denied for read")],
)
async def test_provisioner_agrep_rejects_invalid_or_unauthorized_path(
    monkeypatch, path: str, error_marker: str
) -> None:
    """验证异步 grep 在路径校验失败或越权时直接返回错误且不执行命令。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")
    executed: list[str] = []

    def execute(command: str) -> ExecuteResponse:
        """记录不应被调用的沙盒命令。"""
        executed.append(command)
        return ExecuteResponse(output="", exit_code=0)

    monkeypatch.setattr(backend, "execute", execute)

    result = await backend.agrep("NEEDLE", path=path)

    assert result.error is not None
    assert error_marker in result.error
    assert executed == []


def test_provisioner_grep_handles_wrapped_protocol_truncation(monkeypatch, tmp_path) -> None:
    """验证回传 JSONL 被传输截断时保留完整匹配并标记 truncated。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")
    monkeypatch.setattr(backend, "_readable_search_paths", lambda _path: [str(tmp_path)])
    monkeypatch.setattr(backend, "_filter_readable_matches", lambda matches: matches)
    raw_record = f"{tmp_path}/a.md\0" + "2:NEEDLE"
    wrapped_line = json.dumps({"line": base64.b64encode(raw_record.encode()).decode("ascii")})
    truncated_output = wrapped_line + '\n{"exit_c'
    monkeypatch.setattr(
        backend,
        "execute",
        lambda _command: ExecuteResponse(output=truncated_output, exit_code=0, truncated=True),
    )

    result = backend.grep("NEEDLE", path=str(tmp_path))

    assert result.error is None
    assert result.truncated is True
    assert result.matches == [{"path": f"{tmp_path}/a.md", "line": 2, "text": "NEEDLE"}]


@pytest.mark.parametrize("marker_in_middle", [False, True])
def test_provisioner_grep_handles_sandbox_truncation_marker(
    monkeypatch, tmp_path, marker_in_middle: bool
) -> None:
    """验证即使服务端截断标记位于末尾或中间，也保留标记前完整匹配并标记 truncated。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")
    monkeypatch.setattr(backend, "_readable_search_paths", lambda _path: [str(tmp_path)])
    monkeypatch.setattr(backend, "_filter_readable_matches", lambda matches: matches)
    raw_record = f"{tmp_path}/a.md\0" + "2:NEEDLE"
    wrapped_line = json.dumps({"line": base64.b64encode(raw_record.encode()).decode("ascii")})
    marker = "[... Observation truncated due to length ...]"
    if marker_in_middle:
        output = f"{wrapped_line}\n{marker}\n{wrapped_line}"
    else:
        output = f"{wrapped_line}\n{marker}"
    monkeypatch.setattr(
        backend,
        "execute",
        lambda _command: ExecuteResponse(output=output, exit_code=0, truncated=False),
    )

    result = backend.grep("NEEDLE", path=str(tmp_path))

    assert result.error is None
    assert result.truncated is True
    assert result.matches == [{"path": f"{tmp_path}/a.md", "line": 2, "text": "NEEDLE"}]


def test_provisioner_grep_reports_wrapped_protocol_error(monkeypatch, tmp_path) -> None:
    """验证包装协议的非零退出码、外层失败与非法响应都转换为稳定错误结果。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")
    monkeypatch.setattr(backend, "_readable_search_paths", lambda _path: [str(tmp_path)])
    monkeypatch.setattr(backend, "_filter_readable_matches", lambda matches: matches)
    monkeypatch.setattr(
        backend,
        "execute",
        lambda _command: ExecuteResponse(output='{"exit_code": 2}', exit_code=0),
    )

    failed = backend.grep("NEEDLE", path=str(tmp_path))
    assert failed.error == f"Path '{tmp_path}': exit code 2"

    monkeypatch.setattr(
        backend,
        "execute",
        lambda _command: ExecuteResponse(output="", exit_code=1, truncated=False),
    )
    outer_failed = backend.grep("NEEDLE", path=str(tmp_path))
    assert outer_failed.error == f"Path '{tmp_path}': exit code 1"

    raw_record = f"{tmp_path}/a.md\0" + "2:NEEDLE"
    wrapped_line = json.dumps({"line": base64.b64encode(raw_record.encode()).decode("ascii")})
    monkeypatch.setattr(
        backend,
        "execute",
        lambda _command: ExecuteResponse(output=wrapped_line, exit_code=1, truncated=True),
    )
    truncated_failed = backend.grep("NEEDLE", path=str(tmp_path))
    assert truncated_failed.error is not None
    assert truncated_failed.matches is None

    monkeypatch.setattr(
        backend,
        "execute",
        lambda _command: ExecuteResponse(output="not-json", exit_code=0),
    )
    malformed = backend.grep("NEEDLE", path=str(tmp_path))
    assert malformed.error == f"Path '{tmp_path}': not-json"


def test_provisioner_grep_propagates_wrapper_nonzero_exit(monkeypatch, tmp_path) -> None:
    """验证内部 Python 扫描失败时包装脚本以非零状态退出并返回错误。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")
    _install_local_grep_execute(monkeypatch, backend, tmp_path)

    result = backend.grep("NEEDLE", path=str(tmp_path), glob="../*.md")

    assert result.error == f"Path '{tmp_path}': exit code 2"


def test_provisioner_grep_filters_protocol_matches_by_readable_path(monkeypatch, tmp_path) -> None:
    """验证协议解析后的匹配仍经过真实可读路径过滤。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")
    monkeypatch.setattr(backend, "_readable_search_paths", lambda _path: [str(tmp_path)])
    records = [
        "/home/gem/user-data/allowed.md\0" + "1:NEEDLE",
        "/etc/passwd\0" + "1:NEEDLE",
    ]
    output = "\n".join(
        json.dumps({"line": base64.b64encode(record.encode()).decode("ascii")}) for record in records
    )
    monkeypatch.setattr(
        backend,
        "execute",
        lambda _command: ExecuteResponse(output=output, exit_code=0, truncated=False),
    )

    result = backend.grep("NEEDLE", path=str(tmp_path))

    assert result.error is None
    assert result.matches == [{"path": "/home/gem/user-data/allowed.md", "line": 1, "text": "NEEDLE"}]


def test_provisioner_grep_supports_slash_glob(monkeypatch, tmp_path) -> None:
    """验证含路径分隔符的 glob 使用本地 Python 扫描并返回匹配行。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")
    direct_file = tmp_path / "sub" / "a.md"
    direct_file.parent.mkdir(parents=True)
    nested_file = tmp_path / "sub" / "deep" / "b.md"
    nested_file.parent.mkdir(parents=True)
    ignored_file = tmp_path / "top.md"
    direct_file.write_text("NEEDLE direct\n", encoding="utf-8")
    nested_file.write_text("NEEDLE nested\n", encoding="utf-8")
    ignored_file.write_text("NEEDLE ignored\n", encoding="utf-8")
    _install_local_grep_execute(monkeypatch, backend, tmp_path)

    result = backend.grep("NEEDLE", path=str(tmp_path), glob="sub/**/*.md")

    assert result.error is None
    assert sorted(result.matches or [], key=lambda item: item["path"]) == [
        {"path": str(direct_file), "line": 1, "text": "NEEDLE direct"},
        {"path": str(nested_file), "line": 1, "text": "NEEDLE nested"},
    ]


def test_provisioner_download_files_distinguishes_invalid_path_from_read_failure(monkeypatch) -> None:
    """验证下载文件时区分非法路径与沙盒读取失败错误码。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")

    def download_file(**_kwargs):
        """模拟沙盒下载读取超时。"""
        raise RuntimeError("sandbox read timeout")

    backend._get_client = MethodType(
        lambda self: SimpleNamespace(file=SimpleNamespace(download_file=download_file)),
        backend,
    )

    responses = backend.download_files(["bad-path", "/home/gem/user-data/read-failed"])

    assert responses[0].error == "invalid_path"
    assert responses[1].error.startswith("read_failed")


def test_provisioner_download_files_treats_sandbox_404_as_missing(monkeypatch) -> None:
    """验证沙盒返回 404 时映射为 file_not_found。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")

    def download_file(**_kwargs):
        """模拟沙盒返回 404 错误。"""
        raise RuntimeError("status_code: 404, body: {'message': 'File does not exist'}")

    backend._get_client = MethodType(
        lambda self: SimpleNamespace(file=SimpleNamespace(download_file=download_file)),
        backend,
    )

    responses = backend.download_files(["/home/gem/user-data/outputs/missing.md"])

    assert responses[0].error == "file_not_found"


def test_provisioner_execute_returns_error_response_on_client_failure(monkeypatch) -> None:
    """验证执行命令时客户端异常被转换为错误响应而非抛出。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")

    class _FakeClient:
        """提供会抛错的 shell 执行客户端。"""
        class shell:
            """模拟 shell 命名空间。"""
            @staticmethod
            def exec_command(**kwargs):
                """模拟执行命令抛出运行时错误。"""
                raise RuntimeError("boom")

    backend._get_client = MethodType(lambda self: _FakeClient(), backend)
    result = backend.execute("echo hi")

    assert result.exit_code == 1
    assert "Error:" in result.output


def test_provisioner_execute_applies_timeout_to_command_and_http_request(monkeypatch) -> None:
    """验证 execute 关闭服务端截断，并同时应用 timeout、硬超时和 HTTP 请求选项。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")
    calls: list[dict] = []

    def execute(**kwargs):
        """记录执行参数并返回成功输出。"""
        calls.append(kwargs)
        return SimpleNamespace(data=SimpleNamespace(exit_code=0, output="done"))

    fake_client = SimpleNamespace(shell=SimpleNamespace(exec_command=execute))
    backend._get_client = MethodType(lambda self: fake_client, backend)

    result = backend.execute("echo hi", timeout=300)

    assert result.exit_code == 0
    assert calls == [
        {
            "command": "echo hi",
            "truncate": False,
            "timeout": 300,
            "hard_timeout": 300,
            "request_options": {"timeout_in_seconds": 300},
        }
    ]


def test_provisioner_download_files_streams_binary_bytes(monkeypatch) -> None:
    """验证文件下载将二进制分块拼装为完整字节内容并带上超时选项。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(thread_id="thread-1", uid="user-1")
    calls: list[dict] = []

    def download_file(**kwargs):
        """记录下载参数并返回二进制分块迭代器。"""
        calls.append(kwargs)
        return iter([b"\x00\xff", b"binary"])

    backend._get_client = MethodType(
        lambda self: SimpleNamespace(file=SimpleNamespace(download_file=download_file)),
        backend,
    )

    response = backend.download_files(["/home/gem/user-data/outputs/demo.bin"])[0]

    assert response.content == b"\x00\xffbinary"
    assert calls == [
        {
            "path": "/home/gem/user-data/outputs/demo.bin",
            "request_options": {"timeout_in_seconds": backend._command_timeout_seconds},
        }
    ]


def test_authorized_download_enforces_limit_during_actual_transfer(monkeypatch, tmp_path) -> None:
    """验证授权下载在传输过程中按实际字节数强制上限，拒绝超限并清理目标且执行清理命令。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(
        thread_id="thread-1", uid="user-1", workdir_path="projects/11111111-1111-4111-8111-111111111111"
    )
    content = b"12345678"
    execute_calls = 0

    def execute(_command):
        """模拟快照命令返回大小与摘要，并记录调用次数。"""
        nonlocal execute_calls
        execute_calls += 1
        return SimpleNamespace(
            exit_code=0,
            output=f"COPIACLAW_FILE_SNAPSHOT {len(content)} {hashlib.sha256(content).hexdigest()}",
            truncated=False,
        )

    backend.execute = execute
    backend._get_client = MethodType(
        lambda self: SimpleNamespace(
            file=SimpleNamespace(download_file=lambda **_kwargs: iter([content[:4], content[4:]]))
        ),
        backend,
    )
    target_path = tmp_path / "snapshot.bin"

    with pytest.raises(ValueError, match="exceeds transfer limit"):
        backend.download_authorized_file_to_path(
            "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/growing.bin",
            str(target_path),
            max_bytes=5,
        )

    assert not target_path.exists()
    assert execute_calls == 2


def test_authorized_download_maps_sandbox_overflow_to_stable_limit_error() -> None:
    """验证沙盒溢出错误被映射为稳定的传输上限错误。"""
    with pytest.raises(ValueError, match="exceeds transfer limit"):
        sandbox_backend_module._raise_authorized_path_operation_error(
            "Traceback: OverflowError: file exceeds transfer limit",
            "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/large.bin",
            "snapshot failed",
        )


def test_authorized_snapshot_attempts_cleanup_after_snapshot_command_failure(monkeypatch, tmp_path) -> None:
    """验证快照命令失败后仍尝试执行清理命令，并保留原始失败错误。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(
        thread_id="thread-1", uid="user-1", workdir_path="projects/11111111-1111-4111-8111-111111111111"
    )
    execute_results = iter(
        [
            SimpleNamespace(exit_code=1, output="connection lost", truncated=False),
            SimpleNamespace(exit_code=0, output="", truncated=False),
        ]
    )
    backend.execute = lambda _command: next(execute_results)

    with pytest.raises(RuntimeError, match="connection lost"):
        backend.download_authorized_file_to_path(
            "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/report.txt",
            str(tmp_path / "report.txt"),
            max_bytes=1024,
        )

    with pytest.raises(StopIteration):
        next(execute_results)


def test_authorized_download_preserves_missing_and_symlink_boundary_errors(monkeypatch, tmp_path) -> None:
    """验证授权下载将缺失、符号链接与目录错误分别映射为对应异常类型，并执行清理。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(
        thread_id="thread-1", uid="user-1", workdir_path="projects/11111111-1111-4111-8111-111111111111"
    )

    for output, expected_error in (
        ("FileNotFoundError: [Errno 2] No such file or directory", FileNotFoundError),
        ("OSError: [Errno 40] Too many levels of symbolic links", PermissionError),
        ("IsADirectoryError: source is a directory", IsADirectoryError),
    ):
        execute_results = iter(
            [
                SimpleNamespace(exit_code=1, output=output, truncated=False),
                SimpleNamespace(exit_code=0, output="", truncated=False),
            ]
        )
        backend.execute = lambda _command: next(execute_results)
        with pytest.raises(expected_error):
            backend.download_authorized_file_to_path(
                "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/file.txt",
                str(tmp_path / "file.txt"),
                max_bytes=1024,
            )


def test_authorized_download_recovers_snapshot_metadata_when_first_stdout_is_missing(monkeypatch, tmp_path) -> None:
    """验证首次快照元数据缺失时回退重新获取元数据，完成下载并写入正确内容。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(
        thread_id="thread-1", uid="user-1", workdir_path="projects/11111111-1111-4111-8111-111111111111"
    )
    content = b"live bytes"
    marker = f"COPIACLAW_FILE_SNAPSHOT {len(content)} {hashlib.sha256(content).hexdigest()}"
    execute_results = iter(
        [
            SimpleNamespace(exit_code=0, output="", truncated=False),
            SimpleNamespace(exit_code=0, output=marker, truncated=False),
            SimpleNamespace(exit_code=0, output="", truncated=False),
        ]
    )
    backend.execute = lambda _command: next(execute_results)
    backend._get_client = MethodType(
        lambda self: SimpleNamespace(file=SimpleNamespace(download_file=lambda **_kwargs: iter([content]))),
        backend,
    )
    target = tmp_path / "file.txt"

    size = backend.download_authorized_file_to_path(
        "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/file.txt",
        str(target),
        max_bytes=1024,
    )

    assert size == len(content)
    assert target.read_bytes() == content


def test_authorized_upload_rejects_symlink_parent_as_permission_error(monkeypatch, tmp_path) -> None:
    """验证授权上传遇到父目录符号链接类错误时转换为 PermissionError。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(
        thread_id="thread-1", uid="user-1", workdir_path="projects/11111111-1111-4111-8111-111111111111"
    )
    backend._get_client = MethodType(
        lambda self: SimpleNamespace(
            file=SimpleNamespace(upload_file=lambda **_kwargs: SimpleNamespace(success=True, message=""))
        ),
        backend,
    )
    backend.execute = lambda _command: SimpleNamespace(
        exit_code=1,
        output="NotADirectoryError: [Errno 20] Not a directory: 'escape-dir'",
        truncated=False,
    )
    source = tmp_path / "source.txt"
    source.write_text("safe", encoding="utf-8")

    with pytest.raises(PermissionError):
        backend.upload_authorized_file_from_path(
            "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/escape-dir/file.txt",
            str(source),
        )


def test_authorized_snapshot_cleanup_failure_blocks_download(monkeypatch, tmp_path) -> None:
    """验证快照清理失败时阻止完成下载并清理目标文件。"""
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.backend.get_sandbox_provider", lambda: object())
    backend = ProvisionerSandboxBackend(
        thread_id="thread-1", uid="user-1", workdir_path="projects/11111111-1111-4111-8111-111111111111"
    )
    content = b"report"
    execute_results = iter(
        [
            SimpleNamespace(
                exit_code=0,
                output=f"COPIACLAW_FILE_SNAPSHOT {len(content)} {hashlib.sha256(content).hexdigest()}",
                truncated=False,
            ),
            SimpleNamespace(exit_code=1, output="cleanup failed", truncated=False),
        ]
    )
    backend.execute = lambda _command: next(execute_results)
    backend._get_client = MethodType(
        lambda self: SimpleNamespace(file=SimpleNamespace(download_file=lambda **_kwargs: iter([content]))),
        backend,
    )
    target = tmp_path / "report.txt"

    with pytest.raises(RuntimeError, match="cleanup failed"):
        backend.download_authorized_file_to_path(
            "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/report.txt",
            str(target),
            max_bytes=1024,
        )

    assert not target.exists()


def test_workdir_paths_are_workspace_relative_and_reject_symlinks(monkeypatch, tmp_path) -> None:
    """验证工作目录路径仅接受工作区相对路径，拒绝绝对/遍历/URL 路径及符号链接或非目录组件。"""
    from copiaclaw.agents.backends import paths as backend_paths
    from copiaclaw.workspace import paths

    monkeypatch.setattr(paths, "get_user_data_dir", lambda: tmp_path / "user-data")
    paths.ensure_user_workspace("user-1")
    projects = paths.user_workspace_dir("user-1") / "projects"
    projects.mkdir()
    (projects / "11111111-1111-4111-8111-111111111111").mkdir()

    assert backend_paths.runtime_workdir_path("projects/11111111-1111-4111-8111-111111111111") == WORKDIR_PATH
    assert backend_paths.runtime_workdir_path("agents/skills") == "/home/gem/user-data/agents/skills"
    assert (
        paths.user_workdir_host_dir("user-1", "projects/11111111-1111-4111-8111-111111111111")
        == projects / "11111111-1111-4111-8111-111111111111"
    )

    for unsafe in ("../escape", "/absolute", "agents//skills", "https://example.com/repo"):
        with pytest.raises(ValueError):
            backend_paths.runtime_workdir_path(unsafe)

    outside = paths.user_workspace_dir("user-1") / "outside"
    outside.mkdir()
    linked_id = "22222222-2222-4222-8222-222222222222"
    (projects / linked_id).symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="符号链接或非目录组件"):
        paths.user_workdir_host_dir("user-1", f"projects/{linked_id}")

    file_id = "33333333-3333-4333-8333-333333333333"
    (projects / file_id).write_text("file", encoding="utf-8")
    with pytest.raises(ValueError, match="符号链接或非目录组件"):
        paths.user_workdir_host_dir("user-1", f"projects/{file_id}")

def test_provider_drops_stale_cache_when_refresh_raises(monkeypatch) -> None:
    """缓存刷新异常时必须清理旧连接并重新创建，而不是继续返回旧 generation。"""
    created = 0
    workdir_path = "projects/11111111-1111-4111-8111-111111111111"

    class FakeClient:
        """创建递增 generation，discover 始终失败的后端替身。"""

        def create(self, sandbox_id, *_args, **kwargs):
            """返回本次创建的新 generation 记录。"""
            nonlocal created
            created += 1
            return SimpleNamespace(
                sandbox_id=sandbox_id,
                sandbox_url=f"http://sandbox/generation-{created}",
                generation=f"generation-{created}",
                workdir_path=kwargs["workdir_path"],
            )

        def touch(self, _sandbox_id):
            """声明 keepalive 成功。"""
            return True

        def discover(self, _sandbox_id):
            """模拟发现接口故障。"""
            raise RuntimeError("discover unavailable")

    provider = _make_provider(FakeClient())
    monkeypatch.setattr("copiaclaw.agents.backends.sandbox.provider.load_user_agent_env", lambda _uid: {})
    first = provider.get(
        "root-thread",
        uid="user-1",
        workdir_path=workdir_path,
        create_if_missing=True,
    )
    provider._last_touch_at[first.cache_key] = 0

    refreshed = provider.get(
        "root-thread",
        uid="user-1",
        workdir_path=workdir_path,
        create_if_missing=True,
    )

    assert created == 2
    assert refreshed is not first
    assert refreshed.generation == "generation-2"
    assert provider._connections[first.cache_key] is refreshed
