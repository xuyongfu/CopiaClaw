"""install_skill 内置工具与 enable_personal_skills_for_agent_config 的安装/启用契约测试。覆盖沙盒来源与 Git 来源校验、子智能体拒绝、个人 Skill 安装后写入主线程 Agent 显式白名单，以及从沙盒下载 Skill 目录时的路径边界和错误透传。"""
from __future__ import annotations

import importlib
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from copiaclaw.agents.skills import service as skill_service
from copiaclaw.agents.toolkits.buildin import install_skill as exported_install_skill

install_skill_module = importlib.import_module("copiaclaw.agents.toolkits.buildin.install_skill")
sandbox_backend_module = importlib.import_module("copiaclaw.agents.backends.sandbox")


class _AsyncSessionContext:
    """测试用异步会话上下文管理器，直接返回注入的伪数据库对象并保留异常传播。"""
    def __init__(self, db):
        """保存供 async with 返回的伪数据库对象。"""
        self.db = db

    async def __aenter__(self):
        """进入上下文时返回注入的伪数据库对象。"""
        return self.db

    async def __aexit__(self, *_args):
        """退出上下文时不吞掉异常，返回 False。"""
        return False


def _runtime(**context_values):
    """按关键字构造带 context 的 ToolRuntime 替身，供工具函数读取运行时字段。"""
    return SimpleNamespace(context=SimpleNamespace(**context_values))


@pytest.mark.asyncio
async def test_install_skill_from_sandbox_installs_as_current_user_private_skill(monkeypatch, tmp_path: Path):
    """从沙盒路径安装 Skill 时以当前用户安装个人 Skill，在后台线程准备目录，并在主线程取数据库会话启用白名单。"""
    assert exported_install_skill.name == "install_skill"

    calls = {}
    event_loop_thread_id = threading.get_ident()
    db = SimpleNamespace()
    source_dir = tmp_path / "demo-skill"

    def prepare_skill_from_sandbox(
        source,
        thread_id,
        uid,
        staging_root,
        workdir_relative_path,
        workdir_path,
    ):
        """记录准备参数与线程 ID，返回本地暂存目录替身。"""
        calls["prepare_thread_id"] = threading.get_ident()
        calls["prepare"] = {
            "source": source,
            "thread_id": thread_id,
            "uid": uid,
            "staging_root": staging_root,
            "workdir_relative_path": workdir_relative_path,
            "workdir_path": workdir_path,
        }
        return source_dir

    async def install_personal_skill_dir(uid, source_dir_arg, **kwargs):
        """记录安装入参并返回包含 slug 等元数据的个人 Skill 描述。"""
        calls["install"] = {"uid": uid, "source_dir": source_dir_arg, **kwargs}
        return SimpleNamespace(
            slug="demo-skill",
            name="Demo Skill",
            description="demo description",
            source_scope="personal",
            tool_dependencies=[],
            mcp_dependencies=[],
            skill_dependencies=[],
            source_dir=source_dir,
        )

    async def enable_skills(db_arg, *, thread_id, uid, skill_slugs):
        """记录启用白名单入参并返回启用成功。"""
        calls["enable"] = {"db": db_arg, "thread_id": thread_id, "uid": uid, "skill_slugs": skill_slugs}
        return True

    monkeypatch.setattr(
        install_skill_module,
        "_prepare_skill_from_sandbox",
        prepare_skill_from_sandbox,
    )
    monkeypatch.setattr(
        skill_service,
        "enable_personal_skills_for_agent_config",
        enable_skills,
    )
    monkeypatch.setattr(
        install_skill_module.pg_manager,
        "get_async_session_context",
        lambda: _AsyncSessionContext(db),
    )
    monkeypatch.setattr(skill_service, "install_personal_skill_dir", install_personal_skill_dir)
    runtime = _runtime(
        uid="normal-user",
        thread_id="thread-1",
        workdir_relative_path="projects/11111111-1111-4111-8111-111111111111",
        workdir_path="/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111",
        skills=["existing-skill"],
    )
    result = await install_skill_module._run_install_task(
        " /home/gem/user-data/demo-skill ",
        runtime,
        "tool-1",
    )

    assert "activated_skills" not in result.update
    assert calls["prepare"]["uid"] == "normal-user"
    assert calls["prepare_thread_id"] != event_loop_thread_id
    assert calls["install"] == {"uid": "normal-user", "source_dir": source_dir}
    assert calls["prepare"]["source"] == "/home/gem/user-data/demo-skill"
    assert calls["enable"] == {
        "db": db,
        "thread_id": "thread-1",
        "uid": "normal-user",
        "skill_slugs": ["demo-skill"],
    }
    assert result.update["messages"][0].content.splitlines() == [
        "已安装 Skill: demo-skill",
        "Skill 路径: /home/gem/user-data/agents/skills/demo-skill/SKILL.md",
    ]
    assert runtime.context.skills == ["existing-skill"]


@pytest.mark.asyncio
async def test_install_skill_rejects_subagent_runtime_before_install(monkeypatch):
    """子智能体运行态直接返回拒绝消息，且不访问数据库或执行安装。"""
    def fail_get_session():
        """断言子智能体路径不应获取数据库会话。"""
        raise AssertionError("子智能体运行态不应访问数据库或执行安装")

    monkeypatch.setattr(
        install_skill_module.pg_manager,
        "get_async_session_context",
        fail_get_session,
    )

    result = await install_skill_module._run_install_task(
        "/home/gem/user-data/demo-skill",
        _runtime(uid="user-1", thread_id="child-thread", is_subagent_runtime=True),
        "tool-1",
    )

    assert "只能在主智能体中使用" in result.update["messages"][0].content
    assert "activated_skills" not in result.update


@pytest.mark.asyncio
async def test_install_skill_git_source_requires_skill_names():
    """Git 来源未提供 skill_names 时返回明确错误提示。"""
    result = await install_skill_module._run_install_task(
        "owner/repo",
        _runtime(uid="user-1", thread_id="thread-1"),
        "tool-1",
    )

    assert "必须通过 skill_names 指定技能名称" in result.update["messages"][0].content


@pytest.mark.asyncio
async def test_install_skill_rejects_empty_source():
    """空白 Skill 来源被拒绝并返回错误消息。"""
    result = await install_skill_module._run_install_task(
        " ",
        _runtime(uid="user-1", thread_id="thread-1"),
        "tool-1",
    )

    assert "Skill 来源不能为空" in result.update["messages"][0].content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("configured_skills", "expected_skills"),
    [
        ([], ["existing-skill", "new-skill"]),
        (["existing-skill"], ["existing-skill", "new-skill"]),
    ],
)
async def test_enable_skills_updates_explicit_agent_selection(monkeypatch, configured_skills, expected_skills):
    """显式 skills 白名单被追加新 Skill、去重，并同步写入资源访问范围与 updated_by。"""
    conv = SimpleNamespace(uid="user-1", agent_id="agent-1")
    agent = SimpleNamespace(
        created_by="user-1",
        config_json={"context": {"skills": configured_skills, "model": "provider:model"}},
    )
    calls = {}

    class FakeConversationRepository:
        """按 thread_id 返回固定会话的仓储替身。"""
        def __init__(self, db):
            """保存数据库会话。"""
            self.db = db

        async def get_conversation_by_thread_id(self, thread_id):
            """记录 thread_id 并返回固定会话。"""
            calls["thread_id"] = thread_id
            return conv

    class FakeAgentRepository:
        """按 slug 返回固定 Agent 并记录更新操作的仓储替身。"""
        def __init__(self, db):
            """保存数据库会话。"""
            self.db = db

        async def get_by_slug(self, slug):
            """记录查询 slug 并返回固定 Agent。"""
            calls["agent_slug"] = slug
            return agent

        async def update(self, agent_arg, **kwargs):
            """记录更新参数并返回原 Agent 对象。"""
            calls["update"] = {"agent": agent_arg, **kwargs}
            return agent_arg

    monkeypatch.setattr(
        "copiaclaw.repositories.conversation_repository.ConversationRepository",
        FakeConversationRepository,
    )
    monkeypatch.setattr("copiaclaw.repositories.agent_repository.AgentRepository", FakeAgentRepository)

    result = await skill_service.enable_personal_skills_for_agent_config(
        SimpleNamespace(),
        thread_id="thread-1",
        uid="user-1",
        skill_slugs=["existing-skill", "new-skill"],
    )

    assert result is True
    assert calls["thread_id"] == "thread-1"
    assert calls["agent_slug"] == "agent-1"
    assert calls["update"]["updated_by"] == "user-1"
    assert calls["update"]["config_json"] == {"context": {"skills": expected_skills}}
    assert calls["update"]["config_resource_access"] == {"skills": {"existing-skill", "new-skill"}}


@pytest.mark.asyncio
@pytest.mark.parametrize("configured_skills", [None, ["new-skill"]])
async def test_enable_skills_skips_update_for_all_mode_or_unchanged_selection(monkeypatch, configured_skills):
    """skills 为 None（全量模式）或已包含新 Skill 时不写 Agent 配置，返回成功。"""
    conv = SimpleNamespace(uid="user-1", agent_id="agent-1")
    agent = SimpleNamespace(
        created_by="user-1",
        config_json={"context": {"skills": configured_skills}},
    )

    class FakeConversationRepository:
        """按 thread_id 返回固定会话的极简仓储替身。"""
        def __init__(self, _db):
            """数据库参数占位，不保存状态。"""
            pass

        async def get_conversation_by_thread_id(self, _thread_id):
            """忽略 thread_id 并返回固定会话。"""
            return conv

    class FakeAgentRepository:
        """始终返回固定 Agent 且禁止执行更新的仓储替身。"""
        def __init__(self, _db):
            """数据库参数占位，不保存状态。"""
            pass

        async def get_by_slug(self, _slug):
            """忽略 slug 并返回固定 Agent。"""
            return agent

        async def update(self, *_args, **_kwargs):
            """断言无需更新；若被调用立即失败。"""
            raise AssertionError("无需更新 Agent 配置")

    monkeypatch.setattr(
        "copiaclaw.repositories.conversation_repository.ConversationRepository",
        FakeConversationRepository,
    )
    monkeypatch.setattr("copiaclaw.repositories.agent_repository.AgentRepository", FakeAgentRepository)

    assert await skill_service.enable_personal_skills_for_agent_config(
        SimpleNamespace(),
        thread_id="thread-1",
        uid="user-1",
        skill_slugs=["new-skill"],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("runtime_uid", "agent", "must_not_call"),
    [
        ("user-1", SimpleNamespace(created_by="admin", config_json={"context": {}}), "update"),
        ("other-user", None, "get_by_slug"),
    ],
)
async def test_enable_skills_does_not_update_unowned_agent(monkeypatch, runtime_uid: str, agent, must_not_call: str):
    """非 Agent 所有者或非会话所有者不修改配置，返回 False 且不调用对应的越权仓储方法。"""
    conv = SimpleNamespace(uid="user-1", agent_id="agent-1")
    calls = {}

    class FakeConversationRepository:
        """固定返回目标会话的仓储替身。"""
        def __init__(self, db):
            """保存数据库会话。"""
            self.db = db

        async def get_conversation_by_thread_id(self, _thread_id):
            """忽略 thread_id 并返回固定会话。"""
            return conv

    class FakeAgentRepository:
        """记录查询与更新调用、返回固定 Agent 的仓储替身。"""
        def __init__(self, db):
            """保存数据库会话。"""
            self.db = db

        async def get_by_slug(self, _slug):
            """记录查询调用并返回固定 Agent。"""
            calls["get_by_slug"] = True
            return agent

        async def update(self, *_args, **_kwargs):
            """记录更新调用，不修改状态。"""
            calls["update"] = True

    monkeypatch.setattr(
        "copiaclaw.repositories.conversation_repository.ConversationRepository",
        FakeConversationRepository,
    )
    monkeypatch.setattr("copiaclaw.repositories.agent_repository.AgentRepository", FakeAgentRepository)

    result = await skill_service.enable_personal_skills_for_agent_config(
        SimpleNamespace(),
        thread_id="thread-1",
        uid=runtime_uid,
        skill_slugs=["new-skill"],
    )

    assert result is False
    assert must_not_call not in calls


def test_prepare_skill_from_sandbox_uses_sandbox_api_without_host_path_resolution(monkeypatch, tmp_path: Path):
    """从沙盒路径准备 Skill 时通过沙盒 API 列目录与下载文件，不解析宿主机路径，并落盘到暂存目录。"""
    remote_dir = "/home/gem/user-data/demo-skill"

    class FakeProvisionerSandboxBackend:
        """模拟 ProvisionerSandboxBackend 的最小沙盒后端。"""
        def __init__(self, *, thread_id, uid, workdir_path, create_if_missing):
            """校验构造参数并记录 scope。"""
            assert thread_id == "thread-1"
            assert uid == "user-1"
            assert workdir_path is None
            assert create_if_missing is True

        def ls(self, path):
            """校验列目录路径并返回含 SKILL.md 的条目列表。"""
            assert path == remote_dir
            return SimpleNamespace(
                error=None,
                entries=[{"path": f"{remote_dir}/SKILL.md", "is_dir": False, "size": 6}],
            )

        def download_files(self, paths):
            """校验下载路径并返回 SKILL.md 内容字节。"""
            assert paths == [f"{remote_dir}/SKILL.md"]
            return [SimpleNamespace(error=None, content=b"# demo")]

    monkeypatch.setattr(sandbox_backend_module, "ProvisionerSandboxBackend", FakeProvisionerSandboxBackend)

    staging = install_skill_module._prepare_skill_from_sandbox(
        remote_dir,
        "thread-1",
        "user-1",
        tmp_path / "staging",
    )

    assert (staging / "SKILL.md").read_text(encoding="utf-8") == "# demo"


def test_prepare_skill_from_sandbox_preserves_download_error_message(monkeypatch, tmp_path: Path):
    """沙盒文件下载失败时抛出 ValueError，并在错误消息中保留下载失败语义。"""
    remote_dir = "/home/gem/user-data/demo-skill"

    class FakeProvisionerSandboxBackend:
        """模拟 ProvisionerSandboxBackend 的沙盒后端，下载固定返回失败。"""
        def __init__(self, *, thread_id, uid, workdir_path, create_if_missing):
            """校验构造参数。"""
            assert thread_id == "thread-1"
            assert uid == "user-1"
            assert workdir_path is None
            assert create_if_missing is True

        def ls(self, _path):
            """返回包含 SKILL.md 的固定条目列表。"""
            return SimpleNamespace(
                error=None,
                entries=[{"path": f"{remote_dir}/SKILL.md", "is_dir": False, "size": 1}],
            )

        def download_files(self, _paths):
            """模拟下载失败并返回带 error 标记的结果对象。"""
            return [SimpleNamespace(error="read_failed", content=None)]

    monkeypatch.setattr(sandbox_backend_module, "ProvisionerSandboxBackend", FakeProvisionerSandboxBackend)

    with pytest.raises(ValueError, match="下载沙盒文件失败"):
        install_skill_module._prepare_skill_from_sandbox(
            remote_dir,
            "thread-1",
            "user-1",
            tmp_path / "staging",
        )
