"""覆盖远程 Skill 安装能力：来源白名单归一化、CLI 输出解析、一次性 Sandbox 执行与清理契约，以及批量准备的部分成功与资源回收。"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from copiaclaw.agents.skills import remote_install as svc


@pytest.fixture(autouse=True)
def remote_skill_source_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    """为所有测试提供固定允许主机白名单，隔离真实远程 Skill 来源策略配置。"""
    async def get_policy(_db=None) -> dict[str, list[str]]:
        """返回测试用远程 Skill 来源白名单。"""
        return {"allowed_hosts": ["github.com", "modelscope.cn"]}

    monkeypatch.setattr(svc, "remote_skill_source_policy", SimpleNamespace(get=get_policy))


class _FakeRemoteSkillSandbox:
    """记录调用并可控返回或失败的内存沙盒替身，隔离远程 Skill CLI 与下载行为。"""
    def __init__(self, *, output: str = "installed", available: set[str] | None = None, run_error: bool = False):
        """初始化 CLI 输出、可下载 Skill 集合、失败开关与调用记录。"""
        self.output = output
        self.available = available or set()
        self.run_error = run_error
        self.calls: list[list[str]] = []
        self.download_calls: list[str] = []
        self.cleaned = False

    async def run(self, args: list[str]) -> str:
        """记录一次 CLI 参数调用，按 run_error 决定抛错或返回预设输出。"""
        self.calls.append(args)
        if self.run_error:
            raise ValueError("CLI failed")
        return self.output

    async def download_skill(self, name: str, target_dir: Path) -> None:
        """记录下载请求，仅当技能在可下载集合中时创建目标目录，否则模拟缺失失败。"""
        self.download_calls.append(name)
        if name not in self.available:
            raise ValueError("missing")
        target_dir.mkdir(parents=True)

    async def cleanup(self) -> None:
        """标记沙盒已清理；测试可覆盖此方法以模拟清理失败。"""
        self.cleaned = True


def _use_fake_sandbox(monkeypatch: pytest.MonkeyPatch, sandbox: _FakeRemoteSkillSandbox) -> None:
    """把远程 Skill 服务的沙盒创建入口替换为返回指定替身的工厂。"""
    monkeypatch.setattr(svc, "_RemoteSkillSandbox", SimpleNamespace(create=lambda: sandbox))


@pytest.mark.parametrize(
    ("source", "allowed_hosts", "expected"),
    [
        ("anthropics/skills", ["github.com", "modelscope.cn"], "https://github.com/anthropics/skills"),
        (
            "https://github.com/anthropics/skills.git",
            ["github.com", "modelscope.cn"],
            "https://github.com/anthropics/skills",
        ),
        (
            "https://modelscope.cn/skills/@pskoett/self-improving-agent/",
            ["github.com", "modelscope.cn"],
            "https://modelscope.cn/skills/@pskoett/self-improving-agent",
        ),
        (
            "https://skills.example.com/catalog/demo/",
            ["skills.example.com"],
            "https://skills.example.com/catalog/demo",
        ),
        ("anthropics/skills", [" GitHub.com. "], "https://github.com/anthropics/skills"),
    ],
)
def test_normalize_source_accepts_allowed_skill_sources(
    source: str,
    allowed_hosts: list[str],
    expected: str,
) -> None:
    """校验白名单内 source 归一化：owner/repo 补全为 GitHub HTTPS，GitHub/modelscope/自定义主机去尾斜杠与 .git 后缀，并容忍主机大小写与空白。"""
    assert svc._normalize_source(source, allowed_hosts) == expected


@pytest.mark.parametrize(
    "source",
    [
        "https://example.com/skills/demo",
        "https://sub.modelscope.cn/skills/demo",
        "https://www.github.com/anthropics/skills",
        "http://modelscope.cn/skills/demo",
        "file:///tmp/skills",
        "https://modelscope.cn/skills/demo?download=1",
        "../..",
        "./repo",
        "owner/..",
    ],
)
def test_normalize_source_rejects_sources_outside_allowlist(
    source: str,
) -> None:
    """拒绝不允许主机、子域欺骗、非 HTTPS、带查询串或路径穿越的来源，统一以白名单错误失败。"""
    with pytest.raises(ValueError, match="远程 Skill 来源白名单"):
        svc._normalize_source(source, ["github.com", "modelscope.cn"])


def test_normalize_source_rejects_all_sources_when_allowlist_is_empty() -> None:
    """空白名单时即使合法仓库简写也必须拒绝。"""
    with pytest.raises(ValueError, match="远程 Skill 来源白名单"):
        svc._normalize_source("anthropics/skills", [])


def test_parse_available_skills_from_cli_output() -> None:
    """从带 ANSI 控制符与标题的 skills CLI 列表中解析技能名和描述，忽略装饰行。"""
    output = """
    \x1b[38;5;250m███████╗\x1b[0m
    ◇  Available Skills
    Claude Api

        claude-api

          Build apps with the Claude API.

    Example Skills

        frontend-design

          Create distinctive frontend interfaces.

    └  Use --skill <name> to install specific skills
    """

    skills = svc._parse_available_skills(output)

    assert skills == [
        {"name": "claude-api", "description": "Build apps with the Claude API."},
        {"name": "frontend-design", "description": "Create distinctive frontend interfaces."},
    ]


@pytest.mark.asyncio
async def test_list_remote_skills_uses_isolated_home(monkeypatch: pytest.MonkeyPatch):
    """列远程技能应构造固定的 npx skills add ... --list 调用，解析结果并在结束后清理一次性沙盒。"""
    sandbox = _FakeRemoteSkillSandbox(
        output="""
        ◇  Available Skills

            frontend-design

              Create distinctive frontend interfaces.

        └  Use --skill <name> to install specific skills
        """
    )
    _use_fake_sandbox(monkeypatch, sandbox)

    items = await svc.list_remote_skills("anthropics/skills")

    assert items == [{"name": "frontend-design", "description": "Create distinctive frontend interfaces."}]
    assert sandbox.calls == [["npx", "-y", "skills", "add", "https://github.com/anthropics/skills", "--list"]]
    assert sandbox.cleaned is True


@pytest.mark.asyncio
async def test_remote_skill_sandbox_executes_cli_through_provisioner_backend():
    """Sandbox.run 通过 provisioner backend 执行带隔离 HOME 与工作目录的 CLI 命令，并返回其后端输出。"""
    calls: list[str] = []

    class FakeBackend:
        """记录执行命令并返回成功结果的假 provisioner 后端。"""
        def execute(self, command: str, *, timeout: int):
            """断言使用固定 CLI 超时，记录完整命令并返回成功结果。"""
            assert timeout == svc.CLI_TIMEOUT_SECONDS
            calls.append(command)
            return SimpleNamespace(output="done", exit_code=0)

    sandbox = svc._RemoteSkillSandbox(
        thread_id="remote-skill-test",
        home=f"{svc.REMOTE_SKILL_SANDBOX_ROOT}/.remote-skill-test",
        backend=FakeBackend(),
    )

    output = await sandbox.run(["npx", "-y", "skills", "add", "https://github.com/owner/repo", "--list"])

    assert output == "done"
    assert len(calls) == 1
    assert f"HOME={sandbox.home}" in calls[0]
    assert "npx -y skills add https://github.com/owner/repo --list" in calls[0]


@pytest.mark.asyncio
async def test_remote_skill_sandbox_rejects_incomplete_command() -> None:
    """CLI 执行结果缺少明确退出码时按失败处理，并携带后端输出诊断。"""
    class FakeBackend:
        """返回无退出码输出的假 provisioner 后端。"""
        def execute(self, _command: str, *, timeout: int):
            """返回 exit_code=None 的不完整执行结果。"""
            assert timeout == svc.CLI_TIMEOUT_SECONDS
            return SimpleNamespace(output="still running", exit_code=None)

    sandbox = svc._RemoteSkillSandbox(
        thread_id="remote-skill-test",
        home=f"{svc.REMOTE_SKILL_SANDBOX_ROOT}/.remote-skill-test",
        backend=FakeBackend(),
    )

    with pytest.raises(ValueError, match="still running"):
        await sandbox.run(["npx", "-y", "skills", "add", "https://github.com/owner/repo", "--list"])


def test_remote_skill_sandbox_uses_unique_workspace_uid(monkeypatch: pytest.MonkeyPatch):
    """创建远程技能沙盒时以唯一 thread_id 同时作为 workspace uid，并关闭环境变量继承。"""
    captured: dict[str, str | bool] = {}

    class FakeBackend:
        """捕获创建参数的假 provisioner 后端。"""
        def __init__(self, *, thread_id, uid, inherit_env):
            """记录 thread_id、uid 与 inherit_env 到共享字典。"""
            captured["thread_id"] = thread_id
            captured["uid"] = uid
            captured["inherit_env"] = inherit_env

    monkeypatch.setattr(svc, "ProvisionerSandboxBackend", FakeBackend)
    sandbox = svc._RemoteSkillSandbox.create()

    assert captured == {"thread_id": sandbox.thread_id, "uid": sandbox.thread_id, "inherit_env": False}


@pytest.mark.asyncio
async def test_prepare_remote_skills_batch_downloads_duplicate_skill_once(monkeypatch: pytest.MonkeyPatch):
    """批量准备中重复请求的同一 Skill 只下载一次，并为每个结果复用同一 source_dir。"""
    sandbox = _FakeRemoteSkillSandbox(available={"frontend-design"})
    _use_fake_sandbox(monkeypatch, sandbox)

    preparation = await svc.prepare_remote_skills_batch(
        source="anthropics/skills",
        skills=["frontend-design", "frontend-design"],
    )
    try:
        assert [item["success"] for item in preparation.results] == [True, True]
        assert sandbox.download_calls == ["frontend-design"]
        assert preparation.results[0]["source_dir"] == preparation.results[1]["source_dir"]
    finally:
        await preparation.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("skills", "available", "expected_results", "expected_cli_skills"),
    [
        (
            ["skill-a", "skill-b", "skill-c"],
            {"skill-a", "skill-c"},
            [
                {"slug": "skill-a", "success": True},
                {"slug": "skill-b", "success": False, "error": "skills CLI 未生成预期的技能目录"},
                {"slug": "skill-c", "success": True},
            ],
            ["skill-a", "skill-b", "skill-c"],
        ),
        (
            ["valid-skill", "Bad Name", "another-valid"],
            {"valid-skill"},
            [
                {"slug": "valid-skill", "success": True},
                {"slug": "Bad Name", "success": False, "error": "skill 名称不合法"},
                {"slug": "another-valid", "success": False, "error": "skills CLI 未生成预期的技能目录"},
            ],
            ["valid-skill", "another-valid"],
        ),
    ],
)
async def test_prepare_remote_skills_batch_preserves_partial_results(
    monkeypatch: pytest.MonkeyPatch,
    skills: list[str],
    available: set[str],
    expected_results: list[dict],
    expected_cli_skills: list[str],
):
    """批量准备保留逐项成功与失败结果：非法名称不传给 CLI 并返回名称错误，合法但未生成的项返回目录缺失错误，所有合法名称在一次 CLI 调用中传入。"""
    sandbox = _FakeRemoteSkillSandbox(available=available)
    _use_fake_sandbox(monkeypatch, sandbox)

    preparation = await svc.prepare_remote_skills_batch(source="test/repo", skills=skills)
    try:
        results = [
            {key: value for key, value in result.items() if key != "source_dir"} for result in preparation.results
        ]
        assert results == expected_results
        assert len(sandbox.calls) == 1
        cli_skill_names = [
            sandbox.calls[0][index + 1] for index, arg in enumerate(sandbox.calls[0]) if arg == "--skill"
        ]
        assert cli_skill_names == expected_cli_skills
    finally:
        await preparation.cleanup()


@pytest.mark.asyncio
async def test_prepare_remote_skills_batch_removes_temp_home_when_sandbox_cleanup_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """沙盒清理抛错时仍必须删除宿主临时 HOME 目录，并向上传播清理错误。"""
    sandbox = _FakeRemoteSkillSandbox(available={"frontend-design"})

    async def fail_cleanup() -> None:
        """模拟沙盒清理失败。"""
        raise RuntimeError("cleanup failed")

    def make_temp_home(*_args, **_kwargs) -> str:
        """在 tmp_path 下创建可观察的临时 HOME 并返回其路径。"""
        temp_home = tmp_path / "remote-home"
        temp_home.mkdir()
        return str(temp_home)

    sandbox.cleanup = fail_cleanup
    _use_fake_sandbox(monkeypatch, sandbox)
    monkeypatch.setattr(svc.tempfile, "mkdtemp", make_temp_home)

    with pytest.raises(RuntimeError, match="cleanup failed"):
        await svc.prepare_remote_skills_batch(
            source="anthropics/skills",
            skills=["frontend-design"],
        )

    assert not (tmp_path / "remote-home").exists()


@pytest.mark.asyncio
async def test_prepare_remote_skills_batch_creates_sandbox_before_temp_home(monkeypatch: pytest.MonkeyPatch):
    """沙盒创建失败时不得提前创建宿主临时目录，错误直接传播。"""
    def fail_create():
        """模拟沙盒提供者初始化失败。"""
        raise RuntimeError("provider init failed")

    monkeypatch.setattr(svc, "_RemoteSkillSandbox", SimpleNamespace(create=fail_create))
    monkeypatch.setattr(
        svc.tempfile,
        "mkdtemp",
        lambda **_kwargs: pytest.fail("Sandbox 初始化失败时不应创建宿主临时目录"),
    )

    with pytest.raises(RuntimeError, match="provider init failed"):
        await svc.prepare_remote_skills_batch(source="anthropics/skills", skills=["frontend-design"])


@pytest.mark.asyncio
async def test_remote_skill_sandbox_cleanup_surfaces_release_failure(
    monkeypatch: pytest.MonkeyPatch,
):
    """沙盒清理按 thread_id/uid 调用 provider release（带删除失败清缓存选项），并将释放失败传播给调用方。"""
    release_calls: list[tuple[tuple, dict]] = []

    class FakeProvider:
        """记录 release 调用并强制失败的假沙盒提供者。"""
        def release(self, *_args, **_kwargs):
            """记录调用参数并抛出释放失败。"""
            release_calls.append((_args, _kwargs))
            raise RuntimeError("release failed")

    monkeypatch.setattr(svc, "get_sandbox_provider", lambda: FakeProvider())
    sandbox = svc._RemoteSkillSandbox(
        thread_id="remote-skill-test",
        home="/home/gem/user-data/outputs/.remote-skill-test",
        backend=SimpleNamespace(),
    )

    with pytest.raises(RuntimeError, match="release failed"):
        await sandbox.cleanup()

    assert release_calls == [
        (
            ("remote-skill-test",),
            {
                "uid": "remote-skill-test",
                "clear_cache_on_delete_failure": True,
            },
        )
    ]


def test_parse_search_skills() -> None:
    """从 skills CLI 搜索结果解析 source、name 与 installs（缺失安装量时为空字符串）。"""
    output = """
    Install with npx skills add <owner/repo@skill>

    vercel-labs/agent-skills@web-design-guidelines 339.3K installs
    └ https://skills.sh/vercel-labs/agent-skills/web-design-guidelines

    xixu-me/skills@secure-linux-web-hosting 158.6K installs
    └ https://skills.sh/xixu-me/skills/secure-linux-web-hosting

    anthropics/skills@webapp-testing
    └ https://skills.sh/anthropics/skills/webapp-testing
    """

    results = svc._parse_search_skills(output)
    assert results == [
        {
            "source": "vercel-labs/agent-skills",
            "name": "web-design-guidelines",
            "installs": "339.3K installs",
        },
        {
            "source": "xixu-me/skills",
            "name": "secure-linux-web-hosting",
            "installs": "158.6K installs",
        },
        {
            "source": "anthropics/skills",
            "name": "webapp-testing",
            "installs": "",
        },
    ]


@pytest.mark.asyncio
async def test_search_remote_skills(monkeypatch: pytest.MonkeyPatch) -> None:
    """搜索远程 Skill 应调用固定 npx skills find 命令、解析结果并清理一次性沙盒。"""
    sandbox = _FakeRemoteSkillSandbox(
        output="""
        vercel-labs/agent-skills@web-design-guidelines 339.3K installs
        """
    )
    _use_fake_sandbox(monkeypatch, sandbox)

    items = await svc.search_remote_skills("web")
    assert items == [
        {
            "source": "vercel-labs/agent-skills",
            "name": "web-design-guidelines",
            "installs": "339.3K installs",
        }
    ]
    assert sandbox.calls == [["npx", "-y", "skills", "find", "web"]]
    assert sandbox.cleaned is True
