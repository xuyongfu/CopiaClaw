"""Skill 领域服务单元测试：覆盖权限与共享范围、导入/内置初始化、投影同步、个人 Skill 隔离及文件管理边界。"""
from __future__ import annotations

import asyncio
import io
import json
import socket
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from copiaclaw.agents.skills import service as svc
from copiaclaw.agents.toolkits import service as tool_service
from copiaclaw.storage.postgres.models_business import Skill, User


_MULTIPROCESS_SKILL_SYNC_SCRIPT = """
import json
import os
import select
import sys
import traceback
from pathlib import Path
from copiaclaw.agents.skills import service

save_dir, uid, encoded_sources = sys.argv[1:]
sources = json.loads(encoded_sources)
service.get_skill_projection_dir = lambda: Path(save_dir) / "skill-projections"

ready_read, ready_write = os.pipe()
release_read, release_write = os.pipe()
done_read, done_write = os.pipe()
started_read, started_write = os.pipe()

holder_pid = os.fork()
if holder_pid == 0:
    os.close(ready_read)
    os.close(release_write)
    os.close(done_read)
    os.close(done_write)
    os.close(started_read)
    os.close(started_write)
    with service._user_skills_file_lock(uid):
        os.write(ready_write, b"ready")
        os.read(release_read, 1)
    os._exit(0)

os.close(ready_write)
os.close(release_read)
os.read(ready_read, 5)

worker_pid = os.fork()
if worker_pid == 0:
    os.close(ready_read)
    os.close(release_write)
    os.close(done_read)
    os.close(started_read)
    try:
        os.write(started_write, b"started")
        service.sync_user_accessible_skills(uid, sources)
        os.write(done_write, b"done")
    except BaseException:
        traceback.print_exc()
        os._exit(1)
    os._exit(0)

os.close(done_write)
os.close(started_write)
os.read(started_read, 7)
blocked = not bool(select.select([done_read], [], [], 0.5)[0])
os.write(release_write, b"x")
os.close(release_write)
finished = bool(select.select([done_read], [], [], 10)[0])
holder_code = os.waitstatus_to_exitcode(os.waitpid(holder_pid, 0)[1])
worker_code = os.waitstatus_to_exitcode(os.waitpid(worker_pid, 0)[1])
if not blocked or not finished or holder_code or worker_code:
    raise SystemExit(1)
raise SystemExit(0)
"""


def _build_zip(files: dict[str, str]) -> bytes:
    """把文件名到内容映射打包为 ZIP 字节流供上传测试使用。"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path, content in files.items():
            zf.writestr(path, content)
    return buf.getvalue()


def _user(uid: str = "root", role: str = "admin") -> User:
    """构造带指定 uid 与角色的 User 模型实例。"""
    return User(username=uid, uid=uid, password_hash="x", role=role, department_id=1)


class _UnitOfWork:
    """提供空提交/回滚的最小工作单元桩。"""
    async def commit(self) -> None:
        """提交桩，行为为空操作。"""
        pass

    async def rollback(self) -> None:
        """回滚桩，行为为空操作。"""
        pass


@pytest.fixture(autouse=True)
def _isolated_skill_storage(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """每个 Skill unit 使用独立的显式存储域。"""
    monkeypatch.setenv("COPIACLAW_LEGACY_STORAGE_DIR", str(tmp_path))
    monkeypatch.setenv("COPIACLAW_SKILL_DATA_DIR", str(tmp_path / "skill-sources"))
    monkeypatch.setenv("COPIACLAW_SKILL_PROJECTION_DIR", str(tmp_path / "skill-projections"))
    monkeypatch.setenv("COPIACLAW_RUNTIME_DIR", str(tmp_path / "runtime"))


def test_allowed_skill_access_levels_by_role():
    """按角色返回允许的共享访问级别：普通用户仅 user，管理员与超管包含 global/department/user。"""
    assert svc.get_allowed_skill_access_levels(_user(role="user")) == ["user"]
    assert svc.get_allowed_skill_access_levels(_user(role="admin")) == ["global", "department", "user"]
    assert svc.get_allowed_skill_access_levels(_user(role="superadmin")) == ["global", "department", "user"]


@pytest.mark.asyncio
async def test_prepare_remote_skill_install_stages_success_and_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """远程 Skill 安装准备需校验 slug 唯一性、逐项标记成功/失败，并在返回草稿前清理准备产物。"""
    valid_dir = tmp_path / "remote-pdf"
    invalid_dir = tmp_path / "remote-broken"
    valid_dir.mkdir()
    invalid_dir.mkdir()
    (valid_dir / "SKILL.md").write_text(
        "---\nname: pdf\ndescription: PDF operations\n---\n# PDF\n",
        encoding="utf-8",
    )

    class FakeRepo:
        """只提供 exists_slug 的 Skill 仓库桩。"""
        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def exists_slug(self, _slug: str) -> bool:
            """固定返回 False 表示 slug 未被占用。"""
            return False

    class FakePreparation:
        """保存远程批量准备结果与清理回调状态的替身。"""
        results = [
            {"slug": "pdf", "success": True, "source_dir": valid_dir},
            {"slug": "broken", "success": True, "source_dir": invalid_dir},
        ]
        cleaned = False

        async def cleanup(self):
            """标记清理已执行。"""
            self.cleaned = True

    preparation = FakePreparation()

    async def fake_prepare_remote_skills_batch(*, source, skills):
        """断言远程来源与请求 skill 列表后返回预置准备结果。"""
        assert source == "anthropics/skills"
        assert skills == ["pdf", "broken"]
        return preparation

    monkeypatch.setattr(svc, "SkillRepository", FakeRepo)
    monkeypatch.setattr(
        "copiaclaw.agents.skills.remote_install.prepare_remote_skills_batch",
        fake_prepare_remote_skills_batch,
    )
    draft = await svc.prepare_remote_skill_install(
        None,
        source="anthropics/skills",
        skills=["pdf", "broken"],
        operator=_user(),
    )

    assert [item["success"] for item in draft["items"]] == [True, False]
    assert preparation.cleaned is True


@pytest.mark.asyncio
async def test_list_visible_skills_for_management_includes_owned_disabled_and_enabled_shared(
    monkeypatch: pytest.MonkeyPatch,
):
    """管理可见列表应包含自有禁用 Skill 以及同时授予读和管理权限的共享 Skill（无论启停），排除无关 Skill。"""
    items = [
        Skill(
            slug="owned-disabled",
            name="owned-disabled",
            description="",
            created_by="root",
            enabled=False,
            share_config={"version": 2, "read_scope": None, "manage_scope": None},
        ),
        Skill(
            slug="shared-enabled",
            name="shared-enabled",
            description="",
            created_by="other",
            enabled=True,
            share_config={
                "version": 2,
                "read_scope": {"access_level": "user", "user_uids": ["root"]},
                "manage_scope": {"access_level": "user", "user_uids": ["root"]},
            },
        ),
        Skill(
            slug="shared-disabled",
            name="shared-disabled",
            description="",
            created_by="other",
            enabled=False,
            share_config={
                "version": 2,
                "read_scope": {"access_level": "user", "user_uids": ["root"]},
                "manage_scope": {"access_level": "user", "user_uids": ["root"]},
            },
        ),
        Skill(
            slug="unrelated",
            name="unrelated",
            description="",
            created_by="other",
            enabled=True,
            share_config={"version": 2, "read_scope": None, "manage_scope": None},
        ),
    ]

    class FakeRepo:
        """返回预置全部 Skill 列表的仓库桩。"""
        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def list_all(self):
            """返回构造时预置的 Skill 列表。"""
            return items

    monkeypatch.setattr(svc, "SkillRepository", FakeRepo)

    visible = await svc.list_visible_skills_for_management(None, _user("root", role="user"))

    assert [item.slug for item in visible] == ["owned-disabled", "shared-enabled", "shared-disabled"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "skill,operator",
    [
        (
            Skill(
                slug="owned-disabled",
                name="owned-disabled",
                description="",
                created_by="root",
                enabled=False,
                share_config={"version": 2, "read_scope": None, "manage_scope": None},
            ),
            _user("root", role="user"),
        ),
        (
            Skill(
                slug="admin-disabled",
                name="admin-disabled",
                description="",
                created_by="other",
                enabled=False,
                share_config={
                    "version": 2,
                    "read_scope": {"access_level": "global"},
                    "manage_scope": {"access_level": "global"},
                },
            ),
            _user("root", role="admin"),
        ),
        (
            Skill(
                slug="shared-enabled",
                name="shared-enabled",
                description="",
                created_by="other",
                enabled=True,
                share_config={
                    "version": 2,
                    "read_scope": {"access_level": "user", "user_uids": ["root"]},
                    "manage_scope": {"access_level": "user", "user_uids": ["root"]},
                },
            ),
            _user("root", role="user"),
        ),
    ],
)
async def test_management_readable_skill_allows_manageable_disabled_and_enabled_shared(
    monkeypatch: pytest.MonkeyPatch,
    skill: Skill,
    operator: User,
):
    """拥有管理权限时，自有禁用、全局管理以及用户授权的共享 Skill 均可被管理读取。"""
    class FakeRepo:
        """按 slug 返回预置 Skill 的仓库桩。"""
        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def get_by_slug(self, slug: str):
            """断言查询 slug 匹配后返回预置 Skill。"""
            assert slug == skill.slug
            return skill

    monkeypatch.setattr(svc, "SkillRepository", FakeRepo)

    result = await svc.get_management_readable_skill_or_raise(None, operator, skill.slug)

    assert result is skill


@pytest.mark.asyncio
async def test_management_readable_skill_allows_disabled_user_shared_manager(monkeypatch: pytest.MonkeyPatch):
    """对禁用但明确授予 user 级管理权限的共享 Skill，管理者仍可进行管理读取。"""
    skill = Skill(
        slug="shared-disabled",
        name="shared-disabled",
        description="",
        created_by="other",
        enabled=False,
        share_config={
            "version": 2,
            "read_scope": {"access_level": "user", "user_uids": ["root"]},
            "manage_scope": {"access_level": "user", "user_uids": ["root"]},
        },
    )

    class FakeRepo:
        """按 slug 返回预置 Skill 的仓库桩。"""
        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def get_by_slug(self, slug: str):
            """断言查询 slug 匹配后返回预置 Skill。"""
            assert slug == skill.slug
            return skill

    monkeypatch.setattr(svc, "SkillRepository", FakeRepo)

    result = await svc.get_management_readable_skill_or_raise(None, _user("root", role="user"), skill.slug)

    assert result is skill


@pytest.mark.asyncio
async def test_runtime_access_still_excludes_disabled_shared_skill(monkeypatch: pytest.MonkeyPatch):
    """管理可见性不得放宽运行时访问：禁用共享 Skill 既不可直接访问，也不出现在可访问列表中。"""
    skill = Skill(
        slug="shared-disabled",
        name="shared-disabled",
        description="",
        created_by="other",
        enabled=False,
        share_config={
            "version": 2,
            "read_scope": {"access_level": "user", "user_uids": ["root"]},
            "manage_scope": {"access_level": "user", "user_uids": ["root"]},
        },
    )

    class FakeRepo:
        """返回空启用列表的 Skill 仓库桩。"""
        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def list_enabled(self):
            """固定返回空启用 Skill 列表。"""
            return []

    monkeypatch.setattr(svc, "SkillRepository", FakeRepo)

    async def no_personal_skills(_uid):
        """返回空个人 Skill 列表的异步桩。"""
        return []

    monkeypatch.setattr(svc, "list_personal_skills", no_personal_skills)

    assert svc.user_can_access_skill(_user("root", role="user"), skill) is False
    assert await svc.list_accessible_skills(None, _user("root", role="user")) == []


@pytest.mark.asyncio
async def test_normal_user_skill_upload_draft_defaults_to_personal_read_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):

    """普通用户上传草稿默认共享范围为仅本人可读，且可选访问级别仅限 user。"""
    class FakeRepo:
        """只提供 exists_slug 的 Skill 仓库桩。"""
        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def exists_slug(self, _slug: str) -> bool:
            """固定返回 False 表示 slug 未被占用。"""
            return False

    monkeypatch.setattr(svc, "SkillRepository", FakeRepo)

    draft = await svc.prepare_skill_upload(
        None,
        filename="SKILL.md",
        file_bytes=b"---\nname: demo\ndescription: demo skill\n---\n# Demo\n",
        operator=_user("normal-user", role="user"),
    )

    assert draft["default_share_config"] == {
        "version": 2,
        "read_scope": {"access_level": "user", "department_ids": [], "user_uids": ["normal-user"]},
        "manage_scope": None,
    }
    assert draft["allowed_access_levels"] == ["user"]


@pytest.mark.parametrize(
    "share_config",
    [
        {
            "version": 2,
            "read_scope": {"access_level": "global"},
            "manage_scope": {"access_level": "global"},
        },
        {
            "version": 2,
            "read_scope": {"access_level": "department", "department_ids": [1]},
            "manage_scope": {"access_level": "department", "department_ids": [1]},
        },
    ],
)
@pytest.mark.asyncio
async def test_normal_user_confirm_skill_draft_rejects_wider_share_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    share_config: dict,
):

    """普通用户确认上传草稿时，global 或 department 等越权共享范围必须在创建前被拒绝。"""
    class FakeRepo:
        """阻止创建并在查询时报告 slug 可用的仓库桩。"""
        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def exists_slug(self, _slug: str) -> bool:
            """固定返回 False 表示 slug 可用。"""
            return False

        async def create(self, **_kwargs) -> Skill:
            """断言越权范围不应到达创建步骤。"""
            raise AssertionError("普通用户的越权共享范围应在创建前被拒绝")

    monkeypatch.setattr(svc, "SkillRepository", FakeRepo)
    operator = _user("normal-user", role="user")
    draft = await svc.prepare_skill_upload(
        None,
        filename="SKILL.md",
        file_bytes=b"---\nname: demo\ndescription: demo skill\n---\n# Demo\n",
        operator=operator,
    )

    with pytest.raises(ValueError, match="无权使用该 Skill 共享范围"):
        await svc.confirm_skill_install_draft(
            _UnitOfWork(),
            draft_id=draft["draft_id"],
            share_config=share_config,
            operator=operator,
        )


@pytest.mark.asyncio
async def test_confirm_skill_install_draft_only_processes_selected_slugs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """确认安装草稿只处理显式选中的 slug，并原样返回其已有结果。"""
    draft_dir = tmp_path / "draft"
    draft_dir.mkdir()
    data = {
        "created_by": "root",
        "source_type": "remote",
        "items": [
            {"slug": "alpha", "success": False, "error": "alpha failed"},
            {"slug": "beta", "success": False, "error": "beta failed"},
        ],
    }

    class FakeRepo:
        """忽略数据库会话的仓库占位桩。"""
        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

    monkeypatch.setattr(svc, "_load_skill_draft", lambda _draft_id: (draft_dir, data))
    monkeypatch.setattr(svc, "SkillRepository", FakeRepo)
    results = await svc.confirm_skill_install_draft(
        _UnitOfWork(),
        draft_id="draft-1",
        share_config={
            "version": 2,
            "read_scope": {"access_level": "user", "user_uids": ["root"]},
            "manage_scope": {"access_level": "user", "user_uids": ["root"]},
        },
        slugs=["beta"],
        operator=_user(),
    )

    assert results == [{"slug": "beta", "success": False, "error": "beta failed"}]


@pytest.mark.parametrize(("slugs", "message"), [([], "至少选择一个 Skill"), (["missing"], "草稿外的 Skill")])
@pytest.mark.asyncio
async def test_confirm_skill_install_draft_rejects_invalid_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    slugs: list[str],
    message: str,
):
    """确认草稿时拒绝空选择以及包含草稿外 slug 的选择。"""
    draft_dir = tmp_path / "draft"
    draft_dir.mkdir()
    data = {
        "created_by": "root",
        "source_type": "remote",
        "items": [{"slug": "alpha", "success": True}],
    }
    monkeypatch.setattr(svc, "_load_skill_draft", lambda _draft_id: (draft_dir, data))

    with pytest.raises(ValueError, match=message):
        await svc.confirm_skill_install_draft(
            _UnitOfWork(),
            draft_id="draft-1",
            share_config={
                "version": 2,
                "read_scope": {"access_level": "user", "user_uids": ["root"]},
                "manage_scope": {"access_level": "user", "user_uids": ["root"]},
            },
            slugs=slugs,
            operator=_user(),
        )


def test_parse_skill_markdown_ok():
    """SKILL.md frontmatter 可解析出 slug、名称、描述与元数据。"""
    content = "---\nname: demo-skill\ndescription: demo description\n---\n# Demo\n"
    slug, name, desc, meta = svc._parse_skill_markdown(content)
    assert slug == "demo-skill"
    assert name == "demo-skill"
    assert desc == "demo description"
    assert meta["name"] == "demo-skill"


def test_parse_skill_markdown_supports_display_name_with_slug():
    """frontmatter 同时提供显示名与 slug 时，保留显示名并以 slug 作为标识，同时解析额外元数据。"""
    content = (
        "---\n"
        "name: Word / DOCX\n"
        "slug: word-docx\n"
        "version: 1.0.2\n"
        "homepage: https://clawic.com/skills/word-docx\n"
        "description: Create, inspect, and edit Microsoft Word documents.\n"
        'metadata: {"clawdbot":{"emoji":"📘","os":["linux","darwin","win32"]}}\n'
        "---\n"
        "# Word / DOCX\n"
    )
    slug, name, desc, meta = svc._parse_skill_markdown(content)
    assert slug == "word-docx"
    assert name == "Word / DOCX"
    assert desc == "Create, inspect, and edit Microsoft Word documents."
    assert meta["version"] == "1.0.2"


def test_parse_skill_markdown_requires_frontmatter():
    """缺少 frontmatter 的 SKILL.md 必须抛出 ValueError。"""
    with pytest.raises(ValueError, match="frontmatter"):
        svc._parse_skill_markdown("# missing")


@pytest.fixture
def builtin_skill_specs():
    """加载内置 Skill 规格列表并按 slug 建索引供各测试复用。"""
    return {spec["slug"]: spec for spec in svc.list_builtin_skill_specs()}


def test_image_gen_builtin_skill_spec(builtin_skill_specs):
    """image-gen 内置 Skill 应声明 present_artifacts 工具依赖并提供 SKILL.md。"""
    assert "image-gen" in builtin_skill_specs
    image_gen = builtin_skill_specs["image-gen"]
    assert image_gen["name"] == "image-gen"
    assert image_gen["tool_dependencies"] == ["present_artifacts"]
    assert (image_gen["source_dir"] / "SKILL.md").exists()


def test_html_preview_builtin_skill_spec(builtin_skill_specs):
    """html-preview 内置 Skill 应无工具/MCP 依赖，并在说明中明确 html:preview 代码块缩进与普通 html 块的区别。"""
    assert "html-preview" in builtin_skill_specs
    html_preview = builtin_skill_specs["html-preview"]
    assert html_preview["name"] == "html-preview"
    assert html_preview["tool_dependencies"] == []
    assert html_preview["mcp_dependencies"] == []

    content = (html_preview["source_dir"] / "SKILL.md").read_text(encoding="utf-8")
    assert "```html:preview" in content
    assert "\n    ```html:preview" not in content
    assert "最多只能有 3 个前导空格" in content
    assert "普通 `html` 代码块" in content


def test_deep_research_builtin_skill_includes_html_preview_dependency(builtin_skill_specs):
    """deep-research 内置 Skill 必须依赖 html-preview。"""
    assert builtin_skill_specs["deep-research"]["skill_dependencies"] == ["html-preview"]


def test_knowledge_base_builtin_skill_spec(builtin_skill_specs):
    """knowledge-base 内置 Skill 应暴露知识库检索与文件操作工具依赖并包含 SKILL.md。"""
    assert "knowledge-base" in builtin_skill_specs
    knowledge_base = builtin_skill_specs["knowledge-base"]
    assert knowledge_base["name"] == "knowledge-base"
    assert knowledge_base["tool_dependencies"] == [
        "list_kbs",
        "query_kb",
        "find_kb_document",
        "open_kb_document",
        "get_mindmap",
        "search_file",
        "download_kb_file",
    ]
    assert (knowledge_base["source_dir"] / "SKILL.md").exists()


def test_mysql_reporter_builtin_skill_spec_replaces_reporter_and_deep_reporter(builtin_skill_specs):
    """mysql-reporter 取代旧 reporter/deep-reporter 内置 Skill，声明图表 MCP 依赖并携带 PEP 723 脚本。"""
    assert "reporter" not in builtin_skill_specs
    assert "deep-reporter" not in builtin_skill_specs
    assert "mysql-reporter" in builtin_skill_specs
    mysql_reporter = builtin_skill_specs["mysql-reporter"]
    assert mysql_reporter["name"] == "mysql reporter"
    assert mysql_reporter["tool_dependencies"] == []
    assert mysql_reporter["mcp_dependencies"] == ["mcp-server-chart"]
    assert (mysql_reporter["source_dir"] / "SKILL.md").exists()
    for script_name in ("list_tables.py", "describe_table.py", "query.py"):
        script_path = mysql_reporter["source_dir"] / "scripts" / script_name
        assert script_path.exists()
        assert script_path.read_text(encoding="utf-8").startswith("# /// script")


def test_is_valid_skill_slug():
    # 测试有效的 slug
    """Skill slug 仅接受小写字母/数字及单短横线分段，拒绝路径穿越、大写与空串。"""
    assert svc.is_valid_skill_slug("demo-skill") is True
    assert svc.is_valid_skill_slug("valid-name-123") is True
    # 测试无效的 slug
    assert svc.is_valid_skill_slug("../bad") is False
    assert svc.is_valid_skill_slug("Invalid") is False  # 不允许大写字母
    assert svc.is_valid_skill_slug("") is False


@pytest.mark.parametrize(
    ("seed_files", "mutation", "steps"),
    [
        (
            {"skills/alpha": "alpha"},
            None,
            [({}, {})],
        ),
        (
            {"skills/alpha": "alpha", "skills/beta": "beta"},
            None,
            [
                ({"alpha": "skills/alpha"}, {"alpha": "alpha"}),
                ({"beta": "skills/beta"}, {"beta": "beta"}),
            ],
        ),
        (
            {"skills/demo": "shared", "personal/demo": "personal"},
            ("personal/demo", "changed"),
            [
                ({"demo": "personal/demo"}, {"demo": "personal"}),
                ({"demo": "personal/demo"}, {"demo": "changed"}),
            ],
        ),
    ],
)
def test_sync_user_accessible_skills(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    seed_files: dict[str, str],
    mutation: tuple[str, str] | None,
    steps: list[tuple],
):
    """按用户可访问来源目录生成/更新独立投影：源内容变化同步复制，来源移除后的旧投影被清理。"""
    for rel, content in seed_files.items():
        skill_dir = tmp_path / rel
        skill_dir.mkdir(parents=True, exist_ok=True)
        (skill_dir / "SKILL.md").write_text(content, encoding="utf-8")

    for step_index, (source_dirs, expected_entries) in enumerate(steps):
        if step_index > 0 and mutation is not None:
            rel_path, new_content = mutation
            (tmp_path / rel_path / "SKILL.md").write_text(new_content, encoding="utf-8")

        resolved_sources = {slug: tmp_path / rel for slug, rel in source_dirs.items()}
        user_root = svc.sync_user_accessible_skills("user_1", resolved_sources)

        assert user_root == tmp_path / "skill-projections" / "user_1"
        assert sorted(path.name for path in user_root.iterdir()) == sorted(expected_entries)
        for name, content in expected_entries.items():
            entry = user_root / name
            assert entry.is_dir()
            assert not entry.is_symlink()
            assert (entry / "SKILL.md").read_text(encoding="utf-8") == content


def test_unchanged_skill_projection_does_not_create_staging(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """重复刷新直接保留既有文件，不再复制内容相同的 staging。"""
    source = tmp_path / "sources/demo"
    source.mkdir(parents=True)
    (source / "SKILL.md").write_text("# unchanged\n", encoding="utf-8")
    projection = svc.sync_user_accessible_skills("user-1", {"demo": source})
    projected_file = projection / "demo/SKILL.md"
    original_inode = projected_file.stat().st_ino

    def refuse_staging(*args, **kwargs):
        """拦截未变化投影触发的内容复制并抛错。"""
        raise AssertionError("未变化的投影不应创建 staging")

    monkeypatch.setattr(svc, "copy_skill_tree_no_symlinks", refuse_staging)
    svc.sync_user_accessible_skills("user-1", {"demo": source})

    assert projected_file.read_text(encoding="utf-8") == "# unchanged\n"
    assert projected_file.stat().st_ino == original_inode
    assert sorted(path.name for path in projection.iterdir()) == ["demo"]


@pytest.mark.parametrize("linked_side", ["source", "projection"])
def test_projection_comparison_does_not_accept_equal_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, linked_side: str
):
    """字节相同的链接不能通过未变化判定；非法来源撤下旧投影。"""
    source = tmp_path / "sources/demo"
    source.mkdir(parents=True)
    (source / "SKILL.md").write_text("# identical\n", encoding="utf-8")
    projection = svc.sync_user_accessible_skills("user-1", {"demo": source})
    outside = tmp_path / "outside.md"
    outside.write_text("# identical\n", encoding="utf-8")
    linked_file = (source if linked_side == "source" else projection / "demo") / "SKILL.md"
    linked_file.unlink()
    linked_file.symlink_to(outside)

    if linked_side == "source":
        with pytest.raises(PermissionError, match="symlink"):
            svc.sync_user_accessible_skills("user-1", {"demo": source})
        assert not (projection / "demo").exists()
    else:
        svc.sync_user_accessible_skills("user-1", {"demo": source})
        assert not linked_file.is_symlink()
        assert linked_file.read_text(encoding="utf-8") == "# identical\n"
    assert outside.read_text(encoding="utf-8") == "# identical\n"


@pytest.mark.asyncio
async def test_sync_user_accessible_skills_async_runs_in_thread(monkeypatch: pytest.MonkeyPatch):
    """异步同步入口必须把目录扫描和复制下沉到工作线程。"""
    calls = []
    expected_root = Path("/tmp/thread-skills")

    async def to_thread(func, *args):
        """记录线程卸载调用参数并返回预置投影根。"""
        calls.append((func, args))
        return expected_root

    monkeypatch.setattr(svc.asyncio, "to_thread", to_thread)

    result = await svc.sync_user_accessible_skills_async(
        "user-1",
        {"alpha": "/tmp/alpha"},
    )

    assert result == expected_root
    assert calls == [
        (
            svc.sync_user_accessible_skills,
            ("user-1", {"alpha": "/tmp/alpha"}),
        )
    ]


@pytest.mark.parametrize("component", ["root", "ancestor"])
def test_projection_comparison_rejects_symlinked_source_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, component: str
):
    """投影快路径逐层校验来源根和祖先，不读取链接后的目录。"""
    source = tmp_path / "sources/demo"
    source.mkdir(parents=True)
    (source / "SKILL.md").write_text("# same\n", encoding="utf-8")
    projection = svc.sync_user_accessible_skills("user-1", {"demo": source})
    linked = tmp_path / "linked"
    linked.symlink_to(source if component == "root" else source.parent, target_is_directory=True)
    with pytest.raises(OSError):
        svc.sync_user_accessible_skills("user-1", {"demo": linked if component == "root" else linked / "demo"})
    assert not (projection / "demo").exists()


def test_projection_comparison_rejects_file_replaced_after_stat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """文件在检查后变成链接时，真正打开的 fd 仍拒绝它。"""
    source = tmp_path / "sources/demo"
    source.mkdir(parents=True)
    source_file = source / "SKILL.md"
    source_file.write_text("# same\n", encoding="utf-8")
    projection = svc.sync_user_accessible_skills("user-1", {"demo": source})
    outside = tmp_path / "outside.md"
    outside.write_text("# same\n", encoding="utf-8")
    original_open = svc.open_regular_file_fd

    def swap_before_open(*args, **kwargs):
        """打开文件前把源文件替换为指向外部的符号链接以测试竞态防护。"""
        source_file.unlink()
        source_file.symlink_to(outside)
        return original_open(*args, **kwargs)

    monkeypatch.setattr(svc, "open_regular_file_fd", swap_before_open)
    with pytest.raises(PermissionError, match="symlink"):
        svc.sync_user_accessible_skills("user-1", {"demo": source})
    assert not (projection / "demo").exists()
    assert outside.read_text(encoding="utf-8") == "# same\n"


@pytest.mark.asyncio
async def test_skill_policy_change_removes_stale_projection_before_refresh(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """撤权提交时旧 Skill 必须先消失，再按新数据库授权恢复仍有权用户。"""
    for uid in ("user-1", "user-2"):
        target = tmp_path / "skill-projections" / uid / "reporter"
        target.mkdir(parents=True)
        (target / "SKILL.md").write_text("# stale\n", encoding="utf-8")

    lifecycle: list[str] = []

    class Result:
        """模拟 SQLAlchemy 结果对象并固定返回两个受影响用户。"""
        @staticmethod
        def scalars():
            """返回带 all() 的预置标量结果。"""
            return SimpleNamespace(all=lambda: ["user-1", "user-2"])

    class Db:
        """在 commit 时断言旧投影已移除并记录生命周期的数据库替身。"""
        async def commit(self):
            """校验旧 Skill 投影在提交前已消失并记录 commit。"""
            assert not (tmp_path / "skill-projections/user-1/reporter").exists()
            assert not (tmp_path / "skill-projections/user-2/reporter").exists()
            lifecycle.append("commit")

        async def execute(self, _statement, _parameters=None):
            """返回预置用户结果的 SQL 执行桩。"""
            return Result()

    async def refresh(uid: str):
        """记录用户投影刷新顺序的异步桩。"""
        lifecycle.append(f"refresh:{uid}")
        return {}

    monkeypatch.setattr(svc, "refresh_user_skill_projection_async", refresh)

    await svc.apply_skill_projection_policy_change(Db(), "reporter")

    assert lifecycle == ["commit", "refresh:user-1", "refresh:user-2"]


def test_sync_user_accessible_skills_serializes_multiple_processes(tmp_path: Path):
    """一个进程持有 uid 文件锁时，另一进程的同步必须等待。"""
    source_dir = tmp_path / "sources" / "skill-a"
    source_dir.mkdir(parents=True)
    (source_dir / "SKILL.md").write_text("# skill-a\n", encoding="utf-8")
    sources = {"skill-a": str(source_dir)}

    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            _MULTIPROCESS_SKILL_SYNC_SCRIPT,
            str(tmp_path),
            "user-1",
            json.dumps(sources),
        ],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    projection = tmp_path / "skill-projections" / "user-1"
    assert sorted(path.name for path in projection.iterdir()) == sorted(sources)
    assert not list(projection.glob(".*.tmp-*"))


def test_sync_user_accessible_skills_rejects_special_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """投影同步遇到 Unix socket 等特殊文件时必须失败并移除已生成的投影目录。"""
    slug = "personal-socket"
    source_dir = tmp_path / "s"
    source_dir.mkdir(parents=True)
    (source_dir / "SKILL.md").write_text("# personal\n", encoding="utf-8")
    projection = svc.sync_user_accessible_skills("user-1", {slug: source_dir})
    assert (projection / slug / "SKILL.md").is_file()

    unix_socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    monkeypatch.chdir(source_dir)
    unix_socket.bind("stream.sock")
    try:
        with pytest.raises((OSError, ValueError)):
            svc.sync_user_accessible_skills("user-1", {slug: source_dir})
    finally:
        unix_socket.close()

    assert not (projection / slug).exists()


def test_personal_skill_root_is_inside_user_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """个人 Skill 的唯一持久路径必须位于对应用户的 UserWorkspace。"""
    from copiaclaw.workspace import paths as sandbox_paths

    monkeypatch.setattr(sandbox_paths, "get_user_data_dir", lambda: tmp_path / "user-data")

    root = svc.get_personal_skills_root_dir("user-1")

    assert root == tmp_path / "user-data/shared/user-1/workspace/agents/skills"


@pytest.mark.parametrize("component", ["workspace", "agents", "skills"])
def test_personal_skill_root_rejects_symlinked_components(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    component: str,
):
    """个人 Skill 根不得通过可写路径组件越过当前 UserWorkspace。"""
    from copiaclaw.workspace import paths as sandbox_paths

    user_data = tmp_path / "user-data"
    user_root = user_data / "shared/user-1"
    outside = tmp_path / "outside"
    outside.mkdir()
    components = ["workspace", "agents", "skills"]
    index = components.index(component)
    parent = user_root.joinpath(*components[:index])
    parent.mkdir(parents=True)
    (parent / component).symlink_to(outside, target_is_directory=True)
    monkeypatch.setattr(sandbox_paths, "get_user_data_dir", lambda: user_data)

    with pytest.raises(ValueError, match="路径"):
        svc._scan_personal_skills("user-1")


@pytest.mark.asyncio
async def test_read_personal_skill_file_rejects_symlink(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """个人 Skill 文本读取不得跟随链接离开 Skill 目录。"""
    root = _personal_skill_root(tmp_path, monkeypatch)
    skill_dir = _write_personal_skill(root, "demo", "personal")
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    (skill_dir / "leak.txt").symlink_to(outside)

    with pytest.raises(ValueError, match="越界访问"):
        await svc.read_personal_skill_file("user-1", "demo", "leak.txt")


def test_install_personal_skill_preserves_concurrent_target(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """安装提交遇到并发同名目录时必须保留用户文件并失败。"""
    root = _personal_skill_root(tmp_path, monkeypatch)
    source = _write_personal_skill(tmp_path / "source", "demo", "personal")
    original_copytree = svc.shutil.copytree

    def copytree_with_concurrent_target(source_dir, temp_target, **kwargs):
        """在复制完成后向目标位置注入并发同名目录与用户文件。"""
        result = original_copytree(source_dir, temp_target, **kwargs)
        target = Path(temp_target).with_name("demo")
        target.mkdir()
        (target / "user-file.txt").write_text("keep", encoding="utf-8")
        return result

    monkeypatch.setattr(svc.shutil, "copytree", copytree_with_concurrent_target)

    with pytest.raises(ValueError, match="已存在同名 Skill"):
        svc._install_personal_skill_dir_sync("user-1", source)

    assert (root / "demo/user-file.txt").read_text(encoding="utf-8") == "keep"


def test_sync_user_accessible_skills_updates_executable_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """源文件可执行权限变化后，投影同步必须随之更新目标文件执行位。"""
    slug = "personal-script"
    source_dir = tmp_path / "sources" / slug
    source_dir.mkdir(parents=True)
    script = source_dir / "run.sh"
    script.write_text("#!/bin/sh\n", encoding="utf-8")
    script.chmod(0o644)

    projection = svc.sync_user_accessible_skills("user-1", {slug: source_dir})
    projected_script = projection / slug / "run.sh"
    assert projected_script.stat().st_mode & 0o111 == 0

    script.chmod(0o755)
    svc.sync_user_accessible_skills("user-1", {slug: source_dir})

    assert projected_script.stat().st_mode & 0o111 == 0o111


@pytest.mark.asyncio
async def test_refresh_user_skill_projection_serializes_authorization_snapshots(monkeypatch: pytest.MonkeyPatch):
    """旧 Run 不得在较新的撤权同步完成后复活已撤销 Skill。"""
    from copiaclaw.repositories import user_repository
    from copiaclaw.storage.postgres import manager as postgres_manager

    advisory_lock = asyncio.Lock()
    first_sync_started = asyncio.Event()
    allow_first_sync = asyncio.Event()
    current_items = [SimpleNamespace(slug="legacy", source_dir=Path("/tmp/legacy"))]
    synchronized_sources: list[dict[str, str]] = []

    class FakeDb:
        """在获取 SQL 参数后按用户申请模拟咨询锁的数据库替身。"""
        async def execute(self, _statement, parameters):
            """断言锁作用域归属用户并获取测试咨询锁。"""
            assert parameters["lock_scope"].endswith("user-1")
            await advisory_lock.acquire()

    class FakeSessionContext:
        """围绕 FakeDb 管理咨询锁生命周期的异步会话上下文。"""
        async def __aenter__(self):
            """进入上下文并返回数据库替身。"""
            return FakeDb()

        async def __aexit__(self, *_args):
            """退出上下文时释放咨询锁。"""
            advisory_lock.release()

    async def get_user(_self, _db, uid):
        """断言目标 uid 并返回未删除用户。"""
        assert uid == "user-1"
        return SimpleNamespace(is_deleted=0)

    async def list_shared(_db, _user, *, require_enabled=True):
        """返回当前共享 Skill 快照。"""
        del require_enabled
        return list(current_items)

    async def to_thread(_func, _uid, sources):
        """在首次同步时阻塞以复现旧授权快照并发的场景，随后记录传入源。"""
        if not synchronized_sources:
            first_sync_started.set()
            await allow_first_sync.wait()
        synchronized_sources.append(dict(sources))

    monkeypatch.setattr(
        postgres_manager.pg_manager,
        "get_async_session_context",
        lambda: FakeSessionContext(),
    )
    monkeypatch.setattr(user_repository.UserRepository, "get_by_uid_with_db", get_user)
    monkeypatch.setattr(svc, "_list_accessible_shared_skills", list_shared)
    monkeypatch.setattr(svc, "_resolve_skill_dir", lambda item: item.source_dir)
    monkeypatch.setattr(svc.asyncio, "to_thread", to_thread)

    old_run = asyncio.create_task(svc.refresh_user_skill_projection_async("user-1"))
    await first_sync_started.wait()
    current_items.clear()
    new_run = asyncio.create_task(svc.refresh_user_skill_projection_async("user-1"))
    allow_first_sync.set()

    await asyncio.gather(old_run, new_run)

    assert synchronized_sources == [{"legacy": "/tmp/legacy"}, {}]


@pytest.mark.asyncio
async def test_refresh_user_skill_projection_excludes_personal_skills(monkeypatch: pytest.MonkeyPatch):
    """共享只读投影不得复制 UserWorkspace 中的个人 Skill。"""
    from copiaclaw.repositories import user_repository
    from copiaclaw.storage.postgres import manager as postgres_manager

    synchronized_sources: list[dict[str, str]] = []
    shared = SimpleNamespace(slug="shared")

    class FakeDb:
        """无操作数据库会话替身。"""
        async def execute(self, _statement, _parameters):
            """忽略 SQL 执行参数并返回 None。"""
            return None

    class FakeSessionContext:
        """提供 FakeDb 的异步会话上下文。"""
        async def __aenter__(self):
            """进入上下文并返回数据库替身。"""
            return FakeDb()

        async def __aexit__(self, *_args):
            """退出上下文并返回 None。"""
            return None

    async def get_user(_self, _db, _uid):
        """返回未删除用户。"""
        return SimpleNamespace(is_deleted=0)

    async def list_shared(_db, _user, *, require_enabled=True):
        """返回预置共享 Skill 列表。"""
        del require_enabled
        return [shared]

    async def fail_combined_list(*_args, **_kwargs):
        """断言共享投影不会调用合并个人 Skill 的访问列表接口。"""
        raise AssertionError("共享投影不得扫描或合并个人 Skill")

    async def sync_projection(_uid, sources):
        """记录传给投影同步的共享来源映射。"""
        synchronized_sources.append(dict(sources))

    monkeypatch.setattr(postgres_manager.pg_manager, "get_async_session_context", lambda: FakeSessionContext())
    monkeypatch.setattr(user_repository.UserRepository, "get_by_uid_with_db", get_user)
    monkeypatch.setattr(svc, "_list_accessible_shared_skills", list_shared)
    monkeypatch.setattr(svc, "list_accessible_skills", fail_combined_list)
    monkeypatch.setattr(svc, "_resolve_skill_dir", lambda item: Path(f"/tmp/{item.slug}"))
    monkeypatch.setattr(svc, "sync_user_accessible_skills_async", sync_projection)

    sources = await svc.refresh_user_skill_projection_async("user-1")

    assert sources == {"shared": "/tmp/shared"}
    assert synchronized_sources == [{"shared": "/tmp/shared"}]


@pytest.mark.asyncio
async def test_get_skill_dependency_options(monkeypatch: pytest.MonkeyPatch):
    # 模拟 get_tool_metadata 返回工具列表
    """依赖选项接口聚合工具元数据、启用 MCP slug 与可见 Skill slug。"""
    def fake_get_tool_metadata(category=None):
        """返回预置工具元数据列表。"""
        return [
            {"slug": "calculator", "name": "Calculator"},
            {"slug": "search", "name": "Search"},
        ]

    monkeypatch.setattr(tool_service, "get_tool_metadata", fake_get_tool_metadata)

    async def fake_get_enabled_mcp_server_slugs(db=None):
        """返回预置启用 MCP slug 列表。"""
        del db
        return ["mcp-a", "mcp-b"]

    monkeypatch.setattr(svc, "get_enabled_mcp_server_slugs", fake_get_enabled_mcp_server_slugs)

    user = SimpleNamespace(uid="user")

    async def fake_list_skill_slugs(_db, *, user):
        """断言用户一致并返回预置 Skill slug 列表。"""
        assert user.uid == "user"
        return ["alpha", "beta"]

    monkeypatch.setattr(svc, "list_skill_slugs", fake_list_skill_slugs)

    result = await svc.get_skill_dependency_options(None, user)
    assert result["tools"] == [{"slug": "calculator", "name": "Calculator"}, {"slug": "search", "name": "Search"}]
    assert result["mcps"] == ["mcp-a", "mcp-b"]
    assert result["skills"] == ["alpha", "beta"]


def test_resolve_relative_path_blocks_traversal(tmp_path: Path):
    """相对路径解析必须拒绝越出 Skill 根目录的上级路径。"""
    skill_dir = tmp_path / "skill"
    skill_dir.mkdir(parents=True, exist_ok=True)

    with pytest.raises(ValueError, match="上级路径"):
        svc._resolve_relative_path(skill_dir, "../outside.txt")


@pytest.mark.asyncio
async def test_skill_upload_prepare_confirm_rewrites_conflicting_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):

    """上传草稿确认遇到同名 slug 时自动改写为带版本后缀的新 slug，并重写 SKILL.md 中的名称。"""
    class FakeRepo:
        """维护已占用 slug 集合并创建 Skill 的内存仓库桩。"""
        existing_slugs = {"demo"}
        created_item: Skill | None = None

        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def exists_slug(self, slug: str) -> bool:
            """查询当前已占用 slug 集合。"""
            return slug in self.__class__.existing_slugs

        async def create(self, **kwargs) -> Skill:
            """构造 Skill 记录、记录创建结果并登记其 slug。"""
            item = Skill(**kwargs, updated_by=kwargs["created_by"])
            self.__class__.existing_slugs.add(item.slug)
            self.__class__.created_item = item
            return item

    monkeypatch.setattr(svc, "SkillRepository", FakeRepo)

    zip_bytes = _build_zip(
        {
            "demo/SKILL.md": ("---\nname: demo\ndescription: this is demo\n---\n# Demo\n"),
            "demo/prompts/system.md": "You are demo skill",
        }
    )
    operator = _user("root")

    draft = await svc.prepare_skill_upload(
        None,
        filename="demo.zip",
        file_bytes=zip_bytes,
        operator=operator,
    )
    results = await svc.confirm_skill_install_draft(
        _UnitOfWork(),
        draft_id=draft["draft_id"],
        share_config=draft["default_share_config"],
        operator=operator,
    )

    assert results[0]["slug"] == "demo-v2"
    assert results[0]["success"] is True
    assert FakeRepo.created_item.slug == "demo-v2"
    skill_md = (tmp_path / "skill-sources/shared" / "demo-v2" / "SKILL.md").read_text(encoding="utf-8")
    assert "name: demo-v2" in skill_md


@pytest.mark.asyncio
async def test_skill_zip_import_uses_skill_md_name_not_zip_or_root_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):

    """ZIP 导入的 Skill 名称与 slug 取自 SKILL.md，而非压缩包名或根目录名。"""
    class FakeRepo:
        """创建 Skill 并记录结果的仓库桩。"""
        created_item: Skill | None = None

        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def exists_slug(self, _slug: str) -> bool:
            """固定返回 False 表示 slug 可用。"""
            return False

        async def create(self, **kwargs) -> Skill:
            """构造并记录新建 Skill。"""
            item = Skill(**kwargs, updated_by=kwargs["created_by"])
            self.__class__.created_item = item
            return item

    monkeypatch.setattr(svc, "SkillRepository", FakeRepo)

    zip_bytes = _build_zip(
        {
            "Bad--Archive-Name/SKILL.md": ("---\nname: valid-skill\ndescription: this is valid\n---\n# Valid\n"),
            "Bad--Archive-Name/prompts/system.md": "Use valid skill metadata.",
        }
    )
    operator = _user("root")

    draft = await svc.prepare_skill_upload(
        None,
        filename="Bad--Archive-Name.zip",
        file_bytes=zip_bytes,
        operator=operator,
    )
    results = await svc.confirm_skill_install_draft(
        _UnitOfWork(),
        draft_id=draft["draft_id"],
        share_config=draft["default_share_config"],
        operator=operator,
    )

    assert draft["items"][0]["original_name"] == "valid-skill"
    assert draft["items"][0]["slug"] == "valid-skill"
    assert results[0]["success"] is True
    assert results[0]["slug"] == "valid-skill"
    assert FakeRepo.created_item.slug == "valid-skill"
    assert (tmp_path / "skill-sources/shared" / "valid-skill" / "SKILL.md").exists()


@pytest.mark.asyncio
async def test_skill_zip_import_validates_skill_md_name_not_zip_filename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):

    """ZIP 导入按 SKILL.md frontmatter.name 校验合法性，文件名合法不能豁免非法 Skill 名。"""
    class FakeRepo:
        """忽略数据库会话的仓库占位桩。"""
        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def exists_slug(self, _slug: str) -> bool:
            """固定返回 False 表示 slug 可用。"""
            return False

    monkeypatch.setattr(svc, "SkillRepository", FakeRepo)

    zip_bytes = _build_zip(
        {
            "valid-archive/SKILL.md": ("---\nname: invalid--skill\ndescription: invalid name\n---\n# Invalid\n"),
        }
    )

    with pytest.raises(ValueError, match="SKILL.md frontmatter.name 必须是小写字母/数字/短横线"):
        await svc.prepare_skill_upload(
            None,
            filename="valid-archive.zip",
            file_bytes=zip_bytes,
            operator=_user("root"),
        )


@pytest.mark.asyncio
async def test_skill_zip_import_uses_frontmatter_slug_and_keeps_display_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):

    """frontmatter 同时给出 slug 与显示名时，导入以 slug 作为标识并保留显示名与元数据。"""
    class FakeRepo:
        """创建 Skill 并记录结果的仓库桩。"""
        created_item: Skill | None = None

        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def exists_slug(self, _slug: str) -> bool:
            """固定返回 False 表示 slug 可用。"""
            return False

        async def create(self, **kwargs) -> Skill:
            """构造并记录新建 Skill。"""
            item = Skill(**kwargs, updated_by=kwargs["created_by"])
            self.__class__.created_item = item
            return item

    monkeypatch.setattr(svc, "SkillRepository", FakeRepo)

    zip_bytes = _build_zip(
        {
            "Word Skill/SKILL.md": (
                "---\n"
                "name: Word / DOCX\n"
                "slug: word-docx\n"
                "version: 1.0.2\n"
                "homepage: https://clawic.com/skills/word-docx\n"
                "description: Create, inspect, and edit Microsoft Word documents.\n"
                "changelog: Tightened review workflows.\n"
                'metadata: {"clawdbot":{"emoji":"📘","os":["linux","darwin","win32"]}}\n'
                "---\n"
                "# Word / DOCX\n"
            )
        }
    )
    operator = _user("root")

    draft = await svc.prepare_skill_upload(
        None,
        filename="Word Skill.zip",
        file_bytes=zip_bytes,
        operator=operator,
    )
    results = await svc.confirm_skill_install_draft(
        _UnitOfWork(),
        draft_id=draft["draft_id"],
        share_config=draft["default_share_config"],
        operator=operator,
    )

    assert draft["items"][0]["slug"] == "word-docx"
    assert draft["items"][0]["name"] == "Word / DOCX"
    assert results[0]["success"] is True
    assert results[0]["slug"] == "word-docx"
    assert FakeRepo.created_item.slug == "word-docx"
    assert FakeRepo.created_item.name == "Word / DOCX"


@pytest.mark.asyncio
async def test_skill_zip_import_rewrites_conflicting_slug_not_display_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):

    """导入 slug 冲突时只改写 slug 为版本后缀，并同步更新 SKILL.md 的 slug 字段而保留显示名。"""
    class FakeRepo:
        """维护已占用 slug 集合并创建 Skill 的内存仓库桩。"""
        existing_slugs = {"word-docx"}
        created_item: Skill | None = None

        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def exists_slug(self, slug: str) -> bool:
            """查询当前已占用 slug 集合。"""
            return slug in self.__class__.existing_slugs

        async def create(self, **kwargs) -> Skill:
            """构造 Skill、记录创建结果并登记其 slug。"""
            item = Skill(**kwargs, updated_by=kwargs["created_by"])
            self.__class__.existing_slugs.add(item.slug)
            self.__class__.created_item = item
            return item

    monkeypatch.setattr(svc, "SkillRepository", FakeRepo)

    zip_bytes = _build_zip(
        {
            "Word Skill/SKILL.md": (
                "---\n"
                "name: Word / DOCX\n"
                "slug: word-docx\n"
                "description: Create, inspect, and edit Microsoft Word documents.\n"
                "---\n"
                "# Word / DOCX\n"
            )
        }
    )
    operator = _user("root")

    draft = await svc.prepare_skill_upload(
        None,
        filename="Word Skill.zip",
        file_bytes=zip_bytes,
        operator=operator,
    )
    results = await svc.confirm_skill_install_draft(
        _UnitOfWork(),
        draft_id=draft["draft_id"],
        share_config=draft["default_share_config"],
        operator=operator,
    )

    assert results[0]["slug"] == "word-docx-v2"
    assert results[0]["success"] is True
    assert FakeRepo.created_item.name == "Word / DOCX"
    skill_md = (tmp_path / "skill-sources/shared" / "word-docx-v2" / "SKILL.md").read_text(encoding="utf-8")
    assert "name: Word / DOCX" in skill_md
    assert "slug: word-docx-v2" in skill_md


@pytest.mark.asyncio
async def test_skill_md_prepare_confirm_creates_single_file_skill(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):

    """单文件 SKILL.md 上传经准备与确认后创建对应 Skill 并原样保存 Markdown 内容。"""
    class FakeRepo:
        """创建 Skill 并记录结果的仓库桩。"""
        created_item: Skill | None = None

        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def exists_slug(self, slug: str) -> bool:
            """固定返回 False 表示 slug 可用。"""
            return False

        async def create(self, **kwargs) -> Skill:
            """构造并记录新建 Skill。"""
            item = Skill(**kwargs, updated_by=kwargs["created_by"])
            self.__class__.created_item = item
            return item

    monkeypatch.setattr(svc, "SkillRepository", FakeRepo)

    skill_md = "---\nname: demo\ndescription: this is demo\n---\n# Demo\n"
    operator = _user("root")
    draft = await svc.prepare_skill_upload(
        None,
        filename="SKILL.md",
        file_bytes=skill_md.encode("utf-8"),
        operator=operator,
    )
    results = await svc.confirm_skill_install_draft(
        _UnitOfWork(),
        draft_id=draft["draft_id"],
        share_config=draft["default_share_config"],
        operator=operator,
    )

    assert results[0]["slug"] == "demo"
    assert results[0]["success"] is True
    assert FakeRepo.created_item.name == "demo"
    assert (tmp_path / "skill-sources/shared" / "demo" / "SKILL.md").read_text(encoding="utf-8") == skill_md


@pytest.mark.asyncio
async def test_update_skill_md_syncs_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """更新 SKILL.md 时同步解析并持久化名称与描述等元数据，同时写回源文件。"""
    skill_dir = tmp_path / "skill-sources/shared" / "demo"
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: demo\ndescription: old\n---\n# old\n",
        encoding="utf-8",
    )

    item = Skill(
        slug="demo",
        name="demo",
        description="old",
        dir_path="shared/demo",
        created_by="root",
        updated_by="root",
    )

    async def fake_get_manageable_skill_or_raise(_db, _operator, _slug: str):
        """返回预置可管理 Skill。"""
        return item

    updates: dict[str, str | None] = {}

    class FakeRepo:
        """捕获元数据更新参数的仓库桩。"""
        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def update_metadata(
            self,
            _item: Skill,
            *,
            name: str,
            description: str,
            updated_by: str | None,
        ) -> Skill:
            """记录更新后的名称、描述与操作者并返回 Skill。"""
            updates["name"] = name
            updates["description"] = description
            updates["updated_by"] = updated_by
            return item

    monkeypatch.setattr(svc, "get_manageable_skill_or_raise", fake_get_manageable_skill_or_raise)
    monkeypatch.setattr(svc, "SkillRepository", FakeRepo)

    new_content = "---\nname: demo\ndescription: updated desc\n---\n# updated\n"
    await svc.update_skill_file(
        _UnitOfWork(),
        slug="demo",
        relative_path="SKILL.md",
        content=new_content,
        updated_by="admin",
        operator=_user("root"),
    )

    assert updates["name"] == "demo"
    assert updates["description"] == "updated desc"
    assert updates["updated_by"] == "admin"
    saved_content = (skill_dir / "SKILL.md").read_text(encoding="utf-8")
    assert "description: updated desc" in saved_content


@pytest.mark.asyncio
async def test_update_skill_dependencies(monkeypatch: pytest.MonkeyPatch):
    """更新 Skill 依赖时对工具、MCP 与 Skill 列表去重，并记录操作者。"""
    item = Skill(
        slug="alpha",
        name="alpha",
        description="alpha",
        source_type="upload",
        dir_path="shared/alpha",
        created_by="root",
        share_config={
            "version": 2,
            "read_scope": {"access_level": "user", "user_uids": ["root"]},
            "manage_scope": {"access_level": "user", "user_uids": ["root"]},
        },
        enabled=True,
        tool_dependencies=[],
        mcp_dependencies=[],
        skill_dependencies=[],
    )
    dependency = Skill(
        slug="beta",
        name="beta",
        description="beta",
        source_type="upload",
        dir_path="shared/beta",
        created_by="root",
        share_config={
            "version": 2,
            "read_scope": {"access_level": "user", "user_uids": ["root"]},
            "manage_scope": {"access_level": "user", "user_uids": ["root"]},
        },
        enabled=True,
        tool_dependencies=[],
        mcp_dependencies=[],
        skill_dependencies=[],
    )

    # 模拟 get_tool_metadata 返回工具列表
    def fake_get_tool_metadata(category=None):
        """返回预置工具元数据列表。"""
        return [{"slug": "calculator", "name": "Calculator"}]

    monkeypatch.setattr(tool_service, "get_tool_metadata", fake_get_tool_metadata)

    async def fake_get_enabled_mcp_server_slugs(db=None):
        """返回预置启用 MCP slug 列表。"""
        del db
        return ["mcp-a"]

    monkeypatch.setattr(svc, "get_enabled_mcp_server_slugs", fake_get_enabled_mcp_server_slugs)

    async def fake_get_skill_or_raise(_db, _operator, slug: str):
        """断言目标 slug 并返回预置 Skill。"""
        assert slug == "alpha"
        return item

    captured: dict[str, list[str] | str | None] = {}

    class FakeRepo:
        """返回预置 Skill 列表并捕获依赖更新的仓库桩。"""
        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def list_all(self):
            """返回预置 Skill 列表。"""
            return [item, dependency]

        async def update_dependencies(
            self,
            _item: Skill,
            *,
            tool_dependencies: list[str],
            mcp_dependencies: list[str],
            skill_dependencies: list[str],
            updated_by: str | None,
        ):
            """记录并写回去重后的依赖字段与操作者。"""
            captured["tool_dependencies"] = tool_dependencies
            captured["mcp_dependencies"] = mcp_dependencies
            captured["skill_dependencies"] = skill_dependencies
            captured["updated_by"] = updated_by
            _item.tool_dependencies = tool_dependencies
            _item.mcp_dependencies = mcp_dependencies
            _item.skill_dependencies = skill_dependencies
            return _item

    async def fake_list_accessible_shared_skills(_db, _operator):
        """返回预置可访问共享 Skill 列表。"""
        return [item, dependency]

    monkeypatch.setattr(svc, "get_manageable_skill_or_raise", fake_get_skill_or_raise)
    monkeypatch.setattr(svc, "_list_accessible_shared_skills", fake_list_accessible_shared_skills)
    monkeypatch.setattr(svc, "SkillRepository", FakeRepo)

    updated = await svc.update_skill_dependencies(
        _UnitOfWork(),
        slug="alpha",
        tool_dependencies=["calculator", "calculator"],
        mcp_dependencies=["mcp-a", "mcp-a"],
        skill_dependencies=["beta", "beta"],
        operator=_user("root"),
    )
    assert captured["tool_dependencies"] == ["calculator"]
    assert captured["mcp_dependencies"] == ["mcp-a"]
    assert captured["skill_dependencies"] == ["beta"]
    assert captured["updated_by"] == "root"
    assert updated.skill_dependencies == ["beta"]


def test_skill_dependency_scope_covers_read_and_manage_audiences():
    """依赖可见性合并读范围与管理范围受众，使仅管理受众可见的 Skill 也可作为依赖。"""
    parent = Skill(
        slug="parent",
        name="parent",
        description="parent",
        source_type="upload",
        dir_path="shared/parent",
        share_config={
            "version": 2,
            "read_scope": {"access_level": "department", "department_ids": [1]},
            "manage_scope": {"access_level": "user", "user_uids": ["manager"]},
        },
        enabled=True,
    )
    dependency = Skill(
        slug="dependency",
        name="dependency",
        description="dependency",
        source_type="upload",
        dir_path="shared/dependency",
        share_config={
            "version": 2,
            "read_scope": {"access_level": "department", "department_ids": [1]},
            "manage_scope": {"access_level": "user", "user_uids": ["manager"]},
        },
        enabled=True,
    )

    assert svc.can_skill_depend_on(parent, dependency) is True


def test_owner_only_skill_can_depend_on_visible_skill():
    """仅所有者可见的 Skill 可依赖全局可见 Skill，依赖校验基于授权可见性而非所有者身份。"""
    parent = Skill(
        slug="parent-owner-only",
        name="parent-owner-only",
        description="parent",
        source_type="upload",
        dir_path="shared/parent-owner-only",
        created_by="owner",
        share_config={"version": 2, "read_scope": None, "manage_scope": None},
        enabled=True,
    )
    dependency = Skill(
        slug="dependency-global",
        name="dependency-global",
        description="dependency",
        source_type="upload",
        dir_path="shared/dependency-global",
        created_by="other",
        share_config={"version": 2, "read_scope": {"access_level": "global"}, "manage_scope": None},
        enabled=True,
    )

    assert svc.can_skill_depend_on(parent, dependency) is True


def test_list_builtin_skill_specs_rejects_missing_required_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """内置 Skill 声明的源目录缺失时必须显式抛错，不能静默跳过。"""
    missing_dir = tmp_path / "buildin" / "deep-research"
    monkeypatch.setattr(
        svc,
        "get_builtin_skill_specs",
        lambda: [
            SimpleNamespace(
                slug="deep-research",
                source_dir=missing_dir,
                description="required builtin skill",
            )
        ],
    )

    with pytest.raises(ValueError, match="内置 skill 目录不存在"):
        svc.list_builtin_skill_specs()


@pytest.mark.asyncio
async def test_init_builtin_skills_create_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):

    """初始化内置 Skill 时为不存在记录创建 system 归属、全局共享且启用的 Skill，并复制源文件与依赖声明。"""
    source_dir = tmp_path / "builtin-skills" / "reporter"
    source_dir.mkdir(parents=True, exist_ok=True)
    (source_dir / "SKILL.md").write_text(
        "---\nname: reporter\ndescription: SQL report\n---\n# SQL Reporter\n",
        encoding="utf-8",
    )
    (source_dir / "prompts").mkdir(parents=True, exist_ok=True)
    (source_dir / "prompts" / "system.md").write_text("prompt", encoding="utf-8")

    monkeypatch.setattr(
        svc,
        "get_builtin_skill_specs",
        lambda: [
            SimpleNamespace(
                slug="reporter",
                source_dir=source_dir,
                description="SQL report from python",
                tool_dependencies=("mysql_query",),
                mcp_dependencies=("charts",),
                skill_dependencies=("common-report",),
            )
        ],
    )

    class FakeRepo:
        """返回空查询并在创建时记录参数的仓库桩。"""
        created_payload: dict | None = None

        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def get_by_slug(self, slug: str):
            """断言查询目标 slug 并返回 None 表示尚未创建。"""
            assert slug == "reporter"
            return None

        async def create(self, **kwargs) -> Skill:
            """记录创建参数并构造对应 Skill。"""
            self.__class__.created_payload = kwargs
            return Skill(**kwargs, updated_by=kwargs["created_by"])

    monkeypatch.setattr(svc, "SkillRepository", FakeRepo)

    items = await svc.init_builtin_skills(None)

    assert len(items) == 1
    assert items[0].slug == "reporter"
    assert FakeRepo.created_payload["source_type"] == "builtin"
    assert FakeRepo.created_payload["share_config"] == svc.BUILTIN_SKILL_SHARE_CONFIG
    assert FakeRepo.created_payload["enabled"] is True
    assert FakeRepo.created_payload["created_by"] == "system"
    assert FakeRepo.created_payload["tool_dependencies"] == ["mysql_query"]
    assert FakeRepo.created_payload["mcp_dependencies"] == ["charts"]
    assert FakeRepo.created_payload["skill_dependencies"] == ["common-report"]
    assert (tmp_path / "skill-sources/shared" / "reporter" / "SKILL.md").exists()
    assert (tmp_path / "skill-sources/shared" / "reporter" / "prompts" / "system.md").read_text(
        encoding="utf-8"
    ) == "prompt"


@pytest.mark.asyncio
async def test_init_builtin_skills_updates_existing_record_and_preserves_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):

    """内置 Skill 更新时覆盖源文件、元数据、依赖与版本哈希，同时保留既有 enabled=False 状态与操作者。"""
    source_dir = tmp_path / "builtin-skills" / "reporter"
    source_dir.mkdir(parents=True, exist_ok=True)
    (source_dir / "SKILL.md").write_text(
        "---\nname: reporter\ndescription: new markdown description\n---\n# SQL Reporter\n",
        encoding="utf-8",
    )
    (source_dir / "prompt.md").write_text("new builtin content", encoding="utf-8")

    target_dir = tmp_path / "skill-sources/shared" / "reporter"
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "prompt.md").write_text("old content", encoding="utf-8")

    monkeypatch.setattr(
        svc,
        "get_builtin_skill_specs",
        lambda: [
            SimpleNamespace(
                slug="reporter",
                source_dir=source_dir,
                description="new description",
                version="1.0.1",
                tool_dependencies=("mysql_query",),
                mcp_dependencies=("charts",),
                skill_dependencies=(),
            )
        ],
    )

    existing_item = Skill(
        slug="reporter",
        name="reporter",
        description="old description",
        dir_path="shared/reporter",
        source_type="builtin",
        tool_dependencies=[],
        mcp_dependencies=[],
        skill_dependencies=[],
        share_config={
            "version": 2,
            "read_scope": {"access_level": "global"},
            "manage_scope": None,
        },
        enabled=False,
        version="1.0.0",
        content_hash="old-hash",
        created_by="system",
        updated_by="system",
    )

    captured: dict[str, object] = {}

    class FakeRepo:
        """返回既有 Skill 并记录元数据、依赖与安装版本更新的仓库桩。"""
        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def get_by_slug(self, slug: str):
            """断言查询目标 slug 并返回既有 Skill。"""
            assert slug == "reporter"
            return existing_item

        async def update_metadata(self, item: Skill, *, name: str, description: str, updated_by: str | None) -> Skill:
            """写回名称与描述并记录元数据更新参数。"""
            item.name = name
            item.description = description
            captured["metadata"] = {"name": name, "description": description, "updated_by": updated_by}
            return item

        async def update_dependencies(
            self,
            item: Skill,
            *,
            tool_dependencies: list[str],
            mcp_dependencies: list[str],
            skill_dependencies: list[str],
            updated_by: str | None,
        ) -> Skill:
            """写回依赖列表并记录依赖更新参数。"""
            item.tool_dependencies = tool_dependencies
            item.mcp_dependencies = mcp_dependencies
            item.skill_dependencies = skill_dependencies
            captured["dependencies"] = {
                "tool_dependencies": tool_dependencies,
                "mcp_dependencies": mcp_dependencies,
                "skill_dependencies": skill_dependencies,
                "updated_by": updated_by,
            }
            return item

        async def update_builtin_install(
            self,
            item: Skill,
            *,
            version: str,
            content_hash: str,
            updated_by: str | None,
        ) -> Skill:
            """写回版本、内容哈希、内置来源与全局共享配置并记录安装更新。"""
            item.version = version
            item.content_hash = content_hash
            item.source_type = "builtin"
            item.share_config = svc.BUILTIN_SKILL_SHARE_CONFIG.copy()
            item.updated_by = updated_by
            captured["install"] = {"version": version, "content_hash": content_hash, "updated_by": updated_by}
            return item

    monkeypatch.setattr(svc, "SkillRepository", FakeRepo)

    items = await svc.init_builtin_skills(None, created_by="release-bot")

    assert len(items) == 1
    assert items[0].enabled is False
    assert items[0].version == "1.0.1"
    assert (target_dir / "prompt.md").read_text(encoding="utf-8") == "new builtin content"
    assert captured["metadata"] == {
        "name": "reporter",
        "description": "new description",
        "updated_by": "release-bot",
    }
    assert captured["dependencies"] == {
        "tool_dependencies": ["mysql_query"],
        "mcp_dependencies": ["charts"],
        "skill_dependencies": [],
        "updated_by": "release-bot",
    }
    assert captured["install"]["updated_by"] == "release-bot"


@pytest.mark.asyncio
async def test_init_builtin_skills_rejects_non_builtin_conflict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):

    """同名非内置 Skill 已存在时初始化必须报错，避免覆盖用户上传内容。"""
    source_dir = tmp_path / "builtin" / "reporter"
    source_dir.mkdir(parents=True, exist_ok=True)
    (source_dir / "SKILL.md").write_text(
        "---\nname: reporter\ndescription: SQL report\n---\n# SQL Reporter\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        svc,
        "list_builtin_skill_specs",
        lambda: [
            {
                "slug": "reporter",
                "name": "reporter",
                "description": "SQL report",
                "version": "1.0.0",
                "tool_dependencies": [],
                "mcp_dependencies": [],
                "skill_dependencies": [],
                "content_hash": "hash-v1",
                "source_dir": source_dir,
            }
        ],
    )

    class FakeRepo:
        """按 slug 返回上传来源 Skill 的仓库桩。"""
        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def get_by_slug(self, slug: str):
            """返回同名 upload 来源 Skill 以触发冲突。"""
            return Skill(slug=slug, name=slug, description="uploaded", dir_path=f"shared/{slug}", source_type="upload")

    monkeypatch.setattr(svc, "SkillRepository", FakeRepo)

    with pytest.raises(ValueError, match="非内置 skill 冲突"):
        await svc.init_builtin_skills(None)


@pytest.mark.asyncio
async def test_update_skill_enabled_allows_builtin(monkeypatch: pytest.MonkeyPatch):
    """内置 Skill 也允许通过管理接口启停，并更新操作者与触发投影策略刷新。"""
    builtin_item = Skill(
        slug="reporter",
        name="reporter",
        description="builtin",
        dir_path="shared/reporter",
        source_type="builtin",
        enabled=True,
    )

    async def fake_get_manageable_skill_or_raise(_db, user, slug: str):
        """断言操作者与目标 slug 后返回预置内置 Skill。"""
        assert user.uid == "root"
        assert slug == "reporter"
        return builtin_item

    class FakeRepo:
        """捕获启停更新字段的仓库桩。"""
        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def update_enabled(self, item: Skill, *, enabled: bool, updated_by: str | None):
            """写回 enabled 与 updated_by 并返回 Skill。"""
            item.enabled = enabled
            item.updated_by = updated_by
            return item

    monkeypatch.setattr(svc, "get_manageable_skill_or_raise", fake_get_manageable_skill_or_raise)
    monkeypatch.setattr(svc, "SkillRepository", FakeRepo)
    monkeypatch.setattr(svc, "apply_skill_projection_policy_change", lambda *_args: asyncio.sleep(0))

    updated = await svc.update_skill_enabled(_UnitOfWork(), slug="reporter", enabled=False, operator=_user("root"))

    assert updated.enabled is False
    assert updated.updated_by == "root"


@pytest.mark.asyncio
async def test_builtin_skill_file_edit_blocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):

    """内置 Skill 不允许通过文件编辑接口直接修改内容。"""
    target_dir = tmp_path / "skill-sources/shared" / "reporter"
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "SKILL.md").write_text(
        "---\nname: reporter\ndescription: builtin\n---\n# Reporter\n",
        encoding="utf-8",
    )

    builtin_item = Skill(
        slug="reporter",
        name="reporter",
        description="builtin",
        dir_path="shared/reporter",
        source_type="builtin",
    )

    async def fake_get_skill_or_raise(_db, _operator, _slug: str):
        """返回预置内置 Skill。"""
        return builtin_item

    monkeypatch.setattr(svc, "get_manageable_skill_or_raise", fake_get_skill_or_raise)

    with pytest.raises(ValueError, match="内置 skill 不允许直接修改文件"):
        await svc.update_skill_file(
            _UnitOfWork(),
            slug="reporter",
            relative_path="SKILL.md",
            content="new content",
            updated_by="root",
            operator=_user("root"),
        )


@pytest.mark.asyncio
async def test_delete_skills_batch_ok(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):

    # 模拟两个已安装的技能
    """批量删除逐项返回成功或不存在错误，删除存在的数据库记录与源目录，不存在项不阻止其他项。"""
    (tmp_path / "skill-sources/shared" / "skill-a").mkdir(parents=True, exist_ok=True)
    (tmp_path / "skill-sources/shared" / "skill-b").mkdir(parents=True, exist_ok=True)

    share_config = {
        "version": 2,
        "read_scope": {"access_level": "user", "user_uids": ["root"]},
        "manage_scope": {"access_level": "user", "user_uids": ["root"]},
    }
    item_a = Skill(
        slug="skill-a",
        name="skill-a",
        description="a",
        dir_path="shared/skill-a",
        created_by="root",
        share_config=share_config,
    )
    item_b = Skill(
        slug="skill-b",
        name="skill-b",
        description="b",
        dir_path="shared/skill-b",
        created_by="root",
        share_config=share_config,
    )

    db_items = {"skill-a": item_a, "skill-b": item_b}
    deleted_slugs = []

    class FakeRepo:
        """按 slug 查询并删除 Skill 的内存仓库桩。"""
        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def get_by_slug(self, slug: str, *, for_update: bool = False):
            """按 slug 返回当前 Skill 或 None。"""
            return db_items.get(slug)

        async def delete(self, item: Skill):
            """记录被删除 slug 并从内存映射移除。"""
            deleted_slugs.append(item.slug)
            db_items.pop(item.slug, None)

    monkeypatch.setattr(svc, "SkillRepository", FakeRepo)

    # 执行批量删除，skill-a, skill-b, skill-c (不存在)
    results = await svc.delete_skills_batch(
        _UnitOfWork(),
        slugs=["skill-a", "skill-b", "skill-c"],
        operator=_user("root"),
    )

    assert results == [
        {"slug": "skill-a", "success": True},
        {"slug": "skill-b", "success": True},
        {"slug": "skill-c", "success": False, "error": "技能 'skill-c' 不存在"},
    ]
    assert deleted_slugs == ["skill-a", "skill-b"]
    assert not (tmp_path / "skill-sources/shared" / "skill-a").exists()
    assert not (tmp_path / "skill-sources/shared" / "skill-b").exists()


@pytest.mark.asyncio
async def test_delete_skills_batch_limit_exceeded():
    """批量删除超过 50 个 Skill 时必须拒绝请求。"""
    slugs = [f"skill-{i}" for i in range(51)]
    with pytest.raises(ValueError, match="批量删除的技能数量不能超过 50 个"):
        await svc.delete_skills_batch(_UnitOfWork(), slugs=slugs, operator=_user("root"))


@pytest.mark.asyncio
async def test_delete_skill_commits_database_before_removing_trash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """删除单个 Skill 时先执行仓库删除并提交事务，提交后才清理源目录。"""
    (tmp_path / "skill-sources/shared" / "concurrent-skill").mkdir(parents=True, exist_ok=True)
    item = Skill(
        slug="concurrent-skill",
        name="concurrent-skill",
        description="desc",
        dir_path="shared/concurrent-skill",
        created_by="root",
        share_config={
            "version": 2,
            "read_scope": {"access_level": "user", "user_uids": ["root"]},
            "manage_scope": {"access_level": "user", "user_uids": ["root"]},
        },
    )
    events: list[str] = []

    class UnitOfWork(_UnitOfWork):
        """记录提交事件的测试工作单元。"""
        async def commit(self) -> None:
            """记录 commit 事件。"""
            events.append("commit")

    class FakeRepo:
        """校验 for_update 锁查询并记录删除事件的仓库桩。"""
        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def get_by_slug(self, slug: str, *, for_update: bool = False):
            """断言按 slug 加 for_update 锁查询并返回预置 Skill。"""
            assert slug == "concurrent-skill"
            assert for_update is True
            return item

        async def delete(self, deleted: Skill):
            """记录被删除 Skill 的 slug。"""
            events.append(f"delete:{deleted.slug}")

    monkeypatch.setattr(svc, "SkillRepository", FakeRepo)

    await svc.delete_skill(UnitOfWork(), slug="concurrent-skill", operator=_user("root"))

    assert events == ["delete:concurrent-skill", "commit"]
    assert not (tmp_path / "skill-sources/shared" / "concurrent-skill").exists()


def _write_personal_skill(root: Path, slug: str, description: str) -> Path:
    """在个人 Skill 根下写入带 frontmatter 的 Skill 目录并返回路径。"""
    skill_dir = root / slug
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {slug}\ndescription: {description}\n---\n# {slug}\n",
        encoding="utf-8",
    )
    return skill_dir


def _personal_skill_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, uid: str = "user-1") -> Path:
    """把 UserWorkspace 根定向到测试临时目录。"""
    from copiaclaw.workspace import paths as sandbox_paths

    user_data = tmp_path / "user-data"
    monkeypatch.setattr(sandbox_paths, "get_user_data_dir", lambda: user_data)
    return user_data / "shared" / uid / "workspace" / "agents" / "skills"


@pytest.mark.asyncio
async def test_personal_skill_list_reads_current_workspace_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """个人 Skill 列表每次从当前 UserWorkspace 实时读取，反映期间发生的文件变化。"""
    root = _personal_skill_root(tmp_path, monkeypatch)
    _write_personal_skill(root, "demo", "first")

    first = await svc.list_personal_skills("user-1")
    _write_personal_skill(root, "demo", "changed")
    current = await svc.list_personal_skills("user-1")

    assert first[0].description == "first"
    assert current[0].description == "changed"


@pytest.mark.asyncio
async def test_personal_skill_overrides_shared_skill_and_drops_dependencies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """同名个人 Skill 覆盖共享 Skill：标记 overrides_shared，隐藏共享配置并清空所有共享依赖字段。"""
    personal_root = _personal_skill_root(tmp_path, monkeypatch)
    _write_personal_skill(personal_root, "demo", "personal")
    shared = Skill(
        id=1,
        slug="demo",
        name="Shared Demo",
        description="shared",
        source_type="upload",
        dir_path="shared/demo",
        enabled=True,
        created_by="other",
        share_config={
            "version": 2,
            "read_scope": {"access_level": "global"},
            "manage_scope": {"access_level": "global"},
        },
        tool_dependencies=["calculator"],
        mcp_dependencies=["mcp-a"],
        skill_dependencies=["base"],
    )

    class FakeRepo:
        """返回预置启用共享 Skill 的仓库桩。"""
        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def list_enabled(self):
            """返回预置共享 Skill 列表。"""
            return [shared]

    monkeypatch.setattr(svc, "SkillRepository", FakeRepo)

    items = await svc.list_accessible_skills(None, _user("user-1", role="user"))

    assert len(items) == 1
    assert items[0].source_scope == "personal"
    assert items[0].description == "personal"
    assert items[0].overrides_shared is True
    assert items[0].share_config is None
    assert "share_config" not in items[0].to_dict()
    assert items[0].tool_dependencies == []
    assert items[0].mcp_dependencies == []
    assert items[0].skill_dependencies == []


@pytest.mark.asyncio
async def test_personal_skills_are_isolated_by_uid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """不同 uid 的个人 Skill 存储与解析互相隔离，各自读取自己目录内容。"""
    roots = {uid: _personal_skill_root(tmp_path, monkeypatch, uid) for uid in ("user-a", "user-b")}
    _write_personal_skill(roots["user-a"], "demo", "from a")
    _write_personal_skill(roots["user-b"], "demo", "from b")

    user_a = await svc.list_personal_skills("user-a")
    user_b = await svc.list_personal_skills("user-b")

    assert user_a[0].description == "from a"
    assert user_b[0].description == "from b"
    assert user_a[0].source_dir != user_b[0].source_dir


@pytest.mark.asyncio
async def test_skill_cards_keep_shadowed_shared_item_for_management(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """管理卡片同时保留被个人 Skill 遮蔽的同名共享项，并分别标记覆盖与遮蔽状态。"""
    personal_root = _personal_skill_root(tmp_path, monkeypatch)
    _write_personal_skill(personal_root, "demo", "personal")
    shared = Skill(
        id=1,
        slug="demo",
        name="Shared Demo",
        description="shared",
        source_type="upload",
        dir_path="shared/demo",
        enabled=True,
        created_by="user-1",
        share_config={"version": 2, "read_scope": None, "manage_scope": None},
    )

    class FakeRepo:
        """返回预置全部共享 Skill 列表的仓库桩。"""
        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def list_all(self):
            """返回预置共享 Skill 列表。"""
            return [shared]

    monkeypatch.setattr(svc, "SkillRepository", FakeRepo)

    cards = await svc.list_skill_cards_for_user(None, _user("user-1", role="user"))

    assert [(item.slug, item.source_scope) for item in cards] == [
        ("demo", "personal"),
        ("demo", "shared"),
    ]
    assert cards[0].overrides_shared is True
    assert cards[1].shadowed_by_personal is True


@pytest.mark.asyncio
async def test_confirm_personal_skill_draft_uses_original_slug_without_database(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """个人 Skill 草稿确认不访问数据库，使用原始 slug 安装到 UserWorkspace 并清理草稿目录。"""
    personal_root = _personal_skill_root(tmp_path, monkeypatch)
    draft_id = "11111111-1111-1111-1111-111111111111"
    draft_dir = tmp_path / "runtime/skill_import_drafts" / draft_id
    item_dir = draft_dir / "items" / "item-1"
    item_dir.mkdir(parents=True)
    (item_dir / "SKILL.md").write_text(
        "---\nname: demo\ndescription: personal demo\n---\n# Demo\n",
        encoding="utf-8",
    )
    (draft_dir / "metadata.json").write_text(
        svc.json.dumps(
            {
                "created_by": "user-1",
                "source_type": "remote",
                "expires_at": svc.time.time() + 300,
                "items": [
                    {
                        "slug": "demo-v2",
                        "original_name": "demo",
                        "source_dir": "items/item-1",
                        "success": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("COPIACLAW_RUNTIME_DIR", str(tmp_path / "runtime"))

    results = await svc.confirm_personal_skill_install_draft(
        draft_id=draft_id,
        slugs=["demo-v2"],
        operator=_user("user-1", role="user"),
    )

    assert results[0]["success"] is True
    assert results[0]["slug"] == "demo"
    assert results[0]["requested_slug"] == "demo-v2"
    assert (personal_root / "demo" / "SKILL.md").exists()
    assert not draft_dir.exists()

@pytest.mark.asyncio
async def test_export_skill_zip_closes_tempfile_descriptor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """导出 Skill ZIP 后必须关闭 mkstemp 返回的文件描述符，且包内包含顶层 slug 目录。"""
    skill_dir = tmp_path / "skill-sources/shared" / "demo"
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text("---\nname: demo\ndescription: demo\n---\n", encoding="utf-8")
    item = Skill(slug="demo", name="demo", description="demo", dir_path="shared/demo", created_by="root")

    async def fake_get_manageable_skill_or_raise(_db, _operator, _slug: str):
        """返回预置可管理 Skill。"""
        return item

    monkeypatch.setattr(svc, "get_manageable_skill_or_raise", fake_get_manageable_skill_or_raise)
    created: list[tuple[int, str]] = []
    closed: list[int] = []
    real_mkstemp = svc.tempfile.mkstemp
    real_close = svc.os.close

    def tracking_mkstemp(*args, **kwargs):
        """记录真实 mkstemp 创建的 fd 与路径。"""
        fd, path = real_mkstemp(*args, **kwargs)
        created.append((fd, path))
        return fd, path

    def tracking_close(fd: int):
        """记录被关闭的 fd 后调用真实 close。"""
        closed.append(fd)
        real_close(fd)

    monkeypatch.setattr(svc.tempfile, "mkstemp", tracking_mkstemp)
    monkeypatch.setattr(svc.os, "close", tracking_close)

    export_path, filename = await svc.export_skill_zip(object(), slug="demo", operator=_user("root"))

    assert filename == "demo.zip"
    assert created and created[0][0] in closed
    with zipfile.ZipFile(export_path) as zf:
        assert any(name.startswith("demo/") for name in zf.namelist())
    Path(export_path).unlink(missing_ok=True)


@pytest.mark.asyncio
async def test_create_skill_node_cleans_up_written_file_and_new_dirs_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """创建文件后元数据校验或提交失败时，删除已写文件并回收本次新建的空目录。"""
    skill_dir = tmp_path / "skill-sources/shared" / "demo"
    skill_dir.mkdir(parents=True, exist_ok=True)
    item = Skill(slug="demo", name="demo", description="demo", dir_path="shared/demo", created_by="root")

    async def fake_get_manageable_skill_or_raise(_db, _operator, _slug: str):
        """返回预置可管理 Skill。"""
        return item

    async def fail_metadata_update(*_args, **_kwargs):
        """模拟元数据校验失败。"""
        raise ValueError("invalid metadata")

    monkeypatch.setattr(svc, "get_manageable_skill_or_raise", fake_get_manageable_skill_or_raise)
    monkeypatch.setattr(svc, "_update_skill_metadata_if_skills_md", fail_metadata_update)

    with pytest.raises(ValueError, match="invalid metadata"):
        await svc.create_skill_node(
            _UnitOfWork(),
            slug="demo",
            relative_path="nested/deep/note.md",
            is_dir=False,
            content="content",
            updated_by="root",
            operator=_user("root"),
        )

    assert not (skill_dir / "nested").exists()
