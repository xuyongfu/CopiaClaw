"""覆盖技能管理路由：可见技能列表、个人与共享技能安装删除、上传与远程导入、依赖管理、文件树读取导出以及内置技能同步的权限与参数透传。"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from copiaclaw.storage.postgres.models_business import Skill, User

from server.routers.skill_router import skills, user_skills
from server.utils.auth_middleware import get_admin_user, get_db, get_required_user


def _build_app(*, role: str = "admin") -> FastAPI:
    """按角色构建注入伪数据库与认证依赖的 FastAPI 测试应用，用于技能路由测试。"""
    app = FastAPI()
    app.include_router(skills, prefix="/api")
    app.include_router(user_skills, prefix="/api")

    async def fake_db():
        """测试桩：返回空数据库依赖。"""
        return None

    async def fake_required_user():
        """测试桩：按 role 构造并返回当前用户。"""
        return User(
            username=role,
            uid=role,
            password_hash="x",
            role=role,
            department_id=1,
        )

    async def fake_admin_user():
        """测试桩：非管理员角色返回 403，否则复用当前用户。"""
        if role not in {"admin", "superadmin"}:
            raise HTTPException(status_code=403, detail="需要管理员权限")
        return await fake_required_user()

    app.dependency_overrides[get_db] = fake_db
    app.dependency_overrides[get_required_user] = fake_required_user
    app.dependency_overrides[get_admin_user] = fake_admin_user
    return app


def _skill(
    slug: str = "demo",
    *,
    source_type: str = "upload",
    created_by: str = "admin",
    enabled: bool = True,
    user_uids: list[str] | None = None,
) -> Skill:
    """构造用于路由测试的 Skill 对象，默认把读写管理范围授予创建者并允许覆盖来源、启用状态与共享用户。"""
    return Skill(
        slug=slug,
        name=slug,
        description="demo skill",
        source_type=source_type,
        dir_path=f"shared/{slug}",
        share_config={
            "version": 2,
            "read_scope": {"access_level": "user", "user_uids": user_uids or [created_by]},
            "manage_scope": {"access_level": "user", "user_uids": user_uids or [created_by]},
        },
        enabled=enabled,
        created_by=created_by,
        updated_by=created_by,
    )


def test_list_visible_skills_route_returns_allowed_levels_and_can_manage(monkeypatch):
    """验证管理员获取可见技能列表时返回 can_manage 与允许的共享范围选项。"""
    async def fake_list_visible_skills_for_management(_db, user):
        """测试桩：断言管理员 uid 并返回单个技能。"""
        assert user.uid == "admin"
        return [_skill()]

    monkeypatch.setattr(
        "server.routers.skill_router.list_visible_skills_for_management",
        fake_list_visible_skills_for_management,
    )

    client = TestClient(_build_app())
    resp = client.get("/api/system/skills")

    assert resp.status_code == 200, resp.text
    payload = resp.json()
    assert payload["success"] is True
    assert payload["data"][0]["slug"] == "demo"
    assert payload["data"][0]["can_manage"] is True
    assert payload["allowed_access_levels"] == ["global", "department", "user"]


def test_list_visible_skills_route_allows_normal_user_readonly_items(monkeypatch):
    """验证普通用户获取可见技能列表时仍返回可管理标记，且允许范围仅限 user 级。"""
    async def fake_list_visible_skills_for_management(_db, user):
        """测试桩：断言普通用户 uid 并返回自有禁用技能与共享技能。"""
        assert user.uid == "user"
        return [
            _skill(slug="owned-disabled", created_by="user", enabled=False),
            _skill(slug="shared", created_by="other", user_uids=["user"]),
        ]

    monkeypatch.setattr(
        "server.routers.skill_router.list_visible_skills_for_management",
        fake_list_visible_skills_for_management,
    )

    client = TestClient(_build_app(role="user"))
    resp = client.get("/api/system/skills")

    assert resp.status_code == 200, resp.text
    payload = resp.json()
    assert payload["success"] is True
    assert [(item["slug"], item["can_manage"]) for item in payload["data"]] == [
        ("owned-disabled", True),
        ("shared", True),
    ]
    assert payload["allowed_access_levels"] == ["user"]


def test_list_accessible_skills_route(monkeypatch):
    """验证普通用户访问 /api/skills/accessible 返回可访问技能及管理标记。"""
    async def fake_list_accessible_skills(_db, user):
        """测试桩：断言普通用户 uid 并返回其自有技能。"""
        assert user.uid == "user"
        return [_skill(created_by="user")]

    monkeypatch.setattr("server.routers.skill_router.list_accessible_skills", fake_list_accessible_skills)

    client = TestClient(_build_app(role="user"))
    resp = client.get("/api/skills/accessible")

    assert resp.status_code == 200, resp.text
    payload = resp.json()
    assert payload["success"] is True
    assert payload["data"][0]["slug"] == "demo"
    assert payload["data"][0]["can_manage"] is True


def test_list_skill_cards_route_scans_personal_source(monkeypatch):
    """验证技能卡片路由调用个人技能列表服务，且响应不包含 personal_cache 缓存字段。"""
    captured = {}

    async def fake_list_skill_cards(_db, user):
        """测试桩：记录用户 uid 并返回个人来源技能。"""
        captured["uid"] = user.uid
        item = _skill(source_type="personal", created_by="user")
        return [item]

    monkeypatch.setattr("server.routers.skill_router.list_skill_cards_for_user", fake_list_skill_cards)

    client = TestClient(_build_app(role="user"))
    resp = client.get("/api/skills")

    assert resp.status_code == 200, resp.text
    assert "personal_cache" not in resp.json()
    assert captured == {"uid": "user"}


def test_personal_skill_confirm_and_delete_routes(monkeypatch):
    """验证个人技能安装确认与删除路由把草稿、slug 与当前用户传给服务。"""
    async def fake_confirm(*, draft_id, slugs, operator):
        """测试桩：断言草稿、slug 与操作人并返回确认结果。"""
        assert draft_id == "draft-1"
        assert slugs == ["demo-v2"]
        assert operator.uid == "user"
        return [{"slug": "demo", "requested_slug": "demo-v2", "success": True}]

    async def fake_delete(uid, slug):
        """测试桩：断言删除的 uid 与 slug。"""
        assert (uid, slug) == ("user", "demo")

    monkeypatch.setattr("server.routers.skill_router.confirm_personal_skill_install_draft", fake_confirm)
    monkeypatch.setattr("server.routers.skill_router.delete_personal_skill", fake_delete)

    client = TestClient(_build_app(role="user"))
    confirm_resp = client.post(
        "/api/skills/personal/install-drafts/draft-1/confirm",
        json={"slugs": ["demo-v2"]},
    )
    delete_resp = client.delete("/api/skills/personal/demo")

    assert confirm_resp.status_code == 200, confirm_resp.text
    assert confirm_resp.json()["data"][0]["slug"] == "demo"
    assert delete_resp.status_code == 200, delete_resp.text


def test_prepare_skill_upload_route(monkeypatch):
    """验证上传技能准备路由读取上传文件并把文件名、内容和操作人传给 service。"""
    captured: dict[str, object] = {}

    async def fake_prepare_skill_upload(_db, *, filename, file_bytes, operator):
        """测试桩：捕获上传文件名、解码后内容与操作人 uid 并返回草稿结果。"""
        captured["filename"] = filename
        captured["file_bytes"] = file_bytes.decode("utf-8")
        captured["operator_uid"] = operator.uid
        return {"draft_id": "draft-1", "items": [{"slug": "demo", "success": True}]}

    monkeypatch.setattr("server.routers.skill_router.prepare_skill_upload", fake_prepare_skill_upload)

    client = TestClient(_build_app(role="user"))
    resp = client.post(
        "/api/skills/import/prepare",
        files={"file": ("SKILL.md", b"---\nname: demo\ndescription: demo skill\n---\n", "text/markdown")},
    )

    assert resp.status_code == 200, resp.text
    assert resp.json()["data"]["draft_id"] == "draft-1"
    assert captured == {
        "filename": "SKILL.md",
        "file_bytes": "---\nname: demo\ndescription: demo skill\n---\n",
        "operator_uid": "user",
    }


def test_remote_skill_prepare_and_admin_confirm_routes(monkeypatch):
    """验证管理员准备远程技能安装并确认草稿的路由参数透传与成功失败汇总。"""
    captured: dict[str, object] = {}

    async def fake_prepare_remote_skill_install(_db, *, source, skills, operator):
        """测试桩：记录远程来源、技能列表与操作人并返回草稿。"""
        captured["prepare"] = {"source": source, "skills": skills, "operator_uid": operator.uid}
        return {"draft_id": "draft-remote", "items": [{"slug": "frontend-design", "success": True}]}

    async def fake_confirm_skill_install_draft(_db, *, draft_id, share_config, slugs, operator):
        """测试桩：记录草稿、共享配置、slug 与操作人并返回含成功与失败项的结果。"""
        captured["confirm"] = {
            "draft_id": draft_id,
            "share_config": share_config,
            "slugs": slugs,
            "operator_uid": operator.uid,
        }
        return [
            {"slug": "frontend-design", "success": True},
            {"slug": "broken", "success": False, "error": "解析失败"},
        ]

    monkeypatch.setattr("server.routers.skill_router.prepare_remote_skill_install", fake_prepare_remote_skill_install)
    monkeypatch.setattr("server.routers.skill_router.confirm_skill_install_draft", fake_confirm_skill_install_draft)

    client = TestClient(_build_app(role="admin"))
    prepare_resp = client.post(
        "/api/skills/remote/prepare",
        json={"source": "anthropics/skills", "skills": ["frontend-design"]},
    )
    confirm_resp = client.post(
        "/api/skills/install-drafts/draft-remote/confirm",
        json={
            "share_config": {
                "version": 2,
                "read_scope": {"access_level": "user", "user_uids": ["admin"]},
                "manage_scope": None,
            },
            "slugs": ["frontend-design"],
        },
    )

    assert prepare_resp.status_code == 200, prepare_resp.text
    assert confirm_resp.status_code == 200, confirm_resp.text
    assert confirm_resp.json()["summary"] == {"total": 2, "success": 1, "failed": 1}
    assert captured["prepare"] == {
        "source": "anthropics/skills",
        "skills": ["frontend-design"],
        "operator_uid": "admin",
    }
    assert captured["confirm"]["draft_id"] == "draft-remote"
    assert captured["confirm"]["slugs"] == ["frontend-design"]
    assert captured["confirm"]["operator_uid"] == "admin"


def test_normal_user_cannot_confirm_shared_skill_install(monkeypatch):
    """验证普通用户确认共享技能安装时被管理员依赖拒绝并返回 403。"""
    async def unexpected_confirm(*_args, **_kwargs):
        """测试桩：若被调用即失败，断言普通用户请求不会进入共享安装服务。"""
        raise AssertionError("普通用户不应进入共享 Skill 安装服务")

    monkeypatch.setattr("server.routers.skill_router.confirm_skill_install_draft", unexpected_confirm)

    client = TestClient(_build_app(role="user"))
    response = client.post(
        "/api/skills/install-drafts/draft-remote/confirm",
        json={"share_config": None, "slugs": ["frontend-design"]},
    )

    assert response.status_code == 403


def test_dependency_options_route_checks_manage_permission(monkeypatch):
    """验证技能依赖选项路由先校验目标技能可管理，再把 slug 与当前用户传给依赖查询服务。"""
    captured: dict[str, object] = {}

    async def fake_get_manageable_skill_or_raise(_db, user, slug):
        """测试桩：记录可管理校验的 slug 与操作人并返回技能。"""
        captured["manageable"] = {"slug": slug, "operator_uid": user.uid}
        return _skill(slug=slug)

    async def fake_get_skill_dependency_options(_db, user, slug=None):
        """测试桩：记录依赖选项查询参数并返回工具、MCP 与技能依赖。"""
        captured["options"] = {"slug": slug, "operator_uid": user.uid}
        return {"tools": [{"slug": "calculator", "name": "Calculator"}], "mcps": ["mcp-a"], "skills": ["other"]}

    monkeypatch.setattr("server.routers.skill_router.get_manageable_skill_or_raise", fake_get_manageable_skill_or_raise)
    monkeypatch.setattr("server.routers.skill_router.get_skill_dependency_options", fake_get_skill_dependency_options)

    client = TestClient(_build_app())
    resp = client.get("/api/system/skills/dependency-options?slug=demo")

    assert resp.status_code == 200, resp.text
    assert resp.json()["data"]["skills"] == ["other"]
    assert captured["manageable"] == {"slug": "demo", "operator_uid": "admin"}
    assert captured["options"] == {"slug": "demo", "operator_uid": "admin"}


def test_skill_tree_and_file_routes_check_management_read_permission(monkeypatch):
    """验证技能文件树与文件读取路由把 slug、相对路径与当前用户传给具备管理读取校验的服务。"""
    captured: dict[str, object] = {}

    async def fake_get_skill_tree(_db, *, slug, operator):
        """测试桩：记录 slug 与操作人并返回技能文件树。"""
        captured["tree_slug"] = slug
        captured["tree_operator"] = operator.uid
        return [{"name": "SKILL.md", "path": "SKILL.md", "is_dir": False}]

    async def fake_read_skill_file(_db, *, slug, relative_path, operator):
        """测试桩：记录 slug、路径与操作人并返回文件内容。"""
        captured["file"] = {"slug": slug, "path": relative_path, "operator_uid": operator.uid}
        return {"path": relative_path, "content": "---\nname: demo\n---\n"}

    monkeypatch.setattr("server.routers.skill_router.get_skill_tree", fake_get_skill_tree)
    monkeypatch.setattr("server.routers.skill_router.read_skill_file", fake_read_skill_file)

    client = TestClient(_build_app(role="user"))
    tree_resp = client.get("/api/system/skills/demo/tree")
    file_resp = client.get("/api/system/skills/demo/file?path=SKILL.md")

    assert tree_resp.status_code == 200, tree_resp.text
    assert file_resp.status_code == 200, file_resp.text
    assert captured["tree_slug"] == "demo"
    assert captured["tree_operator"] == "user"
    assert captured["file"] == {"slug": "demo", "path": "SKILL.md", "operator_uid": "user"}


def test_skill_export_route_still_checks_manage_permission(monkeypatch, tmp_path):
    """验证技能导出路由调用导出服务并透传 slug 与当前用户。"""
    captured: dict[str, object] = {}
    export_path = tmp_path / "demo.zip"
    export_path.write_bytes(b"zip")

    async def fake_export_skill_zip(_db, *, slug, operator):
        """测试桩：记录导出 slug 与操作人并返回临时 zip 路径与文件名。"""
        captured["export_slug"] = slug
        captured["operator_uid"] = operator.uid
        return str(export_path), "demo.zip"

    monkeypatch.setattr("server.routers.skill_router.export_skill_zip", fake_export_skill_zip)

    client = TestClient(_build_app())
    resp = client.get("/api/system/skills/demo/export")

    assert resp.status_code == 200, resp.text
    assert captured["export_slug"] == "demo"
    assert captured["operator_uid"] == "admin"


def test_update_skill_dependencies_route_passes_operator(monkeypatch):
    """验证更新技能依赖路由把工具、MCP、技能依赖及操作人完整传给 service。"""
    captured: dict[str, object] = {}

    async def fake_update_skill_dependencies(
        _db,
        *,
        slug,
        tool_dependencies,
        mcp_dependencies,
        skill_dependencies,
        operator,
    ):
        """测试桩：记录依赖更新参数与操作人并返回更新后的技能。"""
        captured["slug"] = slug
        captured["tool_dependencies"] = tool_dependencies
        captured["mcp_dependencies"] = mcp_dependencies
        captured["skill_dependencies"] = skill_dependencies
        captured["operator_uid"] = operator.uid
        return _skill(slug=slug)

    monkeypatch.setattr("server.routers.skill_router.update_skill_dependencies", fake_update_skill_dependencies)

    client = TestClient(_build_app())
    resp = client.put(
        "/api/system/skills/demo/dependencies",
        json={
            "tool_dependencies": ["calculator"],
            "mcp_dependencies": ["mcp-a"],
            "skill_dependencies": ["other-skill"],
        },
    )

    assert resp.status_code == 200, resp.text
    assert captured == {
        "slug": "demo",
        "tool_dependencies": ["calculator"],
        "mcp_dependencies": ["mcp-a"],
        "skill_dependencies": ["other-skill"],
        "operator_uid": "admin",
    }


def test_builtin_routes_require_admin():
    """验证普通用户访问内置技能列表路由返回 403。"""
    client = TestClient(_build_app(role="user"))

    resp = client.get("/api/system/skills/builtin")

    assert resp.status_code == 403


def test_sync_builtin_skills_route(monkeypatch):
    """验证同步内置技能路由以当前管理员作为创建人调用初始化服务并返回技能列表。"""
    captured: dict[str, str] = {}

    async def fake_init_builtin_skills(_db, *, created_by):
        """测试桩：记录 created_by 并返回内置技能。"""
        captured["created_by"] = created_by
        return [_skill(slug="builtin-demo", source_type="builtin")]

    monkeypatch.setattr("server.routers.skill_router.init_builtin_skills", fake_init_builtin_skills)

    client = TestClient(_build_app())
    resp = client.post("/api/system/skills/builtin/sync")

    assert resp.status_code == 200, resp.text
    assert resp.json()["data"][0]["slug"] == "builtin-demo"
    assert captured == {"created_by": "admin"}
