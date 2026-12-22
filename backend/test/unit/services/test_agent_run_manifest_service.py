"""运行清单构建、脱敏与指纹规范化的单元测试。"""

from __future__ import annotations

import pytest

from copiaclaw.services.agent_run_manifest_service import (
    _manifest_skill_scope,
    build_manifest_payload,
    canonical_json,
    compute_config_digest,
    compute_manifest_fingerprint,
    resolve_skill_entries,
)


def _manifest(**overrides):
    """构造默认清单载荷并按关键字覆盖字段，供指纹与脱敏断言复用。"""
    payload = {
        "run_type": "chat",
        "agent_slug": "main",
        "backend_id": "chatbot",
        "model_spec": "siliconflow-cn:Pro/MiniMaxAI/MiniMax-M2.5",
        "tool_approval_mode": "default",
        "normalized_context": {
            "model": "siliconflow-cn:Pro/MiniMaxAI/MiniMax-M2.5",
            "tools": ["fs", "web"],
            "mcps": [],
            "skills": ["code-review"],
            "max_execution_steps": 150,
            "model_retry_times": 2,
            "system_prompt": "You are a reviewer.",
            "summary_prompt": "Summarize: {messages}",
        },
        "limits": {"max_execution_steps": 150, "model_retry_times": 2},
        "skill_entries": [{"slug": "code-review", "version": "1.2.0", "content_hash": "abc123"}],
        "code_revision": None,
    }
    payload.update(overrides)
    return build_manifest_payload(
        run_type=payload["run_type"],
        agent_slug=payload["agent_slug"],
        backend_id=payload["backend_id"],
        model_spec=payload["model_spec"],
        tool_approval_mode=payload["tool_approval_mode"],
        normalized_context=payload["normalized_context"],
        skill_entries=payload["skill_entries"],
        code_revision=payload["code_revision"],
        limits=payload["limits"],
    )


def test_same_assets_produce_same_fingerprint_regardless_of_field_order():
    """验证 canonical_json 与清单指纹不受字典字段顺序影响。"""
    first = _manifest()
    second = _manifest(
        normalized_context={
            "skills": ["code-review"],
            "mcps": [],
            "tools": ["fs", "web"],
            "summary_prompt": "Summarize: {messages}",
            "system_prompt": "You are a reviewer.",
            "model_retry_times": 2,
            "max_execution_steps": 150,
            "model": "siliconflow-cn:Pro/MiniMaxAI/MiniMax-M2.5",
        }
    )

    assert compute_manifest_fingerprint(first) == compute_manifest_fingerprint(second)
    assert canonical_json({"b": 1, "a": 2}) == canonical_json({"a": 2, "b": 1})


def test_different_assets_produce_different_fingerprint():
    """验证 skill 版本变化会改变清单指纹。"""
    changed = _manifest(skill_entries=[{"slug": "code-review", "version": "1.3.0", "content_hash": "abc123"}])

    assert compute_manifest_fingerprint(_manifest()) != compute_manifest_fingerprint(changed)


def test_preload_skill_config_changes_config_digest():
    """验证向上下文加入 preload_skills 会改变 config_digest。"""
    base_context = _manifest()["config_digest"]
    changed_context = {
        **{
            "model": "siliconflow-cn:Pro/MiniMaxAI/MiniMax-M2.5",
            "tools": ["fs", "web"],
            "mcps": [],
            "skills": ["code-review"],
            "max_execution_steps": 150,
            "model_retry_times": 2,
            "system_prompt": "You are a reviewer.",
            "summary_prompt": "Summarize: {messages}",
        },
        "preload_skills": ["code-review"],
    }

    assert base_context != compute_config_digest(changed_context)


def test_preloaded_dependency_content_changes_manifest_fingerprint():
    """验证预加载依赖内容变化会通过 preload_content_hash 改变清单指纹，即使 slug 顺序不变。"""
    normalized_context = {"skills": ["parent"], "preload_skills": ["parent"]}
    first_slugs, first_hashes, _ = _manifest_skill_scope(
        normalized_context,
        {
            "preloaded_skills": ["parent", "dependency"],
            "preloaded_skill_contents": {"parent": "first", "dependency": "dependency"},
        },
    )
    second_slugs, second_hashes, _ = _manifest_skill_scope(
        normalized_context,
        {
            "preloaded_skills": ["parent", "dependency"],
            "preloaded_skill_contents": {"parent": "changed", "dependency": "dependency"},
        },
    )

    assert first_slugs == second_slugs == ["parent", "dependency"]
    first = _manifest(
        skill_entries=[
            {"slug": slug, "version": None, "content_hash": None, "preload_content_hash": first_hashes[slug]}
            for slug in first_slugs
        ]
    )
    second = _manifest(
        skill_entries=[
            {"slug": slug, "version": None, "content_hash": None, "preload_content_hash": second_hashes[slug]}
            for slug in second_slugs
        ]
    )
    assert compute_manifest_fingerprint(first) != compute_manifest_fingerprint(second)


@pytest.mark.asyncio
async def test_personal_preloaded_skill_does_not_borrow_shadowed_database_identity():
    """验证个人预加载 skill 遮蔽同名数据库记录时使用个人内容哈希，且不回填数据库 version/content_hash。"""
    class FakeResult:
        """伪造查询结果，返回带共享版本身份的行对象。"""
        def first(self):
            """返回固定共享版本行供个人 skill 身份隔离断言使用。"""
            return type("Row", (), {"version": "shared-v1", "content_hash": "shared-hash"})()

    class FakeDB:
        """伪造数据库会话，忽略查询语句并返回共享版本结果。"""
        async def execute(self, statement):
            """忽略查询语句并返回 FakeResult。"""
            del statement
            return FakeResult()

    entries = await resolve_skill_entries(
        FakeDB(),
        ["shadowed"],
        preload_content_hashes={"shadowed": "personal-root-hash"},
        personal_skill_slugs={"shadowed"},
    )

    assert entries == [
        {
            "slug": "shadowed",
            "version": None,
            "content_hash": None,
            "preload_content_hash": "personal-root-hash",
        }
    ]


def test_manifest_excludes_prompts_and_secret_shaped_values():
    """验证清单不直接序列化 prompt 或密钥形状字段，仅通过 config_digest 与资源列表表达上下文身份。"""
    context = {
        "system_prompt": "SECRET-PROMPT-BODY",
        "summary_prompt": "SECRET-SUMMARY-BODY",
        "api_key": "sk-live-abcdef",
        "token": "tok-live-abcdef",
        "tools": ["fs"],
        "mcps": [],
        "skills": [],
    }
    manifest = build_manifest_payload(
        run_type="chat",
        agent_slug="main",
        backend_id="chatbot",
        model_spec=None,
        tool_approval_mode=None,
        normalized_context=context,
        skill_entries=[],
        code_revision=None,
        limits={},
    )
    serialized = canonical_json(manifest)

    assert "SECRET-PROMPT-BODY" not in serialized
    assert "SECRET-SUMMARY-BODY" not in serialized
    assert "sk-live-abcdef" not in serialized
    assert "tok-live-abcdef" not in serialized
    # 未列入直接字段的 context 值只能以 config_digest 摘要存在。
    assert manifest["config_digest"] == compute_config_digest(context)
    assert manifest["resources"] == {"tools": ["fs"], "mcps": [], "skills": []}


def test_missing_code_revision_is_explicitly_unresolved():
    """验证缺少代码版本时清单显式记录 unresolved 且版本号为 1。"""
    manifest = _manifest()

    assert manifest["code_revision"] == "unresolved"
    assert manifest["manifest_version"] == 1


def test_non_string_model_spec_normalizes_to_none():
    """验证空字符串模型规格归一化为 None。"""
    manifest = _manifest(model_spec="")

    assert manifest["model"] == {"spec": None}


@pytest.mark.parametrize(
    ("field", "expected"),
    [
        ("max_execution_steps", 150),
        ("model_retry_times", 2),
    ],
)
def test_limits_captured_from_context(field, expected):
    """验证清单 limits 从上下文的步数与重试配置中捕获。"""
    assert _manifest()["limits"][field] == expected


def test_effective_limits_fill_schema_defaults_for_unset_fields():
    """验证有效 limits 用后端 Schema 默认值补足未设置字段，且无后端时不填充默认值。"""
    from copiaclaw.agents.context import BaseContext
    from copiaclaw.services.agent_run_manifest_service import _effective_limits

    class FakeBackend:
        """暴露 BaseContext 作为 context_schema 的最小后端替身。"""
        context_schema = BaseContext

    effective = _effective_limits(FakeBackend(), {"max_execution_steps": 200})

    assert effective["max_execution_steps"] == 200
    assert effective["model_retry_times"] == 2
    assert _effective_limits(None, {"max_execution_steps": 200})["model_retry_times"] is None
