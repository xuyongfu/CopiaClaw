"""测试工具审批中间件的默认/信任模式、路径判定与图装配契约。"""
from types import SimpleNamespace

import pytest

from copiaclaw.agents.buildin.chatbot import graph as chatbot_graph
from copiaclaw.agents.tool_approval import create_tool_approval_middleware, normalize_tool_approval_mode

PROJECT_ROOT = "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111"


def _requires_approval(middleware, tool_name: str, file_path: object = None) -> bool:
    """按中断配置计算指定工具在当前请求下是否需要审批。"""
    config = middleware.interrupt_on[tool_name]
    predicate = config.get("when")
    if predicate is None:
        return True
    request = SimpleNamespace(tool_call={"name": tool_name, "args": {"file_path": file_path}})
    return predicate(request)


def test_default_mode_auto_approves_writes_inside_current_project():
    """验证默认模式下项目内写入/编辑自动放行，且审批决策仅允许 approve/reject。"""
    middleware = create_tool_approval_middleware("default", current_project_path=PROJECT_ROOT)

    assert _requires_approval(middleware, "write_file", f"{PROJECT_ROOT}/outputs/report.md") is False
    assert _requires_approval(middleware, "edit_file", f"{PROJECT_ROOT}/notes.md") is False
    assert all(config["allowed_decisions"] == ["approve", "reject"] for config in middleware.interrupt_on.values())


def test_default_mode_keeps_project_external_writes_and_execute_behind_approval():
    """验证默认模式下项目外写入（含前缀相似的兄弟目录）与 execute 仍需审批。"""
    middleware = create_tool_approval_middleware("default", current_project_path=PROJECT_ROOT)

    assert _requires_approval(middleware, "write_file", "/home/gem/user-data/projects/other/report.md") is True
    assert _requires_approval(middleware, "edit_file", f"{PROJECT_ROOT}-other/report.md") is True
    assert _requires_approval(middleware, "execute") is True


@pytest.mark.parametrize(
    "file_path",
    [
        None,
        "relative.txt",
        f"{PROJECT_ROOT}/../other/report.md",
        f"{PROJECT_ROOT}\\report.md",
        "https://example.com/report.md",
    ],
)
def test_default_mode_fail_closes_invalid_write_paths(file_path):
    """验证默认模式下缺失、相对、越界、反斜杠或 URL 等非法写入路径均 fail-closed 进入审批。"""
    middleware = create_tool_approval_middleware("default", current_project_path=PROJECT_ROOT)

    assert _requires_approval(middleware, "write_file", file_path) is True


def test_default_mode_without_current_project_keeps_writes_behind_approval():
    """验证缺少 current_project_path 时默认模式不会自动放行任何写入。"""
    middleware = create_tool_approval_middleware("default")

    assert _requires_approval(middleware, "write_file", f"{PROJECT_ROOT}/report.md") is True


@pytest.mark.asyncio
async def test_chatbot_graph_assembles_approval_with_current_project(monkeypatch):
    """验证 chatbot 图以当前项目目录装配审批中间件，项目内写入放行、项目外写入与 execute 需审批。"""
    monkeypatch.setattr(chatbot_graph, "create_agent_filesystem_middleware", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(
        chatbot_graph,
        "create_summary_middleware_from_context",
        lambda _context, **_kwargs: object(),
    )

    async def no_optional_middleware(_context):
        """返回空占位，跳过可选的记忆与子任务中间件装配。"""
        return None

    monkeypatch.setattr(chatbot_graph, "create_memory_middleware", no_optional_middleware)
    monkeypatch.setattr(chatbot_graph, "create_subagent_task_middleware", no_optional_middleware)
    context = SimpleNamespace(
        model="test-provider:test-model",
        tool_approval_mode="default",
        workdir_relative_path="projects/11111111-1111-4111-8111-111111111111",
    )

    middlewares = await chatbot_graph._build_middlewares(context, object())
    approval = next(middleware for middleware in middlewares if hasattr(middleware, "interrupt_on"))

    assert _requires_approval(approval, "write_file", f"{PROJECT_ROOT}/report.md") is False
    assert _requires_approval(approval, "write_file", "/home/gem/user-data/projects/other/report.md") is True
    assert _requires_approval(approval, "execute") is True


def test_always_trust_mode_does_not_build_approval_middleware():
    """验证 always_trust 模式不创建审批中间件。"""
    assert create_tool_approval_middleware("always_trust") is None


def test_unknown_tool_approval_mode_is_rejected():
    """验证未知的 tool_approval_mode 被明确拒绝。"""
    with pytest.raises(ValueError, match="不支持的 tool_approval_mode"):
        normalize_tool_approval_mode("unknown")
