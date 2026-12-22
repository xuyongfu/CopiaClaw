"""覆盖 Agent 状态合并与展示 artifact 路径规范化边界的单元测试。"""
import pytest

from copiaclaw.agents.backends.sandbox import backend as sandbox_backend
from copiaclaw.agents.buildin.chatbot.state import merge_subagent_runs
from copiaclaw.agents.state import merge_artifacts
from copiaclaw.agents.toolkits.buildin.tools import _normalize_presented_artifact_path
from copiaclaw.agents.backends.paths import CONVERSATION_HISTORY_DIR_NAME, LARGE_TOOL_RESULTS_DIR_NAME


def _runtime_with_thread(thread_id: str, uid: str = "user-1"):
    """构造带线程上下文与工作目录信息的最小运行时桩。"""
    context = type(
        "RuntimeContext",
        (),
        {
            "thread_id": thread_id,
            "runtime_scope_id": thread_id,
            "workdir_relative_path": "projects/11111111-1111-4111-8111-111111111111",
            "workdir_path": "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111",
            "uid": uid,
        },
    )()
    return type("RuntimeStub", (), {"context": context})()


def _stub_output_exists(monkeypatch: pytest.MonkeyPatch, exists: bool = True) -> None:
    """用伪造沙盒后端替换 ProvisionerSandboxBackend，并控制常规文件存在性判断。"""
    class FakeBackend:
        """伪造沙盒后端，校验创建参数并按固定结果回答文件存在性。"""
        def __init__(self, **kwargs):
            """断言后端以 create_if_missing=True 创建。"""
            assert kwargs["create_if_missing"] is True

        def regular_file_exists(self, _path: str) -> bool:
            """返回预设的常规文件存在性结果。"""
            return exists

    monkeypatch.setattr(sandbox_backend, "ProvisionerSandboxBackend", FakeBackend)


def test_merge_artifacts_deduplicates_and_preserves_order():
    """验证 merge_artifacts 跨批次去重且保留首次出现顺序。"""
    assert merge_artifacts(
        ["/home/gem/user-data/outputs/a.md"],
        ["/home/gem/user-data/outputs/a.md", "/home/gem/user-data/outputs/b.md"],
    ) == [
        "/home/gem/user-data/outputs/a.md",
        "/home/gem/user-data/outputs/b.md",
    ]


def test_merge_subagent_runs_does_not_merge_entries_without_run_id():
    """验证缺少 run_id 的 subagent run 条目按追加保留，不互相覆盖。"""
    assert merge_subagent_runs(
        [{"id": "run-1", "status": "completed"}],
        [
            {"id": "run-1", "status": "failed", "error": "boom"},
            {"id": "run-2", "status": "completed"},
        ],
    ) == [
        {"id": "run-1", "status": "completed"},
        {"id": "run-1", "status": "failed", "error": "boom"},
        {"id": "run-2", "status": "completed"},
    ]


def test_merge_subagent_runs_updates_existing_run_by_run_id():
    """验证相同 run_id 的 subagent run 以新字段更新既有条目。"""
    assert merge_subagent_runs(
        [
            {
                "id": "tool-1",
                "run_id": "agent-run-1",
                "child_thread_id": "child-thread",
                "status": "running",
            }
        ],
        [
            {
                "id": "tool-1",
                "run_id": "agent-run-1",
                "child_thread_id": "child-thread",
                "status": "completed",
            }
        ],
    ) == [
        {
            "id": "tool-1",
            "run_id": "agent-run-1",
            "child_thread_id": "child-thread",
            "status": "completed",
        }
    ]


def test_merge_subagent_runs_keeps_continuation_run_history():
    """验证同一子线程后续续跑使用新 run_id 时保留旧 run 历史而非合并。"""
    assert merge_subagent_runs(
        [
            {
                "id": "tool-old",
                "run_id": "agent-run-old",
                "child_thread_id": "child-thread",
                "status": "completed",
                "completed_at": "2026-06-20T01:00:00Z",
            }
        ],
        [
            {
                "id": "tool-new",
                "run_id": "agent-run-new",
                "child_thread_id": "child-thread",
                "status": "pending",
            }
        ],
    ) == [
        {
            "id": "tool-old",
            "run_id": "agent-run-old",
            "child_thread_id": "child-thread",
            "status": "completed",
            "completed_at": "2026-06-20T01:00:00Z",
        },
        {
            "id": "tool-new",
            "run_id": "agent-run-new",
            "child_thread_id": "child-thread",
            "status": "pending",
        },
    ]


def test_merge_subagent_runs_does_not_merge_different_run_ids_by_state_id():
    """验证即使状态条目 id 相同，不同 run_id 的 subagent run 也分开保留。"""
    assert merge_subagent_runs(
        [
            {
                "id": "tool-1",
                "run_id": "agent-run-old",
                "child_thread_id": "child-thread",
                "status": "completed",
            }
        ],
        [
            {
                "id": "tool-1",
                "run_id": "agent-run-new",
                "child_thread_id": "child-thread",
                "status": "pending",
            }
        ],
    ) == [
        {
            "id": "tool-1",
            "run_id": "agent-run-old",
            "child_thread_id": "child-thread",
            "status": "completed",
        },
        {
            "id": "tool-1",
            "run_id": "agent-run-new",
            "child_thread_id": "child-thread",
            "status": "pending",
        },
    ]


def test_normalize_presented_artifact_path_rejects_host_path():
    """验证展示 artifact 路径拒绝宿主机 saves/threads 路径并抛出可见范围错误。"""
    with pytest.raises(ValueError, match="可见范围"):
        _normalize_presented_artifact_path(
            "saves/threads/thread-1/user-data/outputs/report.md",
            _runtime_with_thread("thread-1"),
        )


def test_normalize_presented_artifact_path_accepts_virtual_path(monkeypatch: pytest.MonkeyPatch):
    """验证项目工作目录下 outputs 的沙盒虚拟路径在文件存在时原样通过规范化。"""
    thread_id = "artifacts-virtual-path"
    _stub_output_exists(monkeypatch)

    normalized = _normalize_presented_artifact_path(
        "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/outputs/summary.txt",
        _runtime_with_thread(thread_id),
    )

    assert normalized == "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/outputs/summary.txt"


def test_normalize_presented_artifact_path_accepts_any_visible_regular_file(monkeypatch: pytest.MonkeyPatch):
    """验证可见范围内任意目录的常规文件均可通过规范化，不限于 outputs。"""
    thread_id = "artifacts-reject-path"
    _stub_output_exists(monkeypatch)

    assert (
        _normalize_presented_artifact_path(
            "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/uploads/note.txt",
            _runtime_with_thread(thread_id),
        )
        == "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/uploads/note.txt"
    )


def test_normalize_presented_artifact_path_does_not_special_case_internal_names(monkeypatch: pytest.MonkeyPatch):
    """验证大工具结果与会话历史等内部目录名没有特例，仍按可见常规文件处理。"""
    thread_id = "artifacts-reject-internal"
    _stub_output_exists(monkeypatch)

    for dir_name in [LARGE_TOOL_RESULTS_DIR_NAME, CONVERSATION_HISTORY_DIR_NAME, "large_tool_history"]:
        path = f"/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/outputs/{dir_name}/stage.txt"
        assert _normalize_presented_artifact_path(path, _runtime_with_thread(thread_id)) == path
