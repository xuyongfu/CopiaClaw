"""测试 chat_service 中的 interrupt 相关函数"""

import json
from types import SimpleNamespace

import pytest

from copiaclaw.services.chat_service import (
    _build_ask_user_question_payload,
    _build_tool_approval_payload,
    _normalize_interrupt_questions,
    stream_agent_resume,
)
from copiaclaw.services import chat_service as svc
from copiaclaw.utils.question_utils import normalize_options


class _FakeSession:
    """仅统计 commit 次数的会话替身。"""
    def __init__(self):
        """初始化提交计数。"""
        self.commit_count = 0

    async def commit(self):
        """记录一次提交。"""
        self.commit_count += 1


async def _resolve_test_workdir(**_kwargs):
    """返回测试 Conversation 的 Project Workdir。"""

    return "projects/11111111-1111-4111-8111-111111111111"


def test_build_tool_approval_payload_rejects_mismatched_lists():
    """验证 action_requests 与 review_configs 数量不匹配时工具审批载荷返回 None。"""
    assert _build_tool_approval_payload({"action_requests": [{}], "review_configs": []}, "thread-1") is None


class TestNormalizeInterruptOptions:
    """测试 question_utils.normalize_options 的选项归一化行为"""

    def test_empty_input(self):
        """验证 None 与空列表输入都归一化为空选项列表。"""
        assert normalize_options(None) == []
        assert normalize_options([]) == []

    def test_deeply_nested_json_is_rejected(self):
        """验证深度嵌套 JSON 字符串被安全拒绝并返回空列表，避免递归过深。"""
        raw = "[" * 10_000 + "0" + "]" * 10_000
        assert normalize_options(raw) == []

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            (
                [{"label": "选项1", "value": "option1"}, {"label": "选项2", "value": "option2"}],
                [{"label": "选项1", "value": "option1"}, {"label": "选项2", "value": "option2"}],
            ),
            (
                ["选项1", "选项2", "选项3"],
                [
                    {"label": "选项1", "value": "选项1"},
                    {"label": "选项2", "value": "选项2"},
                    {"label": "选项3", "value": "选项3"},
                ],
            ),
            (
                [{"label": "选项1", "value": "option1"}, "选项2"],
                [{"label": "选项1", "value": "option1"}, {"label": "选项2", "value": "选项2"}],
            ),
        ],
    )
    def test_options_normalized(self, raw, expected):
        """验证对象列表、字符串列表及混合列表都归一化为 label/value 选项结构。"""
        assert normalize_options(raw) == expected

    def test_invalid_options(self):
        """验证缺少有效文本的选项被丢弃，仅有 label 的选项回填为 value。"""
        raw = [{"label": "只有label"}, {}, "  "]
        result = normalize_options(raw)
        assert len(result) == 1  # 只有有效的选项
        assert result[0] == {"label": "只有label", "value": "只有label"}

    def test_value_only(self):
        """验证仅有 value 的选项使用 value 作为 label。"""
        raw = [{"value": "only_value"}]
        result = normalize_options(raw)
        assert len(result) == 1
        assert result[0] == {"label": "only_value", "value": "only_value"}

    def test_wrapper_item_dict(self):
        """验证 options 包装在 item 字段中时仍能展开并保留描述。"""
        raw = {
            "item": [
                {"label": "选项1 (Recommended)", "value": "v1", "description": "描述1"},
                {"label": "选项2", "value": "v2", "description": "描述2"},
            ]
        }
        result = normalize_options(raw)
        assert len(result) == 2
        assert result[0] == {"label": "选项1 (Recommended)", "value": "v1", "description": "描述1"}
        assert result[1] == {"label": "选项2", "value": "v2", "description": "描述2"}

    def test_string_bool_questions_normalization(self):
        """验证问题中的字符串布尔值被转换为布尔类型，并归一化 item 包装选项。"""
        info = {
            "questions": [
                {
                    "question": "本次调研分析的最终落点是什么？",
                    "options": {
                        "item": [
                            {"label": "建议", "value": "strategy", "description": "战略描述"},
                        ]
                    },
                    "multi_select": "false",
                    "allow_other": "false",
                    "question_id": "final_deliverable",
                }
            ]
        }
        result = _build_ask_user_question_payload(info, "thread-123")
        assert len(result["questions"]) == 1
        q = result["questions"][0]
        assert q["question_id"] == "final_deliverable"
        assert q["multi_select"] is False
        assert q["allow_other"] is False
        assert q["options"] == [{"label": "建议", "value": "strategy", "description": "战略描述"}]


class TestBuildAskUserQuestionPayload:
    """测试 _build_ask_user_question_payload 函数"""

    def test_basic_questions(self):
        """验证基础问题载荷保留问题文本与选项，并设置默认 interrupt 来源与线程 ID。"""
        info = {
            "questions": [
                {
                    "question": "请确认是否继续？",
                    "options": [
                        {"label": "确认", "value": "yes"},
                        {"label": "取消", "value": "no"},
                    ],
                }
            ],
        }
        result = _build_ask_user_question_payload(info, "thread-123")

        assert len(result["questions"]) == 1
        assert result["questions"][0]["question"] == "请确认是否继续？"
        assert len(result["questions"][0]["options"]) == 2
        assert result["questions"][0]["options"][0] == {"label": "确认", "value": "yes"}
        assert result["questions"][0]["options"][1] == {"label": "取消", "value": "no"}
        assert result["source"] == "interrupt"
        assert result["thread_id"] == "thread-123"

    def test_questions_with_source(self):
        """验证显式 source 覆盖默认来源，字符串选项被归一化。"""
        info = {
            "questions": [{"question": "选择一个选项", "options": ["A", "B", "C"]}],
            "source": "ask_user_question",
        }
        result = _build_ask_user_question_payload(info, "thread-456")

        assert result["source"] == "ask_user_question"
        assert len(result["questions"][0]["options"]) == 3

    @pytest.mark.parametrize(
        ("extra", "expected"),
        [
            ({"multi_select": True}, {"multi_select": True}),
            ({"allow_other": False}, {"allow_other": False}),
            ({"operation": "删除文件"}, {"operation": "删除文件"}),
        ],
    )
    def test_single_field_pass_through(self, extra, expected):
        """验证 multi_select、allow_other、operation 等附加字段原样透传到问题对象。"""
        info = {
            "questions": [
                {
                    "question": "请确认？",
                    "options": ["A", "B"],
                    **extra,
                }
            ]
        }
        result = _build_ask_user_question_payload(info, "thread-param")

        for key, value in expected.items():
            assert result["questions"][0][key] == value

    def test_default_question_when_questions_missing(self):
        """验证缺少 questions 时生成默认问题与空选项，来源仍为 interrupt。"""
        info = {}
        result = _build_ask_user_question_payload(info, "thread-no-opt")

        assert len(result["questions"]) == 1
        assert result["questions"][0]["question"] == "请选择一个选项"
        assert result["questions"][0]["options"] == []
        assert result["source"] == "interrupt"

    def test_question_id_generation(self):
        """测试 question_id 自动生成"""
        info = {"questions": [{"question": "测试？"}]}
        result = _build_ask_user_question_payload(info, "thread-id")

        assert len(result["questions"][0]["question_id"]) > 0


class TestNormalizeInterruptQuestions:
    """测试 _normalize_interrupt_questions 函数"""

    def test_empty_input(self):
        """验证 None 与空列表输入返回空问题列表。"""
        assert _normalize_interrupt_questions(None) == []
        assert _normalize_interrupt_questions([]) == []

    def test_normalize_basic_question(self):
        """验证基础问题归一化补齐选项结构及 multi_select/allow_other 默认值。"""
        raw = [{"question": "Q1", "options": ["A", "B"]}]
        result = _normalize_interrupt_questions(raw)

        assert len(result) == 1
        assert result[0]["question"] == "Q1"
        assert result[0]["options"][0] == {"label": "A", "value": "A"}
        assert result[0]["multi_select"] is False
        assert result[0]["allow_other"] is True

    def test_invalid_question_filtered(self):
        """验证空白问题与非字典项被过滤，仅保留有效问题。"""
        raw = [{"question": "  "}, "Q2", {"question": "有效问题"}]
        result = _normalize_interrupt_questions(raw)

        assert len(result) == 1
        assert result[0]["question"] == "有效问题"


@pytest.mark.asyncio
async def test_stream_agent_resume_init_does_not_render_resume_input():
    """验证恢复流首个 init chunk 不包含或渲染 resume_input 内容。"""
    stream = stream_agent_resume(
        thread_id="thread-1",
        resume_input={"language": "python"},
        meta={"request_id": "req-1"},
        current_user=SimpleNamespace(uid="user-1"),
        db=object(),
    )

    first_chunk = json.loads((await stream.__anext__()).decode("utf-8"))
    await stream.aclose()

    assert first_chunk["status"] == "init"
    assert "msg" not in first_chunk
    assert "Resume with input" not in json.dumps(first_chunk, ensure_ascii=False)


@pytest.mark.asyncio
async def test_stream_agent_resume_commits_before_stream_and_routes_subagent_chunks(monkeypatch):
    """验证恢复流在开始执行前提交会话、将子智能体命名空间消息路由为 loading 事件，并在输出持久化失败时以 error 终态结束。"""
    db = _FakeSession()
    lifecycle: list[str] = []

    class FakeContext:
        """支持字段更新与 model_dump 的上下文替身。"""
        def __init__(self):
            """初始化线程与用户标识字段。"""
            self.thread_id = None
            self.uid = None

        def update(self, values):
            """按字典字段更新上下文属性。"""
            for key, value in values.items():
                setattr(self, key, value)

        def model_dump(self):
            """导出线程与用户标识字典。"""
            return {"thread_id": self.thread_id, "uid": self.uid}

    class FakeAgent:
        """模拟恢复流的智能体替身，触发 prepared 回调并产出子智能体消息与 checkpoint。"""
        context_schema = FakeContext

        async def stream_resume_with_state(self, resume_command, input_context=None, **kwargs):
            """在首次产出前调用 on_prepared 并校验提交顺序，然后产出带子线程信息的消息与 checkpoint。"""
            await kwargs.pop("on_prepared")()
            assert db.commit_count == 1
            assert lifecycle[-1] == "prepared"
            lifecycle.append("streaming")
            yield (
                "messages",
                (
                    {"content": "child token", "id": "msg-child"},
                    {"namespace": ["task:1"], "thread_id": "child-thread"},
                ),
            )
            yield "checkpoint", SimpleNamespace(values={})

        async def get_graph(self, context=None):
            """返回提供空 checkpoint 状态的假图。"""
            class FakeGraph:
                """仅实现 aget_state 的假图替身。"""
                async def aget_state(self, _config):
                    """返回空的 checkpoint 状态值。"""
                    return SimpleNamespace(values={})

            return FakeGraph()

    async def fake_resolve_agent_runtime(**_kwargs):
        """替换运行时解析，返回测试智能体、会话与空配置。"""
        return (
            SimpleNamespace(slug="main-agent", backend_id="ChatbotAgent"),
            FakeAgent(),
            {},
            SimpleNamespace(
                id=1,
                uid="user-1",
                status="active",
                project_id="11111111-1111-4111-8111-111111111111",
                extra_metadata={"attachments": []},
            ),
        )

    async def fake_save_messages_from_langgraph_state(**_kwargs):
        """空实现，替代最终状态消息持久化。"""
        return None

    async def fake_check_and_handle_interrupts(*_args, **_kwargs):
        """空异步生成器，模拟无中断需要处理。"""
        if False:
            yield None

    async def fake_build_agent_input_context(*_args, **_kwargs):
        """返回包含测试线程与用户标识的输入上下文。"""
        return {"thread_id": "parent-thread", "uid": "user-1"}

    monkeypatch.setattr(svc, "_resolve_agent_runtime", fake_resolve_agent_runtime)
    monkeypatch.setattr(svc, "resolve_conversation_workdir_path", _resolve_test_workdir)
    monkeypatch.setattr(svc, "build_agent_input_context", fake_build_agent_input_context)
    monkeypatch.setattr(
        svc,
        "_build_langfuse_run_context",
        lambda **_kwargs: SimpleNamespace(callbacks=[], metadata={}, tags=[], trace_id=None),
    )
    monkeypatch.setattr(svc, "check_and_handle_interrupts", fake_check_and_handle_interrupts)
    monkeypatch.setattr(svc, "save_messages_from_langgraph_state", fake_save_messages_from_langgraph_state)

    class FakeConversationRepository:
        """返回预置会话与空附件列表的会话仓库替身。"""
        def __init__(self, _db):
            """接收并忽略数据库会话。"""
            pass

        async def get_conversation_by_thread_id(self, _thread_id):
            """返回用例预置的活动会话。"""
            return SimpleNamespace(
                id=1,
                uid="user-1",
                status="active",
                project_id="11111111-1111-4111-8111-111111111111",
                extra_metadata={"attachments": []},
            )

        async def get_attachments(self, _conversation_id):
            """返回空附件列表。"""
            return []

    monkeypatch.setattr(svc, "ConversationRepository", FakeConversationRepository)

    class UnexpectedSandboxBackend:
        """禁止构造的沙盒后端替身，验证恢复流不会预创建沙盒。"""
        def __init__(self, **_kwargs):
            """触发构造即抛出断言失败。"""
            raise AssertionError("Resume 流不应在执行前构造 Sandbox Backend")

        def ensure_available(self):
            """若被调用则断言失败。"""
            raise AssertionError("Resume 流不应预创建 Sandbox")

    monkeypatch.setattr(svc, "ProvisionerSandboxBackend", UnexpectedSandboxBackend, raising=False)
    monkeypatch.setattr(
        svc,
        "get_user_skills_root_dir",
        lambda _uid: (_ for _ in ()).throw(AssertionError("Resume 流不应物化 Skill 投影根")),
        raising=False,
    )
    monkeypatch.setattr(svc, "flush_langfuse", lambda: None)

    async def on_prepared() -> None:
        """在恢复流 prepared 回调中断言只提交一次并记录阶段。"""
        assert db.commit_count == 1
        lifecycle.append("prepared")

    stream = stream_agent_resume(
        thread_id="parent-thread",
        resume_input={"ok": True},
        meta={"request_id": "req-1"},
        current_user=SimpleNamespace(uid="user-1"),
        db=db,
        on_prepared=on_prepared,
    )

    chunks = []
    loading = None
    async for raw in stream:
        chunk = json.loads(raw.decode("utf-8"))
        chunks.append(chunk)
        if chunk.get("status") == "loading":
            loading = chunk
        if chunk.get("status") == "finished":
            break
    await stream.aclose()

    assert loading is not None
    assert loading["thread_id"] == "child-thread"
    assert loading["response"] == "child token"
    assert loading["stream_event"]["thread_id"] == "child-thread"
    finished = chunks[-1]
    assert finished["status"] == "finished"
    assert finished["meta"]["agent_slug"] == "main-agent"
    assert "agent_id" not in finished["meta"]
    assert lifecycle == ["prepared", "streaming"]

    async def fail_output_persistence(**_kwargs):
        """模拟输出绑定被拒绝并抛出异常。"""
        raise ValueError("output binding rejected")

    db.commit_count = 0
    monkeypatch.setattr(svc, "save_messages_from_langgraph_state", fail_output_persistence)
    failing_chunks = []
    async for raw in stream_agent_resume(
        thread_id="parent-thread",
        resume_input={"ok": True},
        meta={
            "run_id": "resume-output-error",
            "request_id": "resume-request-error",
            "worker_id": "resume-worker:attempt-1",
        },
        current_user=SimpleNamespace(uid="user-1"),
        db=db,
        on_prepared=on_prepared,
    ):
        failing_chunks.append(json.loads(raw.decode("utf-8")))

    assert failing_chunks[-1]["status"] == "error"
    assert failing_chunks[-1]["error_type"] == "output_persistence_error"
    assert all(chunk.get("status") not in {"finished", "warning"} for chunk in failing_chunks)
