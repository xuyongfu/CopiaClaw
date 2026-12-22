"""测试内置 ask_user_question 工具的格式契约。"""

import json

import pytest

from copiaclaw.agents.toolkits.buildin import tools


def test_ask_user_question_interrupt_payload_and_result_format(monkeypatch):
    """验证 ask_user_question 通过 interrupt 提交带来源标记的问题载荷，并原样回传问题与答案。"""
    captured_payloads = []
    expected_answer = {"style": "simple"}
    questions = [
        {
            "question_id": "style",
            "question": "选择界面风格",
            "options": [
                {"label": "简洁 (Recommended)", "value": "simple"},
                {"label": "详细", "value": "detailed"},
            ],
            "multi_select": False,
            "allow_other": False,
        }
    ]

    def fake_interrupt(payload):
        """记录中断载荷并返回预设答案。"""
        captured_payloads.append(payload)
        return expected_answer

    monkeypatch.setattr(tools, "interrupt", fake_interrupt)

    result = tools.ask_user_question.func(questions=questions)

    assert captured_payloads == [{"questions": questions, "source": "ask_user_question"}]
    assert result == {"questions": questions, "answer": expected_answer}


def test_ask_user_question_accepts_json_string_questions(monkeypatch):
    """验证 JSON 字符串形式的问题被规范化为标准问题结构（补 question_id、选项对象与默认布尔值）后再中断。"""
    captured_payloads = []

    monkeypatch.setattr(tools, "interrupt", lambda payload: captured_payloads.append(payload) or {"q-1": "A"})

    result = tools.ask_user_question.func(
        questions=json.dumps(
            [
                {
                    "question": "选择一个选项",
                    "options": ["A", "B"],
                    "allow_other": False,
                }
            ],
            ensure_ascii=False,
        )
    )

    assert captured_payloads[0]["source"] == "ask_user_question"
    assert captured_payloads[0]["questions"] == [
        {
            "question_id": "q-1",
            "question": "选择一个选项",
            "options": [{"label": "A", "value": "A"}, {"label": "B", "value": "B"}],
            "multi_select": False,
            "allow_other": False,
        }
    ]
    assert result["answer"] == {"q-1": "A"}


def test_ask_user_question_rejects_empty_questions():
    """验证空问题列表被拒绝并抛出明确错误。"""
    with pytest.raises(ValueError, match="questions 至少需要包含一个有效问题"):
        tools.ask_user_question.func(questions=[])
