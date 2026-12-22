"""聊天服务模型覆盖单元测试：覆盖 request meta 中 model_spec 对默认模型的覆盖与缺失时的无操作行为。"""
from __future__ import annotations

from copiaclaw.services import chat_service as svc


def test_apply_model_override_sets_model_from_meta():
    """验证 meta 含 model_spec 时覆盖 input_context 的 model。"""
    input_context = {"model": "agent-default"}
    svc._apply_model_override(input_context, {"model_spec": "user-pick"})
    assert input_context["model"] == "user-pick"


def test_apply_model_override_noop_without_model_spec():
    """验证缺少 model_spec 或 meta 为 None 时保持原模型不变。"""
    input_context = {"model": "agent-default"}
    svc._apply_model_override(input_context, {"request_id": "r1"})
    svc._apply_model_override(input_context, None)
    assert input_context["model"] == "agent-default"
