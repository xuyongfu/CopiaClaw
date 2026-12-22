"""聊天附件上下文注入单元测试：覆盖仅向模型消息追加附件块、保留多模态内容块及忽略无路径记录。"""
from langchain.messages import HumanMessage

from copiaclaw.services.chat_service import _with_attachment_context


def test_attachment_context_is_added_only_to_model_message():
    """验证附件上下文只注入模型侧新消息，不修改原始 HumanMessage 内容。"""
    original = HumanMessage(content="请总结附件")

    model_message = _with_attachment_context(
        original,
        [
            {
                "file_name": "report.pdf",
                "path": "/home/gem/user-data/projects/project-1/uploads/report.pdf",
            }
        ],
    )

    assert original.content == "请总结附件"
    assert model_message.content.startswith("请总结附件\n\n<attachment_context>")
    assert "report.pdf" in model_message.content
    assert model_message.type == "human"


def test_attachment_context_preserves_multimodal_content_blocks():
    """验证多模态内容块保持原有块序列，并在末尾文本块追加附件上下文。"""
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}}
    original = HumanMessage(content=[{"type": "text", "text": "比较图片"}, image])

    model_message = _with_attachment_context(
        original,
        [{"file_name": "notes.md", "path": "/home/gem/user-data/projects/project-1/uploads/notes.md"}],
    )

    assert model_message.content[:2] == original.content
    assert model_message.content[-1]["type"] == "text"
    assert "<attachment_context>" in model_message.content[-1]["text"]


def test_attachment_context_ignores_records_without_paths():
    """验证缺少 path 的附件记录不触发上下文注入并返回原消息对象。"""
    original = HumanMessage(content="继续")

    assert _with_attachment_context(original, [{"file_name": "missing"}]) is original
