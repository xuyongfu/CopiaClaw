"""测试语义分块对标题推断、空标题上下文保留与截断标题流的处理契约。"""
from types import SimpleNamespace

from copiaclaw.knowledge.chunking.ragflow_like.parsers import semantic
from copiaclaw.knowledge.chunking.ragflow_like.utils.md_parser_utils import infer_heading_level


def test_heading_inference():
    """验证标题层级推断对编号、中文序号与普通文本的层级判定。"""
    assert infer_heading_level("1. 简介") == 1
    assert infer_heading_level("1.1 详细设计") == 2
    assert infer_heading_level("1.2.3 核心逻辑") == 3
    assert infer_heading_level("一、 背景") == 1
    assert infer_heading_level("普通文本") == 1


def test_empty_heading_preserves_current_title_context():
    """验证空标题不会重置当前标题上下文，前后内容保持同一分块并保留父子标题前缀。"""
    markdown_content = """
## Parent Section

### Child Section

Content before empty heading.

###

Content after empty heading.
"""

    chunks = semantic.chunk_markdown(
        markdown_content,
        parser_config={"chunk_token_num": 512},
        embed_fn=lambda texts: texts,
    )

    assert len(chunks) == 1
    assert chunks[0].splitlines()[0] == "### Parent Section|Child Section"
    assert "Content before empty heading." in chunks[0]
    assert "Content after empty heading." in chunks[0]


def test_truncated_heading_token_stream_is_ignored(monkeypatch):
    """验证仅含 heading_open 的截断标题标记流被忽略并返回空分块。"""
    markdown_parser = semantic.MarkdownIt("commonmark")
    monkeypatch.setattr(markdown_parser, "parse", lambda _: [SimpleNamespace(type="heading_open")])
    monkeypatch.setattr(semantic, "MarkdownIt", lambda _: markdown_parser)

    assert semantic.chunk_markdown("#", embed_fn=lambda texts: texts) == []
