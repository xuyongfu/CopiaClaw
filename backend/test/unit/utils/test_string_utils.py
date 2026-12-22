"""UTF-8 字节预算截断工具 truncate_utf8 的单元测试。"""
import pytest

from copiaclaw.utils.string_utils import truncate_utf8

pytestmark = pytest.mark.unit


def test_truncate_utf8_preserves_multibyte_boundary_and_budget():
    """超预算文本按 UTF-8 字节截断并附加截断标记，不产生损坏的多字节字符且结果不超预算。"""
    result, truncated = truncate_utf8("记" * 20, 32)

    assert truncated is True
    assert result.endswith("\n[内容已截断]")
    assert len(result.encode("utf-8")) <= 32
    assert "�" not in result


def test_truncate_utf8_returns_empty_when_marker_exceeds_budget():
    """预算小于截断标记本身时返回空字符串并标记已截断。"""
    result, truncated = truncate_utf8("内容", 4)

    assert result == ""
    assert truncated is True


def test_truncate_utf8_keeps_content_within_budget_unchanged():
    """预算内的文本原样返回且不标记截断。"""
    result, truncated = truncate_utf8("完整内容", 32)

    assert result == "完整内容"
    assert truncated is False
