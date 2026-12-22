"""斜杠命令解析单元测试：覆盖普通文本忽略、支持命令与参数解析及格式错误拒绝。"""
from __future__ import annotations

import pytest

from copiaclaw.services.channel_command_service import parse_slash_command


def test_parse_plain_text_returns_none():
    """验证非斜杠开头的普通文本返回 None。"""
    assert parse_slash_command("hello /state") is None


def test_parse_supported_command_and_arguments():
    """验证支持的命令名解析、首尾空白容忍及引号参数提取。"""
    assert parse_slash_command(" /approve ").name == "approve"
    assert parse_slash_command("/state").name == "state"
    assert parse_slash_command('/approve "run-1"').args == ("run-1",)


def test_parse_malformed_command_raises():
    """验证未闭合引号的命令格式抛出带格式提示的 ValueError。"""
    with pytest.raises(ValueError, match="格式无效"):
        parse_slash_command('/approve "unterminated')
