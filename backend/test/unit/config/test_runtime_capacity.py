"""覆盖 get_int_env 对正整数环境变量的解析、缺省边界与非法值拒绝契约。"""
import pytest

from copiaclaw.config import get_int_env


def test_get_int_env_reads_configured_value(monkeypatch):
    """已配置的正整数环境变量覆盖默认值并返回 int。"""
    monkeypatch.setenv("CAPACITY_VALUE", "50")

    assert get_int_env("CAPACITY_VALUE", 10) == 50


@pytest.mark.parametrize("value", ["", "abc", "0", "-1"])
def test_get_int_env_rejects_invalid_or_non_positive_value(monkeypatch, value):
    """空串、非数字或非正数值抛出包含变量名的 RuntimeError。"""
    monkeypatch.setenv("CAPACITY_VALUE", value)

    with pytest.raises(RuntimeError, match="CAPACITY_VALUE"):
        get_int_env("CAPACITY_VALUE", 10)


def test_get_int_env_accepts_zero_when_boundary_allows_it(monkeypatch):
    """显式 minimum=0 时接受 0 值。"""
    monkeypatch.setenv("CAPACITY_VALUE", "0")

    assert get_int_env("CAPACITY_VALUE", 10, minimum=0) == 0
