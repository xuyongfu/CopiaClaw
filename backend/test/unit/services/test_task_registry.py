"""Task Registry 单元测试：校验迁移遗留 failure hook 的版本回退边界。"""
import pytest

from copiaclaw.services.task_registry import get_failure_task_definition


def test_failure_hook_fallback_is_limited_to_migrated_legacy_version() -> None:
    """legacy v0 可回退到当前 failure 定义，其他不支持的版本必须显式抛出 ValueError。"""
    assert get_failure_task_definition("knowledge_parse", 0).version == 1

    with pytest.raises(ValueError, match="Unsupported handler version"):
        get_failure_task_definition("knowledge_parse", 2)
