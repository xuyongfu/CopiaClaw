"""覆盖 Neo4j 存储工具：标签合法性校验与共享连接关闭行为。"""
import pytest

from copiaclaw.storage.neo4j import (
    close_shared_neo4j_connection,
    safe_neo4j_label,
)
from copiaclaw.storage.neo4j import manager as neo4j_manager


@pytest.mark.parametrize("label", ["kb_test", "MilvusKB", "_internal_1"])
def test_safe_neo4j_label_accepts_valid_labels(label):
    """验证合法标识符标签原样通过。"""
    assert safe_neo4j_label(label) == label


@pytest.mark.parametrize("label", ["", "1invalid", "has-dash", "has space", "中文"])
def test_safe_neo4j_label_rejects_invalid_labels(label):
    """验证空值、数字开头、连字符、空格及非 ASCII 标签被拒绝。"""
    with pytest.raises(ValueError, match="非法 Neo4j 标签"):
        safe_neo4j_label(label)


def test_close_shared_neo4j_connection_closes_existing_manager(monkeypatch):
    """验证存在共享连接时调用 close_shared_neo4j_connection 会关闭该连接。"""
    class FakeConnection:
        """带关闭标记的 Neo4j 共享连接桩。"""
        def __init__(self):
            """初始化未关闭状态。"""
            self.closed = False

        def close(self):
            """标记连接已关闭。"""
            self.closed = True

    connection = FakeConnection()
    monkeypatch.setattr(neo4j_manager, "_shared_neo4j_connection", connection)

    close_shared_neo4j_connection()

    assert connection.closed is True
