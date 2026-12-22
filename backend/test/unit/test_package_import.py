"""验证导入 copiaclaw 顶层包时不会急切加载知识库子包。"""
import sys


def test_import_copiaclaw_does_not_eagerly_import_knowledge(monkeypatch):
    """验证导入包仅暴露版本 API，且 knowledge 模块未进入 sys.modules。"""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delitem(sys.modules, "copiaclaw", raising=False)
    monkeypatch.delitem(sys.modules, "copiaclaw.knowledge", raising=False)

    import copiaclaw

    assert copiaclaw.get_version() == copiaclaw.__version__
    assert "copiaclaw.knowledge" not in sys.modules
