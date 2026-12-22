"""从事件结构提取 thread_id 的工具测试。"""
from __future__ import annotations

from copiaclaw.utils.thread_utils import extract_thread_id


def test_extract_thread_id_reads_stable_event_paths():
    """从顶层及 configurable/metadata/stream_event/meta 一层稳定容器提取 thread_id，并去除首尾空白。"""
    assert extract_thread_id({"thread_id": " parent-thread "}) == "parent-thread"
    assert extract_thread_id({"configurable": {"thread_id": "child-thread"}}) == "child-thread"
    assert extract_thread_id({"metadata": {"thread_id": "meta-thread"}}) == "meta-thread"
    assert extract_thread_id({"stream_event": {"thread_id": "event-thread"}}) == "event-thread"
    assert extract_thread_id({"meta": {"thread_id": "run-thread"}}) == "run-thread"


def test_extract_thread_id_uses_fallback_for_missing_or_unstable_paths():
    """输入为空、thread_id 为空白或 thread_id 位于更深嵌套的非稳定路径时回退到 fallback。"""
    assert extract_thread_id(None, "fallback-thread") == "fallback-thread"
    assert extract_thread_id({"thread_id": " "}, "fallback-thread") == "fallback-thread"
    assert extract_thread_id({"data": {"metadata": {"thread_id": "nested-thread"}}}, "fallback-thread") == (
        "fallback-thread"
    )
    assert extract_thread_id({"metadata": {"configurable": {"thread_id": "nested-thread"}}}, "fallback-thread") == (
        "fallback-thread"
    )
