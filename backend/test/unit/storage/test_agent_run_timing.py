"""覆盖 AgentRun 时间点投影契约：阶段时延计算、缺失或非法区间保持未知，以及 Run 序列化复用统一 timing 投影。"""
from datetime import datetime, timedelta

from copiaclaw.storage.postgres.models_business import AgentRun, build_agent_run_timing


def test_agent_run_timing_derives_stage_latencies_from_authoritative_timestamps():
    """验证 build_agent_run_timing 从权威时间点输出 ISO 时间与各阶段毫秒时延。"""
    created_at = datetime(2026, 9, 4, 8, 0, 0)
    timing = build_agent_run_timing(
        created_at=created_at,
        started_at=created_at + timedelta(milliseconds=200),
        prepared_at=created_at + timedelta(milliseconds=1000),
        first_output_at=created_at + timedelta(milliseconds=7500),
        finished_at=created_at + timedelta(milliseconds=43670),
        first_model_request_at=created_at + timedelta(milliseconds=1500),
    )

    assert timing == {
        "created_at": "2026-09-04T08:00:00Z",
        "started_at": "2026-09-04T08:00:00.200000Z",
        "prepared_at": "2026-09-04T08:00:01Z",
        "first_model_request_at": "2026-09-04T08:00:01.500000Z",
        "first_output_at": "2026-09-04T08:00:07.500000Z",
        "finished_at": "2026-09-04T08:00:43.670000Z",
        "dispatch_latency_ms": 200,
        "preparation_latency_ms": 800,
        "first_model_request_latency_ms": 1500,
        "model_first_output_latency_ms": 6500,
        "first_output_latency_ms": 7500,
        "total_latency_ms": 43670,
    }


def test_agent_run_timing_keeps_missing_and_invalid_intervals_unknown():
    """验证缺失时间点或倒序区间对应时延为 None，不伪造数值。"""
    created_at = datetime(2026, 9, 4, 8, 0, 1)
    timing = build_agent_run_timing(
        created_at=created_at,
        started_at=created_at - timedelta(seconds=1),
        prepared_at=None,
        first_output_at=created_at + timedelta(seconds=1),
        finished_at=None,
    )

    assert timing["dispatch_latency_ms"] is None
    assert timing["preparation_latency_ms"] is None
    assert timing["model_first_output_latency_ms"] is None
    assert timing["first_output_latency_ms"] == 1000
    assert timing["first_model_request_latency_ms"] is None
    assert timing["total_latency_ms"] is None


def test_agent_run_dict_uses_the_shared_timing_projection():
    """验证 AgentRun.to_dict 输出规范时间字段并复用同一 timing 投影。"""
    created_at = datetime(2026, 9, 4, 8, 0, 0)
    run = AgentRun(
        id="run-1",
        conversation_thread_id="thread-1",
        runtime_scope_id="thread-1",
        agent_slug="main",
        uid="user-1",
        request_id="request-1",
        input_payload={},
        created_at=created_at,
        started_at=created_at + timedelta(seconds=1),
        prepared_at=created_at + timedelta(seconds=2),
        first_output_at=created_at + timedelta(seconds=4),
        finished_at=created_at + timedelta(seconds=8),
        first_model_request_at=created_at + timedelta(seconds=3),
    )

    payload = run.to_dict()

    assert payload["prepared_at"] == "2026-09-04T08:00:02Z"
    assert payload["first_model_request_at"] == "2026-09-04T08:00:03Z"
    assert payload["first_output_at"] == "2026-09-04T08:00:04Z"
    assert payload["timing"]["preparation_latency_ms"] == 1000
    assert payload["timing"]["first_model_request_latency_ms"] == 3000
    assert payload["timing"]["first_output_latency_ms"] == 4000
