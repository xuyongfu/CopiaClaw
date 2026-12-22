"""Agent 压测脚本的纯逻辑与协议负向测试。"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import httpx

from test.performance.__main__ import build_parser
from test.performance.load import (
    AgentLoadClient,
    LoadTestError,
    LocalResourceSampler,
    TaskResult,
    ToolEvidence,
    _parse_memory_mb,
    contains_model_output,
    evaluate_result,
    first_model_request_latency_ms,
    iter_sse,
    observe_tool_evidence,
    parse_concurrency,
    record_run_timing,
    summarize,
    write_results,
)


async def _lines(*items: str):
    """把字面量片段包装为异步行迭代器，供 SSE 解析测试使用。"""
    for item in items:
        yield item


class AgentLoadTestScriptTest(unittest.IsolatedAsyncioTestCase):
    """验证脚本不会把错误协议或缺失工具执行误报为成功。"""

    async def test_iter_sse_parses_json_and_ignores_heartbeat(self) -> None:
        """SSE 解析忽略心跳与空行，合并多行 data 并保留事件名与事件 ID。"""
        events = [
            event
            async for event in iter_sse(
                _lines(
                    ": heartbeat",
                    "",
                    "id: 1-0",
                    "event: run_created",
                    'data: {"request_id":"request-1",',
                    'data: "run_id":"run-1"}',
                    "",
                )
            )
        ]

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].name, "run_created")
        self.assertEqual(events[0].event_id, "1-0")
        self.assertEqual(events[0].data["run_id"], "run-1")

    async def test_iter_sse_rejects_non_json_data(self) -> None:
        """SSE 的 data 不是合法 JSON 时抛出 LoadTestError。"""
        with self.assertRaises(LoadTestError):
            async for _ in iter_sse(_lines("event: end", "data: not-json", "")):
                pass

    async def test_request_sse_returns_its_run_created_id(self) -> None:
        """从请求事件流中提取 run_created 里属于当前 Request 的 Run ID。"""
        async def handler(request: httpx.Request) -> httpx.Response:
            """模拟包含 queued 与 run_created 事件的 SSE 响应。"""
            self.assertEqual(request.url.path, "/api/agent/requests/request-1/events")
            return httpx.Response(
                200,
                text=(
                    'event: queued\ndata: {"request_id":"request-1","position":1}\n\n'
                    'event: run_created\ndata: {"request_id":"request-1","run_id":"run-1"}\n\n'
                ),
            )

        async with httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
            load_client = AgentLoadClient(client, {}, 10)
            run_id = await load_client.wait_for_run_id(
                "request-1",
                "/api/agent/requests/request-1/events",
            )

        self.assertEqual(run_id, "run-1")

    async def test_request_sse_rejects_neighbor_request(self) -> None:
        """事件流中的 run_created 属于相邻 Request 时拒绝采用。"""
        async def handler(_: httpx.Request) -> httpx.Response:
            """返回相邻 Request 的 run_created 事件以触发归属校验。"""
            return httpx.Response(
                200,
                text='event: run_created\ndata: {"request_id":"request-2","run_id":"run-2"}\n\n',
            )

        async with httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
            load_client = AgentLoadClient(client, {}, 10)
            with self.assertRaises(LoadTestError):
                await load_client.wait_for_run_id(
                    "request-1",
                    "/api/agent/requests/request-1/events",
                )

    def test_sandbox_result_requires_execute_completion_marker(self) -> None:
        """输出标记正确但缺少工具完成证据时，沙盒结果不算成功。"""
        payload = {
            "status": "completed",
            "request_id": "request-1",
            "agent_run_id": "run-1",
            "output": "LOAD_TEST_OK",
        }

        success, error, _ = evaluate_result(
            scenario="sandbox",
            payload=payload,
            request_id="request-1",
            run_id="run-1",
            evidence=ToolEvidence(execute_started=True, execute_finished=True, output_marker_seen=False),
        )

        self.assertFalse(success)
        self.assertIn("LOAD_TEST_TOOL_OK", error or "")

    def test_compact_tool_message_proves_execute_completion(self) -> None:
        """紧凑工具消息中的完成标记证明执行完成并记录输出证据。"""
        evidence = ToolEvidence(execute_started=True)

        observe_tool_evidence(
            {"payload": {"chunk": {"msg": {"type": "tool", "content": "LOAD_TEST_TOOL_OK\n"}}}},
            evidence,
        )

        self.assertTrue(evidence.execute_finished)
        self.assertTrue(evidence.output_marker_seen)

    def test_first_model_output_accepts_text_and_tool_call_delta(self) -> None:
        """文本增量与工具调用参数增量都算作首次模型输出。"""
        self.assertTrue(
            contains_model_output(
                {"payload": {"items": [{"stream_event": {"type": "message_delta", "content": "你"}}]}}
            )
        )
        self.assertTrue(
            contains_model_output(
                {
                    "payload": {
                        "items": [
                            {
                                "stream_event": {
                                    "type": "tool_call_delta",
                                    "args_delta": "{",
                                }
                            }
                        ]
                    }
                }
            )
        )

    def test_metadata_does_not_count_as_first_model_output(self) -> None:
        """仅含运行元数据的块不算首次模型输出。"""
        self.assertFalse(
            contains_model_output(
                {
                    "run_id": "run-1",
                    "payload": {"run_type": "chat", "source": "agent_load_test"},
                }
            )
        )

    def test_first_model_request_latency_uses_result_timing(self) -> None:
        """按客户端提交时间与结果回调时间戳计算首次模型请求延迟。"""
        started_at = datetime.fromisoformat("2026-09-05T10:00:00+00:00")
        self.assertEqual(
            first_model_request_latency_ms(
                started_at,
                {"timing": {"first_model_request_at": "2026-09-05T10:00:01.250000Z"}},
            ),
            1250.0,
        )

    def test_first_model_request_latency_is_unknown_without_callback_timestamp(
        self,
    ) -> None:
        """缺少回调时间戳时首次模型请求延迟保持未知。"""
        started_at = datetime.fromisoformat("2026-09-05T10:00:00+00:00")
        self.assertIsNone(first_model_request_latency_ms(started_at, {"timing": {}}))

    def test_run_creation_timing_is_distinct_from_client_submit(self) -> None:
        """区分 Run 创建到首模型请求与服务端自报延迟，并统计缺失样本。"""
        started_at = datetime.fromisoformat("2026-09-05T10:00:00+00:00")
        timing = {
            "created_at": "2026-09-05T10:00:00.250000Z",
            "first_model_request_at": "2026-09-05T10:00:01.250000Z",
            "first_model_request_latency_ms": 1000.0,
        }
        result = TaskResult(level=10, task_index=1, request_id="timing-test")
        record_run_timing(result, started_at, {"timing": timing})
        self.assertEqual(result.first_model_request_ms, 1250.0)
        self.assertEqual(result.created_to_first_model_request_ms, 1000.0)
        self.assertEqual(result.run_timing, timing)
        missing = TaskResult(level=10, task_index=2, request_id="missing-timing")
        record_run_timing(missing, started_at, {"timing": {}})
        summary = summarize([result, missing])[0]
        self.assertEqual(summary["created_to_first_model_request_p95_ms"], 1000.0)
        self.assertEqual(summary["missing_model_request_timing"], 1)

    def test_sandbox_result_accepts_same_run_with_tool_evidence(self) -> None:
        """同一 Request/Run 且具备工具完成证据时判定沙盒成功并返回输出长度。"""
        success, error, output_chars = evaluate_result(
            scenario="sandbox",
            payload={
                "status": "completed",
                "request_id": "request-1",
                "agent_run_id": "run-1",
                "output": "LOAD_TEST_OK",
            },
            request_id="request-1",
            run_id="run-1",
            evidence=ToolEvidence(execute_started=True, execute_finished=True, output_marker_seen=True),
        )

        self.assertTrue(success)
        self.assertIsNone(error)
        self.assertEqual(output_chars, len("LOAD_TEST_OK"))

    def test_result_rejects_neighbor_run(self) -> None:
        """结果绑定相邻 Run 时拒绝判定成功并报告 agent_run_id。"""
        success, error, _ = evaluate_result(
            scenario="sandbox",
            payload={
                "status": "completed",
                "request_id": "request-1",
                "agent_run_id": "run-neighbor",
                "output": "LOAD_TEST_OK",
            },
            request_id="request-1",
            run_id="run-1",
            evidence=ToolEvidence(execute_started=True, execute_finished=True, output_marker_seen=True),
        )

        self.assertFalse(success)
        self.assertIn("agent_run_id", error or "")

    def test_parse_concurrency_rejects_out_of_range_value(self) -> None:
        """并发阶梯解析拒绝超出 1 到 500 范围的值。"""
        with self.assertRaises(argparse.ArgumentTypeError):
            parse_concurrency("1,501")

    def test_exited_container_memory_is_skipped(self) -> None:
        """Docker 已退出容器的内存占位符显示为未知，正常单位换算为 MiB。"""
        self.assertIsNone(_parse_memory_mb("--"))
        self.assertAlmostEqual(_parse_memory_mb("1 GiB") or 0, 1024)

    def test_resource_sampler_uses_distinct_sandbox_prefixes(self) -> None:
        """资源采样分别按容器与网络前缀过滤并只统计所属沙盒资源。"""
        commands = []

        def fake_run(command, *, allow_partial=False):
            """记录本地命令并按查询类型返回模拟的容器或网络列表。"""
            del allow_partial
            commands.append(command)
            if command[1:3] == ["network", "ls"]:
                return "network-prefix-one\nother-network\n"
            return "container-id\tcontainer-prefix-one\n"

        sampler = LocalResourceSampler(
            "project-one",
            "container-prefix",
            "network-prefix",
        )
        with patch("test.performance.load._run_local_command", side_effect=fake_run):
            self.assertEqual(sampler._sandbox_containers(), ["container-id"])
            self.assertEqual(sampler._sandbox_network_count(), 1)

        self.assertEqual(commands[0][3], "name=container-prefix")
        self.assertEqual(commands[1][4], "name=network-prefix")

    def test_parser_reads_distinct_sandbox_prefix_environment(self) -> None:
        """命令行参数从独立环境变量读取沙盒容器与网络前缀。"""
        with patch.dict(
            os.environ,
            {
                "SANDBOX_DOCKER_SANDBOX_PREFIX": "container-prefix",
                "SANDBOX_DOCKER_NETWORK_PREFIX": "network-prefix",
            },
        ):
            args = build_parser().parse_args(["load"])

        self.assertEqual(args.sandbox_container_prefix, "container-prefix")
        self.assertEqual(args.sandbox_network_prefix, "network-prefix")

    def test_summarize_uses_nearest_rank_and_counts_failures(self) -> None:
        """汇总按并发阶梯使用最近秩分位数，并统计成功失败数量与比率。"""
        summary = summarize(
            [
                TaskResult(level=2, task_index=1, request_id="a", success=True, total_ms=100),
                TaskResult(level=2, task_index=2, request_id="b", success=False, total_ms=300),
            ]
        )[0]

        self.assertEqual(summary["succeeded"], 1)
        self.assertEqual(summary["failed"], 1)
        self.assertEqual(summary["success_rate"], 0.5)
        self.assertEqual(summary["total_p50_ms"], 100)
        self.assertEqual(summary["total_p95_ms"], 300)
        self.assertIn("request_queue_p95_ms", summary)
        self.assertIn("first_run_event_p95_ms", summary)
        self.assertIn("first_token_p95_ms", summary)

    def test_write_results_omits_credentials_and_full_output(self) -> None:
        """结果落盘不含凭据与完整模型输出，同时生成资源采样文件。"""
        result = TaskResult(
            level=1,
            task_index=1,
            request_id="request-1",
            run_id="run-1",
            success=True,
            output_chars=1234,
        )
        with tempfile.TemporaryDirectory() as tempdir:
            json_path, csv_path, resources_path = write_results(
                output_dir=Path(tempdir),
                config={"scenario": "chat", "base_url": "http://test"},
                results=[result],
                summaries=summarize([result]),
            )
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            csv_text = csv_path.read_text(encoding="utf-8")
            resources_text = resources_path.read_text(encoding="utf-8")

        self.assertNotIn("output", payload["requests"][0])
        self.assertNotIn("authorization", json.dumps(payload).lower())
        self.assertNotIn("authorization", csv_text.lower())
        self.assertIn("host_available_memory_mb", resources_text)
