"""覆盖基准评测题目生成：参数归一化、Prompt schema、chunk 采集、邻居检索与图增强扩展、并发流式产出及异常/取消收敛契约。"""
import asyncio
import os
from types import SimpleNamespace

import pytest

from conftest import FakeGenerationKnowledgeBase, NoQueryKnowledgeBase, TrackingLlm, make_chunk

os.environ.setdefault("OPENAI_API_KEY", "test-key")

from copiaclaw.knowledge.eval import benchmark_generation
from copiaclaw.knowledge.eval.benchmark_generation import (
    build_benchmark_generation_prompt,
    clamp_neighbors_count,
    collect_kb_chunks,
    iter_generated_benchmark_items,
    normalize_generation_concurrency_count,
    select_graph_enhanced_chunks,
    select_neighbor_chunks_by_kb_query,
)


class FakeLlm:
    """返回固定 JSON 题目并记录收到的 Prompt 的假 LLM。"""
    def __init__(self, gold_chunk_id="anchor_chunk"):
        """初始化 gold chunk id 与 Prompt 记录列表。"""
        self.gold_chunk_id = gold_chunk_id
        self.prompts = []

    async def call(self, prompt, stream):
        """记录 Prompt 并返回包含指定 gold_chunk_id 的 JSON 响应。"""
        self.prompts.append(prompt)
        return SimpleNamespace(
            content=('{"query":"问题","gold_answer":"答案","gold_chunk_ids":["' + self.gold_chunk_id + '"]}')
        )


class FakeGraphGenerationKnowledgeBase(FakeGenerationKnowledgeBase):
    """继承假知识库的空子类，用于把 aquery 替换为断言失败的场景。"""
    pass


@pytest.fixture(autouse=True)
def fake_chunk_repository(monkeypatch):
    """autouse fixture：把知识块仓储替换为按 kb_id 过滤的内存替身，并返回该替身类。"""
    class FakeChunkRepository:
        """按类属性 chunks 列表查询知识块的假仓储。"""
        chunks = [make_chunk("anchor_chunk")]

        async def list_by_kb_id(self, kb_id):
            """按 kb_id 返回内存中的知识块列表。"""
            return [chunk for chunk in self.chunks if chunk.kb_id == kb_id]

    monkeypatch.setattr(
        "copiaclaw.repositories.knowledge_chunk_repository.KnowledgeChunkRepository",
        FakeChunkRepository,
    )
    return FakeChunkRepository


def test_clamp_neighbors_count():
    """邻居数量被限制在 [0, 10] 区间。"""
    assert clamp_neighbors_count(-1) == 0
    assert clamp_neighbors_count(3) == 3
    assert clamp_neighbors_count(11) == 10


def test_normalize_generation_concurrency_count():
    """生成并发数缺省为 10，并夹逼到 [1, 20] 区间。"""
    assert normalize_generation_concurrency_count(None) == 10
    assert normalize_generation_concurrency_count("") == 10
    assert normalize_generation_concurrency_count(0) == 1
    assert normalize_generation_concurrency_count(-5) == 1
    assert normalize_generation_concurrency_count(10000) == 20


def test_build_benchmark_generation_prompt_contains_required_schema():
    """生成 Prompt 包含片段 ID 标记与要求的输出字段 schema。"""
    prompt = build_benchmark_generation_prompt([("chunk_1", "片段内容")])

    assert "片段ID=chunk_1" in prompt
    assert "query、gold_answer、gold_chunk_ids" in prompt


@pytest.mark.asyncio
async def test_collect_kb_chunks_filters_kb_id(fake_chunk_repository):
    """collect_kb_chunks 只保留目标 kb_id 的 chunk 并归一化输出字段。"""
    fake_chunk_repository.chunks = [
        make_chunk("file_a_chunk", content="内容"),
        make_chunk("file_b_chunk", kb_id="db_2", file_id="file_b", content="其他"),
    ]

    chunks = await collect_kb_chunks("db_1")

    assert chunks == [
        {
            "id": "file_a_chunk",
            "content": "内容",
            "file_id": "file_a",
            "chunk_index": 0,
            "graph_indexed": False,
            "ent_ids": [],
            "tags": [],
            "extraction_result": None,
        }
    ]


@pytest.mark.asyncio
async def test_iter_generated_benchmark_items_with_one_chunk_does_not_query(monkeypatch):
    """neighbors_count=1 时不发起知识库查询，仅基于 anchor chunk 生成题目。"""
    fake_llm = FakeLlm()
    monkeypatch.setattr(benchmark_generation, "select_model", lambda model_spec: fake_llm)
    monkeypatch.setattr(benchmark_generation, "kb_manager", NoQueryKnowledgeBase())

    items = [
        item
        async for item in iter_generated_benchmark_items(
            kb_id="db_1",
            count=1,
            neighbors_count=1,
            llm_model_spec="test-provider:test-model",
        )
    ]

    assert items == [{"query": "问题", "gold_chunk_ids": ["anchor_chunk"], "gold_answer": "答案"}]
    assert "片段ID=anchor_chunk" in fake_llm.prompts[0]


@pytest.mark.asyncio
async def test_select_neighbor_chunks_by_kb_query_filters_anchor(monkeypatch):
    """邻居查询以 anchor 内容作向量检索，过滤 anchor 自身并透传检索参数。"""
    kb = FakeGenerationKnowledgeBase(
        query_results=[
            {
                "content": "anchor content",
                "metadata": {"chunk_id": "anchor_chunk", "file_id": "file_a", "chunk_index": 0},
            },
            {
                "content": "neighbor content",
                "metadata": {"chunk_id": "neighbor_chunk", "file_id": "file_a", "chunk_index": 1},
            },
        ]
    )
    monkeypatch.setattr(benchmark_generation, "kb_manager", kb)

    chunks = await select_neighbor_chunks_by_kb_query(
        kb_id="db_1",
        anchor_chunk={"id": "anchor_chunk", "content": "anchor content", "file_id": "file_a", "chunk_index": 0},
        neighbors_count=1,
    )

    assert chunks == [{"id": "neighbor_chunk", "content": "neighbor content", "file_id": "file_a", "chunk_index": 1}]
    assert kb.query_calls == [
        {
            "query_text": "anchor content",
            "kb_id": "db_1",
            "search_mode": "vector",
            "final_top_k": 4,
            "use_reranker": False,
            "similarity_threshold": 0.0,
        }
    ]


@pytest.mark.asyncio
async def test_select_graph_enhanced_chunks_expands_by_ppr_with_anchor_bias(monkeypatch):
    """图增强扩展通过 PPR 排序扩展邻居，并在两轮扩展中保留 anchor 权重偏置。"""
    calls = []

    async def fake_rank(self, kb_id, seed_weights, *, max_nodes, top_k, damping):
        """模拟 query_and_rank_chunks_by_ppr：记录种子权重并依次返回不同候选集。"""
        calls.append(dict(seed_weights))
        if len(calls) == 1:
            return [("anchor", 0.9), ("neighbor_1", 0.8)]
        return [("anchor", 0.9), ("neighbor_1", 0.8), ("neighbor_2", 0.7)]

    monkeypatch.setattr(
        "copiaclaw.knowledge.graphs.milvus_graph_service.MilvusGraphService.query_and_rank_chunks_by_ppr",
        fake_rank,
    )
    chunks_by_id = {
        "anchor": {"id": "anchor", "content": "anchor", "ent_ids": ["anchor_entity"]},
        "neighbor_1": {"id": "neighbor_1", "content": "neighbor 1", "ent_ids": ["entity_1"]},
        "neighbor_2": {"id": "neighbor_2", "content": "neighbor 2", "ent_ids": ["entity_2"]},
    }

    chunks = await select_graph_enhanced_chunks(
        kb_id="db_1",
        anchor_chunk=chunks_by_id["anchor"],
        chunks_by_id=chunks_by_id,
        context_count=3,
        graph_expand_top_k=1,
    )

    assert [chunk["id"] for chunk in chunks] == ["anchor", "neighbor_1", "neighbor_2"]
    assert calls[0] == {"anchor_entity": 1.0}
    assert calls[1]["anchor_entity"] == 1.0
    assert calls[1]["entity_1"] == 0.9


@pytest.mark.asyncio
async def test_iter_generated_benchmark_items_graph_mode_uses_graph_indexed_anchor(monkeypatch, fake_chunk_repository):
    """graph_enhanced 模式以已图索引 chunk 为 anchor，经 PPR 扩展而不调用向量查询。"""
    fake_chunk_repository.chunks = [
        make_chunk(
            "vector_anchor",
            content="vector content",
            chunk_index=0,
            graph_indexed=False,
            ent_ids=["vector_entity"],
        ),
        make_chunk(
            "graph_anchor",
            content="graph anchor content",
            chunk_index=1,
            graph_indexed=True,
            ent_ids=["anchor_entity"],
        ),
        make_chunk(
            "graph_neighbor",
            content="graph neighbor content",
            chunk_index=2,
            graph_indexed=False,
            ent_ids=["neighbor_entity"],
        ),
    ]

    async def fake_rank(self, kb_id, seed_weights, *, max_nodes, top_k, damping):
        """断言 anchor 实体作为权重 1.0 种子并返回 graph anchor 及邻居的 PPR 结果。"""
        assert seed_weights["anchor_entity"] == 1.0
        return [("graph_anchor", 0.9), ("graph_neighbor", 0.8)]

    fake_llm = FakeLlm(gold_chunk_id="graph_neighbor")
    monkeypatch.setattr(benchmark_generation, "select_model", lambda model_spec: fake_llm)
    monkeypatch.setattr(
        "copiaclaw.knowledge.graphs.milvus_graph_service.MilvusGraphService.query_and_rank_chunks_by_ppr",
        fake_rank,
    )
    kb = FakeGraphGenerationKnowledgeBase()
    monkeypatch.setattr(benchmark_generation, "kb_manager", kb)

    items = [
        item
        async for item in iter_generated_benchmark_items(
            kb_id="db_1",
            count=1,
            neighbors_count=2,
            llm_model_spec="test-provider:test-model",
            generation_mode="graph_enhanced",
        )
    ]

    assert items == [{"query": "问题", "gold_chunk_ids": ["graph_neighbor"], "gold_answer": "答案"}]
    assert kb.query_calls == []
    assert "片段ID=graph_anchor" in fake_llm.prompts[0]
    assert "片段ID=graph_neighbor" in fake_llm.prompts[0]
    assert "片段ID=vector_anchor" not in fake_llm.prompts[0]


@pytest.mark.asyncio
async def test_iter_generated_benchmark_items_uses_query_neighbor(monkeypatch):
    """向量模式使用 anchor 查询到的邻居 chunk 生成题目并传给 LLM。"""
    fake_llm = FakeLlm(gold_chunk_id="neighbor_chunk")
    monkeypatch.setattr(benchmark_generation, "select_model", lambda model_spec: fake_llm)
    kb = FakeGenerationKnowledgeBase(
        query_results=[
            {
                "content": "neighbor content",
                "metadata": {"chunk_id": "neighbor_chunk", "file_id": "file_a", "chunk_index": 1},
            }
        ]
    )
    monkeypatch.setattr(benchmark_generation, "kb_manager", kb)

    items = [
        item
        async for item in iter_generated_benchmark_items(
            kb_id="db_1",
            count=1,
            neighbors_count=2,
            llm_model_spec="test-provider:test-model",
        )
    ]

    assert items == [{"query": "问题", "gold_chunk_ids": ["neighbor_chunk"], "gold_answer": "答案"}]
    assert kb.query_calls[0]["query_text"] == "anchor content"
    assert kb.query_calls[0]["search_mode"] == "vector"
    assert "片段ID=neighbor_chunk" in fake_llm.prompts[0]


@pytest.mark.asyncio
async def test_iter_generated_benchmark_items_falls_back_to_anchor_when_query_empty(monkeypatch):
    """邻居查询为空时退回仅使用 anchor chunk 生成题目。"""
    fake_llm = FakeLlm()
    monkeypatch.setattr(benchmark_generation, "select_model", lambda model_spec: fake_llm)
    monkeypatch.setattr(benchmark_generation, "kb_manager", FakeGenerationKnowledgeBase(query_results=[]))

    items = [
        item
        async for item in iter_generated_benchmark_items(
            kb_id="db_1",
            count=1,
            neighbors_count=2,
            llm_model_spec="test-provider:test-model",
        )
    ]

    assert items == [{"query": "问题", "gold_chunk_ids": ["anchor_chunk"], "gold_answer": "答案"}]
    assert "片段ID=anchor_chunk" in fake_llm.prompts[0]


@pytest.mark.asyncio
async def test_iter_generated_benchmark_items_respects_concurrency_count(monkeypatch):
    """生成器按 concurrency_count 限制同时在途的 LLM 调用数。"""
    fake_llm = TrackingLlm(delay=0.01)
    monkeypatch.setattr(benchmark_generation, "select_model", lambda model_spec: fake_llm)
    monkeypatch.setattr(benchmark_generation, "kb_manager", NoQueryKnowledgeBase())

    items = [
        item
        async for item in iter_generated_benchmark_items(
            kb_id="db_1",
            count=4,
            neighbors_count=1,
            concurrency_count=2,
            llm_model_spec="test-provider:test-model",
        )
    ]

    assert len(items) == 4
    assert fake_llm.max_active_calls == 2


@pytest.mark.asyncio
async def test_iter_generated_benchmark_items_returns_at_most_count(monkeypatch):
    """即使并发数大于请求数，最终产出也不超过 count。"""
    fake_llm = TrackingLlm(delay=0.01)
    monkeypatch.setattr(benchmark_generation, "select_model", lambda model_spec: fake_llm)
    monkeypatch.setattr(benchmark_generation, "kb_manager", NoQueryKnowledgeBase())

    items = [
        item
        async for item in iter_generated_benchmark_items(
            kb_id="db_1",
            count=3,
            neighbors_count=1,
            concurrency_count=10,
            llm_model_spec="test-provider:test-model",
        )
    ]

    assert len(items) == 3


@pytest.mark.asyncio
async def test_iter_generated_benchmark_items_stops_at_max_attempts(monkeypatch):
    """模型持续返回空 query 时在达到最大尝试次数后停止并返回空结果。"""
    fake_llm = TrackingLlm(content='{"query":"","gold_answer":"答案","gold_chunk_ids":["anchor_chunk"]}')
    monkeypatch.setattr(benchmark_generation, "select_model", lambda model_spec: fake_llm)
    monkeypatch.setattr(benchmark_generation, "kb_manager", NoQueryKnowledgeBase())

    items = [
        item
        async for item in iter_generated_benchmark_items(
            kb_id="db_1",
            count=2,
            neighbors_count=1,
            concurrency_count=10,
            llm_model_spec="test-provider:test-model",
        )
    ]

    assert items == []
    assert fake_llm.calls == 50


@pytest.mark.asyncio
async def test_iter_generated_benchmark_items_yields_before_all_workers_finish(monkeypatch):
    """第 2 次 LLM 调用未完成前第 1 条已产出，验证生成器真流式（旧实现等全部 worker 结束才产出，此处死锁超时判负）。"""
    second_call_entered = asyncio.Event()
    release_second_call = asyncio.Event()

    class BlockingLlm:
        """第二次调用阻塞的 LLM，用于验证生成器在其余 worker 完成前即可产出。"""
        def __init__(self):
            """初始化调用计数。"""
            self.calls = 0

        async def call(self, prompt, stream):
            """首次调用立即成功，后续调用等待放行事件。"""
            self.calls += 1
            if self.calls == 1:
                return SimpleNamespace(
                    content='{"query":"问题一","gold_answer":"答案一","gold_chunk_ids":["anchor_chunk"]}'
                )
            second_call_entered.set()
            await release_second_call.wait()
            return SimpleNamespace(
                content='{"query":"问题二","gold_answer":"答案二","gold_chunk_ids":["anchor_chunk"]}'
            )

    fake_llm = BlockingLlm()
    monkeypatch.setattr(benchmark_generation, "select_model", lambda model_spec: fake_llm)
    monkeypatch.setattr(benchmark_generation, "kb_manager", NoQueryKnowledgeBase())

    async def collect_items():
        """消费生成器：收到第一条后断言第二次调用已启动并放行，返回全部结果。"""
        items = []
        async for item in iter_generated_benchmark_items(
            kb_id="db_1",
            count=2,
            neighbors_count=1,
            concurrency_count=1,
            llm_model_spec="test-provider:test-model",
        ):
            items.append(item)
            if len(items) == 1:
                assert second_call_entered.is_set()
                release_second_call.set()
        return items

    items = await asyncio.wait_for(collect_items(), timeout=5)

    assert len(items) == 2


@pytest.mark.asyncio
async def test_iter_generated_benchmark_items_drains_reorder_buffer_on_exception(monkeypatch):
    """多 worker 下某 worker 抛异常时，reorder 缓冲中已产出但未按 attempt_no 连续 yield 的 item 经 drain 路径保全。

    第一个 _generate 调用延迟后抛异常，该 worker 领到的 attempt 永远不会产出，导致 next_attempt
    游标无法前进，其他 worker 产出的 item 全部卡在 reorder 缓冲中。异常 break 后 drain 路径
    将这些乱序 item 一并 yield。
    """
    monkeypatch.setattr(benchmark_generation, "select_model", lambda model_spec: TrackingLlm())
    monkeypatch.setattr(benchmark_generation, "kb_manager", NoQueryKnowledgeBase())
    call_count = 0
    first_call_started = asyncio.Event()
    release_first_call = asyncio.Event()

    async def fake_generate(**kwargs):
        """替换单题生成：第一次延迟后抛错，后续按调用序返回可区分题目。"""
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            first_call_started.set()
            await release_first_call.wait()
            raise RuntimeError("worker error")
        if call_count == 2:
            assert first_call_started.is_set()
        if call_count == 4:
            release_first_call.set()
        return {
            "query": f"q{call_count}",
            "gold_answer": "a",
            "gold_chunk_ids": ["anchor_chunk"],
        }

    monkeypatch.setattr(benchmark_generation, "_generate_benchmark_item_once", fake_generate)

    items = []
    with pytest.raises(RuntimeError, match="worker error"):
        async for item in iter_generated_benchmark_items(
            kb_id="db_1",
            count=3,
            neighbors_count=1,
            concurrency_count=2,
            llm_model_spec="test-provider:test-model",
        ):
            items.append(item)

    # 无论哪个 worker 领到 attempt 0（延迟后抛异常），其他 worker 产出的 item
    # 都会因 next_attempt 游标未前进而卡在 reorder 缓冲中，经 drain 路径 yield
    assert items == [
        {"query": "q2", "gold_answer": "a", "gold_chunk_ids": ["anchor_chunk"]},
        {"query": "q3", "gold_answer": "a", "gold_chunk_ids": ["anchor_chunk"]},
        {"query": "q4", "gold_answer": "a", "gold_chunk_ids": ["anchor_chunk"]},
    ]


@pytest.mark.asyncio
async def test_iter_generated_benchmark_items_cancels_other_workers_on_exception(monkeypatch):
    """任一 worker 抛错时取消其他仍在运行的 worker，并把异常传给消费者。"""
    monkeypatch.setattr(benchmark_generation, "select_model", lambda model_spec: TrackingLlm())
    monkeypatch.setattr(benchmark_generation, "kb_manager", NoQueryKnowledgeBase())
    second_worker_started = asyncio.Event()
    second_worker_cancelled = asyncio.Event()
    call_count = 0

    async def fake_generate(**kwargs):
        """第一次调用等待第二个 worker 启动后抛错，第二个调用永久阻塞至被取消。"""
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            await second_worker_started.wait()
            raise RuntimeError("worker error")

        second_worker_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            second_worker_cancelled.set()
            raise

    monkeypatch.setattr(benchmark_generation, "_generate_benchmark_item_once", fake_generate)

    async def consume_items():
        """消费生成器直至异常向上传播。"""
        async for _ in iter_generated_benchmark_items(
            kb_id="db_1",
            count=2,
            neighbors_count=1,
            concurrency_count=2,
            llm_model_spec="test-provider:test-model",
        ):
            pass

    with pytest.raises(RuntimeError, match="worker error"):
        await asyncio.wait_for(consume_items(), timeout=1)

    assert second_worker_cancelled.is_set()


@pytest.mark.asyncio
async def test_iter_generated_benchmark_items_yields_partial_items_before_cancellation(monkeypatch):
    """取消时已产出的 2 条 item 先于 CancelledError 产出，验证取消路径不丢已生成结果。"""
    fake_llm = TrackingLlm()
    monkeypatch.setattr(benchmark_generation, "select_model", lambda model_spec: fake_llm)
    monkeypatch.setattr(benchmark_generation, "kb_manager", NoQueryKnowledgeBase())
    cancel_calls = 0

    async def cancel_cb():
        """取消回调在第 3 次检查时抛出 CancelledError。"""
        nonlocal cancel_calls
        cancel_calls += 1
        if cancel_calls >= 3:
            raise asyncio.CancelledError("cancelled by test")

    items = []
    with pytest.raises(asyncio.CancelledError):
        async for item in iter_generated_benchmark_items(
            kb_id="db_1",
            count=5,
            neighbors_count=1,
            concurrency_count=1,
            llm_model_spec="test-provider:test-model",
            cancel_cb=cancel_cb,
        ):
            items.append(item)

    assert len(items) == 2
