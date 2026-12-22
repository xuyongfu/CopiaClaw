"""Rerank 模型抽象、OpenAI/DashScope 协议实现与模型选择入口。"""

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from typing import Any

import aiohttp
import numpy as np

from copiaclaw.models.providers.cache import model_cache
from copiaclaw.utils import get_docker_safe_url, logger


def sigmoid(x):
    """对输入（标量或数组）逐元素计算 sigmoid。"""
    return 1 / (1 + np.exp(-x))


class BaseReranker(ABC):
    """Rerank 模型抽象基类，提供分批打分、失败批次兜底与会话管理。

    子类实现 _build_payload 与 _extract_results 适配供应商协议；基类复用
    懒创建的 aiohttp.ClientSession，需通过 aclose 或析构关闭。
    """

    def __init__(self, model_name, api_key, base_url, **kwargs):
        """保存连接配置与请求头，会话在首次请求时懒创建。

        参数说明：
            model_name: 模型名。
            api_key: 用于 Bearer 认证的密钥。
            base_url: 重排服务地址。
            **kwargs: 可含 parameters 字典，透传给协议实现（如 DashScope instruct）。
        """
        self.url = get_docker_safe_url(base_url)
        self.model = model_name
        self.api_key = api_key
        self.headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        self.session: aiohttp.ClientSession | None = None
        self.timeout = aiohttp.ClientTimeout(total=30)
        self.parameters: dict[str, Any] = dict(kwargs.get("parameters", {}))

    async def _ensure_session(self) -> None:
        """确保 aiohttp ClientSession 已创建且未关闭。"""
        if self.session is None or self.session.closed:
            self.session = aiohttp.ClientSession(headers=self.headers, timeout=self.timeout)

    @abstractmethod
    def _build_payload(self, query: str, documents: list[str], max_length: int) -> dict[str, Any]:
        """构造供应商请求体。"""
        raise NotImplementedError

    @abstractmethod
    def _extract_results(self, result: dict[str, Any]) -> list[dict[str, Any]]:
        """从供应商响应中提取结果列表。"""
        raise NotImplementedError

    async def acompute_score(
        self,
        sentence_pairs: Sequence[Sequence[str]],
        batch_size: int = 32,
        max_length: int = 512,
        normalize: bool = True,
    ) -> list[float]:
        """对 [query, documents] 形式的句对批量打分。

        sentence_pairs 为空或不足两项时返回 []；documents 可为单字符串或
        字符串序列。按 batch_size 分批请求，单批异常以 0.5 填充该批分数；
        normalize 为 True 时对最终分数逐项应用 sigmoid。
        """
        if not sentence_pairs or len(sentence_pairs) < 2:
            return []

        query, sentences = sentence_pairs[0], sentence_pairs[1]
        documents = [sentences] if isinstance(sentences, str) else list(sentences)

        if not documents:
            return []

        await self._ensure_session()

        all_scores: list[float] = []
        batch_size = max(1, int(batch_size))
        total_batches = (len(documents) + batch_size - 1) // batch_size

        for batch_no, start in enumerate(range(0, len(documents), batch_size), start=1):
            batch = documents[start : start + batch_size]
            try:
                scores = await self._batch_rerank(query, batch, max_length=max_length)
                all_scores.extend(scores)
                logger.debug(f"Reranking batch {batch_no}/{total_batches} completed")
            except Exception as exc:
                logger.error(f"Reranking batch {batch_no} failed: {exc}")
                all_scores.extend([0.5] * len(batch))

        if normalize:
            all_scores = [float(sigmoid(score)) for score in all_scores]

        return all_scores

    async def _batch_rerank(self, query: str, documents: Iterable[str], max_length: int) -> list[float]:
        """请求一次 rerank 并返回按 index 排序后的 relevance_score 列表。"""
        docs = list(documents)
        if not docs:
            return []

        payload = self._build_payload(query, docs, max_length)

        await self._ensure_session()
        assert self.session is not None

        try:
            async with self.session.post(self.url, json=payload) as response:
                response.raise_for_status()
                result: dict[str, Any] = await response.json()
        except TimeoutError as exc:
            total_timeout = self.timeout.total if self.timeout else 0.0
            logger.error(f"Reranking request timeout after {total_timeout:.1f}s")
            raise exc
        except aiohttp.ClientError as exc:
            logger.error(f"Reranking request failed: {exc}")
            raise exc

        processed = sorted(self._extract_results(result), key=lambda item: item.get("index", 0))
        return [float(entry.get("relevance_score", 0.0)) for entry in processed]

    def compute_score(self, sentence_pairs, batch_size=256, max_length=512, normalize=False):
        """同步入口；当前线程已运行事件循环时抛 RuntimeError，否则 asyncio.run。"""
        try:
            _ = asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.acompute_score(sentence_pairs, batch_size, max_length, normalize))
        raise RuntimeError("compute_score cannot be used while an event loop is running. Use acompute_score instead.")

    async def test_connection(self) -> tuple[bool, str]:
        """用最小请求测试重排接口，返回 (是否可用, 说明) 并始终关闭会话。"""
        try:
            scores = await self._batch_rerank("test query", ["test document"], max_length=128)
            if scores:
                return True, "连接正常"
            return False, "响应无效"
        except Exception as e:
            error_msg = str(e)
            logger.error(f"Rerank connection test failed: {error_msg}")
            return False, error_msg
        finally:
            await self.aclose()

    async def aclose(self) -> None:
        """关闭底层 aiohttp 会话（若存在且未关闭）。"""
        if self.session and not self.session.closed:
            await self.session.close()

    def __del__(self) -> None:
        """析构时尽力关闭会话；当前事件循环仍运行时跳过。"""
        if self.session and not self.session.closed:
            try:
                loop = asyncio.get_event_loop()
            except RuntimeError:
                asyncio.run(self.aclose())
                return

            if loop.is_closed():
                asyncio.run(self.aclose())
            elif not loop.is_running():
                loop.run_until_complete(self.aclose())


class OpenAIReranker(BaseReranker):
    """兼容 OpenAI 风格 /rerank 协议（结果位于 results 列表）的实现。"""

    def _build_payload(self, query: str, documents: list[str], max_length: int) -> dict[str, Any]:
        """构造 OpenAI 兼容重排请求，max_length 映射为 max_chunks_per_doc。"""
        return {
            "model": self.model,
            "query": query,
            "documents": documents,
            "max_chunks_per_doc": max_length,
        }

    def _extract_results(self, result: dict[str, Any]) -> list[dict[str, Any]]:
        """从顶层 results 字段读取结果。"""
        return list(result.get("results", []))


class DashscopeReranker(BaseReranker):
    """阿里云 DashScope 重排协议实现，支持 parameters 中的 instruct。"""

    def _build_payload(self, query: str, documents: list[str], max_length: int) -> dict[str, Any]:
        """构造 DashScope input/parameters 请求体，top_n 固定为文档数量。"""
        params = {"top_n": len(documents), "return_documents": False}
        instruct = self.parameters.get("instruct")
        if instruct:
            params["instruct"] = instruct
        return {
            "model": self.model,
            "input": {"query": query, "documents": documents},
            "parameters": params,
        }

    def _extract_results(self, result: dict[str, Any]) -> list[dict[str, Any]]:
        """从 output.results 字段读取结果。"""
        return list(result.get("output", {}).get("results", []))


def get_reranker(model_id: str, **kwargs):
    """按模型 spec 构造 reranker 实例。

    要求模型存在、类型为 rerank 且已配置 api_key；parameters 合并模型
    extra 配置与调用入参，协议由 extra 的 rerank_protocol/protocol 决定，
    dashscope 之外默认使用 OpenAI 兼容实现。

    异常：
        ValueError: spec 未知、类型不符或缺少 api_key。
    """
    info = model_cache.get_model_info(model_id)
    if not info:
        raise ValueError(f"Unknown reranker model spec: {model_id}")
    if info.model_type != "rerank":
        raise ValueError(f"Model {model_id} is not a rerank model (type={info.model_type})")
    if not info.api_key:
        raise ValueError(f"{info.display_name} api_key is required")

    parameters = dict(info.extra.get("parameters") or {})
    parameters.update(kwargs.pop("parameters", {}) or {})
    reranker_kwargs = {**kwargs, "parameters": parameters}
    protocol = info.extra.get("rerank_protocol") or info.extra.get("protocol")

    if protocol == "dashscope":
        return DashscopeReranker(
            model_name=info.model_id,
            api_key=info.api_key,
            base_url=info.base_url,
            **reranker_kwargs,
        )
    return OpenAIReranker(
        model_name=info.model_id,
        api_key=info.api_key,
        base_url=info.base_url,
        **reranker_kwargs,
    )
