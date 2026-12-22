"""图抽取器工厂：按类型名创建并校验抽取器实例。

内置注册表当前仅包含 ``llm`` 抽取器；创建时统一执行 ``validate_options``，配置错误在创建阶段暴露。
"""

from __future__ import annotations

from typing import Any

from .base import GraphExtractor
from .llm import LLMGraphExtractor


class GraphExtractorFactory:
    """按 extractor_type 查找并实例化图抽取器的工厂，维护类型到实现类的静态注册表。"""

    _registry: dict[str, type[GraphExtractor]] = {
        "llm": LLMGraphExtractor,
    }

    @classmethod
    def create(cls, extractor_type: str | None, options: dict[str, Any] | None = None) -> GraphExtractor:
        """按类型名（不区分大小写）创建抽取器并校验其选项。

        参数说明：
            extractor_type: 抽取器类型，缺省或未注册时抛出 ValueError。
            options: 传给抽取器构造函数的选项字典。

        异常：
            ValueError: 类型不受支持或选项校验失败。
        """
        normalized_type = (extractor_type or "").lower()
        extractor_class = cls._registry.get(normalized_type)
        if not extractor_class:
            raise ValueError(f"不支持的图谱抽取器类型: {extractor_type}")
        extractor = extractor_class(options or {})
        extractor.validate_options()
        return extractor

    @classmethod
    def supported_types(cls) -> list[str]:
        """返回已注册的抽取器类型名列表。"""
        return list(cls._registry.keys())
