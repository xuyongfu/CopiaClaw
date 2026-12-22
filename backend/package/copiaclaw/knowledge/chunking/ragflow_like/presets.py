"""分块预设定义、ID 规范化与处理参数优先级合并，供知识库/文件/请求配置解析使用。"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from copiaclaw.utils import logger

DEFAULT_CHUNK_PRESET_ID = "general"

CHUNK_PRESETS: dict[str, dict[str, str]] = {
    "general": {
        "label": "General",
        "description": "通用分块：按分隔符和长度切分，适合大多数普通文档。",
    },
    "qa": {
        "label": "QA",
        "description": "问答分块：优先抽取问题-回答结构，适合 FAQ、题库、问答手册。",
    },
    "book": {
        "label": "Book",
        "description": "书籍分块：强化章节标题识别并做层级合并，适合教材、手册、长章节文档。",
    },
    "laws": {
        "label": "Laws",
        "description": "法规分块：按法条层级组织与合并，适合法律法规、制度规范类文本。",
    },
    "semantic": {
        "label": "Semantic",
        "description": "语义分块：利用嵌入和聚类算法进行语义切分，并自动增强标题上下文。",
    },
    "separator": {
        "label": "Separator",
        "description": "严格分隔：命中分隔符即切分，仅超长片段内部继续按长度切分。",
    },
}

CHUNK_PRESET_IDS = set(CHUNK_PRESETS)

CHUNK_ENGINE_VERSION = "ragflow_like_v1"
GENERAL_INTERNAL_PARSER_ID = "naive"


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """递归合并两个字典并返回深拷贝，override 中的嵌套字典逐层覆盖 base。"""
    result = deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def normalize_chunk_preset_id(value: str | None) -> str:
    """规范化预设 ID；空值、内部别名 naive 或未知值均回退默认 general。"""
    if not value:
        return DEFAULT_CHUNK_PRESET_ID

    normalized = str(value).strip().lower()
    if normalized == GENERAL_INTERNAL_PARSER_ID:
        return DEFAULT_CHUNK_PRESET_ID

    if normalized in CHUNK_PRESET_IDS:
        return normalized

    logger.warning(f"Unknown chunk preset id '{value}', fallback to general")
    return DEFAULT_CHUNK_PRESET_ID


def map_to_internal_parser_id(preset_id: str) -> str:
    """将外部预设 ID 映射为内部解析器 ID（general 对应 naive）。"""
    normalized = normalize_chunk_preset_id(preset_id)
    if normalized == DEFAULT_CHUNK_PRESET_ID:
        return GENERAL_INTERNAL_PARSER_ID
    return normalized


def get_default_chunk_parser_config(preset_id: str) -> dict[str, Any]:
    """返回指定预设的默认解析器配置；当前所有预设均返回空字典。"""
    normalize_chunk_preset_id(preset_id)
    return {}


def ensure_chunk_defaults_in_additional_params(additional_params: dict[str, Any] | None) -> dict[str, Any]:
    """返回补全 chunk_preset_id 的参数字典，并将非法 chunk_parser_config 回退为空字典。"""
    params = dict(additional_params or {})
    params["chunk_preset_id"] = normalize_chunk_preset_id(params.get("chunk_preset_id"))

    if "chunk_parser_config" in params and not isinstance(params.get("chunk_parser_config"), dict):
        logger.warning("Invalid chunk_parser_config in additional_params, fallback to empty dict")
        params["chunk_parser_config"] = {}

    return params


def resolve_chunk_processing_params(
    kb_additional_params: dict[str, Any] | None,
    file_processing_params: dict[str, Any] | None,
    request_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """按请求 > 文件 > 知识库优先级解析分块预设，并逐层深合并解析器配置。"""
    kb_additional = ensure_chunk_defaults_in_additional_params(kb_additional_params)
    file_params = dict(file_processing_params or {})
    request = dict(request_params or {})

    preset_id = normalize_chunk_preset_id(
        request.get("chunk_preset_id") or file_params.get("chunk_preset_id") or kb_additional.get("chunk_preset_id")
    )

    parser_config = get_default_chunk_parser_config(preset_id)

    kb_parser_config = kb_additional.get("chunk_parser_config")
    if isinstance(kb_parser_config, dict):
        parser_config = deep_merge(parser_config, kb_parser_config)

    file_parser_config = file_params.get("chunk_parser_config")
    if isinstance(file_parser_config, dict):
        parser_config = deep_merge(parser_config, file_parser_config)

    req_parser_config = request.get("chunk_parser_config")
    if isinstance(req_parser_config, dict):
        parser_config = deep_merge(parser_config, req_parser_config)

    return {
        "chunk_preset_id": preset_id,
        "chunk_parser_config": parser_config,
        "chunk_engine_version": CHUNK_ENGINE_VERSION,
    }


def get_chunk_preset_options() -> list[dict[str, str]]:
    """返回供前端展示的分块预设选项列表（value/label/description）。"""
    return [
        {"value": preset_id, "label": preset["label"], "description": preset["description"]}
        for preset_id, preset in CHUNK_PRESETS.items()
    ]
