"""在数据库与 LangChain 消息之间规范化用户输入的辅助工具。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from typing import Any

from langchain.messages import HumanMessage


@dataclass(frozen=True)
class AgentRunInputMessage:
    """在数据库持久化与 LangChain 之间共享的不可变规范化用户输入。

    ``message_type`` 为 ``"text"``、``"multimodal_image"`` 或 ``"resume"``；
    ``image_content`` 在存在图片时保存首张图片的原始 base64 载荷，
    ``extra_metadata`` 则携带持久化的请求元数据（包括序列化的
    ``raw_message``），供恢复路径使用。
    """

    content: str
    message_type: str
    image_content: str | None
    langchain_message: HumanMessage | None = None
    extra_metadata: dict[str, Any] = field(default_factory=dict)

    def raw_message(self) -> dict[str, Any] | None:
        """返回用于持久化的序列化 LangChain 消息；若不存在则返回 None。"""
        return self.langchain_message.model_dump() if self.langchain_message else None

    def require_langchain_message(self) -> HumanMessage:
        """返回 LangChain 消息；若尚未构建或恢复，则抛出 ValueError。"""
        if not self.langchain_message:
            raise ValueError("chat input message must include a LangChain HumanMessage")
        return self.langchain_message

    def with_metadata(self, metadata: dict[str, Any]) -> AgentRunInputMessage:
        """返回一个副本，并将 ``metadata`` 的浅拷贝作为 extra_metadata 携带。"""
        return replace(self, extra_metadata=dict(metadata))


def build_chat_input_message(query: str, image_content: str | None = None) -> AgentRunInputMessage:
    """根据查询文本和可选的 base64 JPEG 图片构建文本或多模态消息。

    若 ``image_content`` 为真，则生成包含两部分的 HumanMessage（文本加上
    ``data:image/jpeg;base64,...`` 的 image_url 部分），并将 message_type
    设为 ``"multimodal_image"``；否则构建纯文本消息。
    """
    if image_content:
        langchain_message = HumanMessage(
            content=[
                {"type": "text", "text": query},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_content}"}},
            ]
        )
        message_type = "multimodal_image"
    else:
        langchain_message = HumanMessage(content=query)
        message_type = "text"

    return AgentRunInputMessage(
        content=query,
        message_type=message_type,
        image_content=image_content,
        langchain_message=langchain_message,
    )


def build_chat_input_message_from_openai_content(content: str | list[dict[str, Any]]) -> AgentRunInputMessage:
    """将 OpenAI 风格的字符串或内容部分规范化为输入消息。

    接受非空纯字符串，或由 ``text`` 与 ``image_url`` 部分组成的非空列表。
    文本部分以换行符连接；所有规范化部分均保留在 HumanMessage 中，而
    ``image_content`` 仅记录首个 data-URL 图片的 base64 载荷。内容或部分
    为空、格式错误或不受支持时抛出 ValueError。
    """
    if isinstance(content, str):
        if not content:
            raise ValueError("user message content 必须是非空字符串或多模态数组")
        return build_chat_input_message(content)

    if not isinstance(content, list) or not content:
        raise ValueError("user message content 必须是非空字符串或多模态数组")

    parts: list[dict[str, Any]] = []
    text_segments: list[str] = []
    first_image_content: str | None = None
    has_image = False

    for part in content:
        if not isinstance(part, dict):
            raise ValueError("user message content 多模态数组元素必须是对象")

        part_type = part.get("type")
        if part_type == "text":
            text = part.get("text")
            if not isinstance(text, str):
                raise ValueError("text content part 必须包含字符串 text")
            if text:
                text_segments.append(text)
                parts.append({"type": "text", "text": text})
            continue

        if part_type == "image_url":
            image_url = _normalize_openai_image_url_part(part.get("image_url"))
            has_image = True
            if first_image_content is None:
                first_image_content = _extract_data_url_base64(image_url["url"])
            parts.append({"type": "image_url", "image_url": image_url})
            continue

        raise ValueError(f"不支持的多模态 content part 类型: {part_type}")

    if not text_segments and not has_image:
        raise ValueError("user message content 必须包含非空文本或图片")

    query = "\n".join(text_segments)
    if not has_image:
        return build_chat_input_message(query)

    return AgentRunInputMessage(
        content=query,
        message_type="multimodal_image",
        image_content=first_image_content,
        langchain_message=HumanMessage(content=parts),
    )


def _normalize_openai_image_url_part(image_url: object) -> dict[str, Any]:
    """将字符串或字典形式的 image_url 参数规范化为包含非空 url 的字典。

    当该部分缺少可用的 ``url`` 值时抛出 ValueError。
    """
    if isinstance(image_url, str):
        url = image_url
        normalized: dict[str, Any] = {"url": url}
    elif isinstance(image_url, dict):
        url = image_url.get("url")
        normalized = dict(image_url)
    else:
        raise ValueError("image_url content part 必须包含 image_url.url")

    if not isinstance(url, str) or not url:
        raise ValueError("image_url content part 必须包含 image_url.url")
    normalized["url"] = url
    return normalized


def _extract_data_url_base64(url: str) -> str | None:
    """返回 ``data:image/...;base64,`` URL 的 base64 载荷，否则返回 None。"""
    marker = ";base64,"
    if not url.startswith("data:image/") or marker not in url:
        return None
    return url.split(marker, 1)[1]


def build_resume_input_message(resume: object) -> AgentRunInputMessage:
    """将 resume 值包装为类型为 ``"resume"`` 的 JSON 内容消息。"""
    return AgentRunInputMessage(
        content=json.dumps(resume, ensure_ascii=False),
        message_type="resume",
        image_content=None,
    )


def restore_chat_input_message(*, content: str, image_content: str | None, metadata: dict) -> AgentRunInputMessage:
    """根据持久化的数据库内容、图片和元数据重建输入消息。

    当 ``metadata["raw_message"]`` 是字典时，会将其校验为 HumanMessage 并复用，
    同时依据 ``image_content`` 或 image_url 部分保留图片/多模态类型；否则回退为
    根据 content 和 image_content 构建新消息。若存储的 ``raw_message`` 无效，
    则抛出 ValueError。
    """
    raw_message = metadata.get("raw_message")
    if isinstance(raw_message, dict):
        try:
            langchain_message = HumanMessage.model_validate(raw_message)
        except Exception as exc:
            raise ValueError("invalid raw_message for chat input message") from exc
        raw_content = raw_message.get("content")
        message_type = "multimodal_image" if image_content or _has_image_url_content_part(raw_content) else "text"
        return AgentRunInputMessage(
            content=content,
            message_type=message_type,
            image_content=image_content,
            langchain_message=langchain_message,
            extra_metadata=dict(metadata),
        )

    return build_chat_input_message(content, image_content)


def _has_image_url_content_part(content: object) -> bool:
    """判断 content 是否为包含至少一个 image_url 部分的列表。"""
    return isinstance(content, list) and any(
        isinstance(part, dict) and part.get("type") == "image_url" for part in content
    )
