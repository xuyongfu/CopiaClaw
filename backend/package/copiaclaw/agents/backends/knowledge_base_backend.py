"""Agent 运行时知识库可见性解析。

依据用户权限与当前上下文启用的知识库列表，计算本 Run 可见的知识库摘要并缓存到 context。
"""

from __future__ import annotations

from typing import Any


async def resolve_visible_knowledge_bases_for_context(context) -> list[dict[str, Any]]:
    """解析当前上下文的可见知识库列表并写入 `context._visible_knowledge_bases`。

    先按 uid 获取该用户有权访问的知识库摘要；若 context 配置了 `knowledges` 白名单，
    只保留其中的知识库。未提供 uid 时缓存并返回空列表。副作用：更新 context 缓存属性。
    """
    from copiaclaw.knowledge.runtime import knowledge_base

    uid = getattr(context, "uid", None)
    if not uid:
        setattr(context, "_visible_knowledge_bases", [])
        return []

    summaries = await knowledge_base.get_databases_by_uid(str(uid))
    databases = [
        {
            "kb_id": summary.kb_id,
            "name": summary.name,
            "description": summary.description,
            "kb_type": summary.kb_type,
        }
        for summary in summaries
    ]
    enabled_knowledges = getattr(context, "knowledges", None)
    if enabled_knowledges is not None:
        enabled_ids = {str(value).strip() for value in enabled_knowledges if str(value).strip()}
        databases = [db for db in databases if str(db.get("kb_id") or "").strip() in enabled_ids]

    setattr(context, "_visible_knowledge_bases", databases)
    return databases
