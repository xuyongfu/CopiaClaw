"""知识库配置数据访问层：读写 KnowledgeBase 并维护 KB 配置缓存一致性。"""

from __future__ import annotations

from typing import Any

from sqlalchemy import func, select

from copiaclaw.knowledge.cache import cache_kb_config, delete_cached_kb_config, kb_config_cache_lock
from copiaclaw.storage.postgres.manager import pg_manager
from copiaclaw.storage.postgres.models_knowledge import KnowledgeBase


class KnowledgeBaseRepository:
    """封装知识库配置的查询与写入，并在写路径维护 KB 配置缓存与并发锁。"""

    async def count_by_type(self) -> list[tuple[str, int]]:
        """按知识库类型聚合数量。"""
        async with pg_manager.get_async_session_context() as session:
            result = await session.execute(
                select(KnowledgeBase.kb_type, func.count(KnowledgeBase.id)).group_by(KnowledgeBase.kb_type)
            )
            return [(str(kb_type or "unknown"), int(count or 0)) for kb_type, count in result.all()]

    async def get_all(self) -> list[KnowledgeBase]:
        """读取全部知识库配置。"""
        async with pg_manager.get_async_session_context() as session:
            result = await session.execute(select(KnowledgeBase))
            return list(result.scalars().all())

    async def get_by_kb_id(self, kb_id: str) -> KnowledgeBase | None:
        """按 kb_id 读取知识库配置。"""
        async with pg_manager.get_async_session_context() as session:
            result = await session.execute(select(KnowledgeBase).where(KnowledgeBase.kb_id == kb_id))
            return result.scalar_one_or_none()

    async def create(self, data: dict[str, Any]) -> KnowledgeBase:
        """创建知识库配置并写入配置缓存。"""
        kb = KnowledgeBase(**data)
        async with pg_manager.get_async_session_context() as session:
            session.add(kb)
        await cache_kb_config(kb)
        return kb

    async def update(self, kb_id: str, data: dict[str, Any]) -> KnowledgeBase | None:
        """在缓存锁内先失效旧缓存再更新知识库字段，返回更新后的记录；不存在返回 None。"""
        async with kb_config_cache_lock(kb_id):
            # 先可靠清除旧值；失败时不进入数据库事务。
            await delete_cached_kb_config(kb_id)
            async with pg_manager.get_async_session_context() as session:
                result = await session.execute(select(KnowledgeBase).where(KnowledgeBase.kb_id == kb_id))
                kb = result.scalar_one_or_none()
                if kb is None:
                    return None
                for key, value in data.items():
                    setattr(kb, key, value)
            return kb

    async def merge_query_params_options(self, kb_id: str, params: dict[str, Any]) -> KnowledgeBase | None:
        """在行锁内合并知识库查询参数，避免并发部分更新互相覆盖。"""
        async with kb_config_cache_lock(kb_id):
            await delete_cached_kb_config(kb_id)
            async with pg_manager.get_async_session_context() as session:
                statement = select(KnowledgeBase).where(KnowledgeBase.kb_id == kb_id).with_for_update()
                result = await session.execute(statement)
                kb = result.scalar_one_or_none()
                if kb is None:
                    return None

                query_params = dict(kb.query_params or {})
                options = dict(query_params.get("options") or {})
                options.update(params)
                query_params["options"] = options
                kb.query_params = query_params
            return kb

    async def refresh_stats(self, kb_id: str) -> KnowledgeBase | None:
        """在行锁内从文件聚合刷新统计，保留其他附加参数。"""
        from copiaclaw.repositories.knowledge_file_repository import KnowledgeFileRepository

        async with kb_config_cache_lock(kb_id):
            async with pg_manager.get_async_session_context() as session:
                statement = select(KnowledgeBase).where(KnowledgeBase.kb_id == kb_id).with_for_update()
                result = await session.execute(statement)
                kb = result.scalar_one_or_none()
                if kb is None:
                    return None

                # 聚合必须在取得行锁后执行，避免较早的快照晚写覆盖新结果。
                stats = await KnowledgeFileRepository().query_kb_file_stats(kb_id, session=session)
                additional_params = dict(kb.additional_params or {})
                additional_params["stats"] = stats
                kb.additional_params = additional_params
            return kb

    async def delete(self, kb_id: str) -> None:
        """在缓存锁内失效缓存并删除知识库；不存在时无操作。"""
        async with kb_config_cache_lock(kb_id):
            await delete_cached_kb_config(kb_id)
            async with pg_manager.get_async_session_context() as session:
                result = await session.execute(select(KnowledgeBase).where(KnowledgeBase.kb_id == kb_id))
                kb = result.scalar_one_or_none()
                if kb is not None:
                    await session.delete(kb)
