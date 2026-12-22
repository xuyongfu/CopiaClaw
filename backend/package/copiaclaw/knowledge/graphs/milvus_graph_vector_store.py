"""知识图谱实体与关系三元组的 Milvus 向量存储封装。

每个知识库维护独立命名（{kb_id}_entity / {kb_id}_triple）的 Milvus 集合，使用独立连接 alias、
稠密向量与 BM25 稀疏字段，提供批量 upsert、按 ID 删除、向量检索与集合删除能力；同步 Milvus 操作通过线程卸载执行。
"""

from __future__ import annotations

import asyncio
import os
from functools import partial
from typing import Any

from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    Function,
    FunctionType,
    connections,
    db,
    utility,
)

from copiaclaw.knowledge.graphs.graph_utils import graph_entity_collection_name, graph_triple_collection_name
from copiaclaw.knowledge.implementations.milvus import (
    CONTENT_ANALYZER_PARAMS,
    CONTENT_SPARSE_FIELD,
    VECTOR_METRIC_TYPE,
    _run_milvus_query_io,
)
from copiaclaw.models.embed import select_embedding_model
from copiaclaw.models.providers.cache import model_cache
from copiaclaw.utils import hashstr, logger


class MilvusGraphVectorStore:
    """管理知识图谱向量集合的存储访问对象。

    构造时从 MILVUS_* 环境变量读取连接配置，并按 URI 哈希建立独立连接 alias；集合按知识库惰性创建，实例不缓存集合句柄。
    """

    def __init__(self):
        """读取 Milvus 环境变量并初始化图谱专用连接与数据库。"""
        self.milvus_token = os.getenv("MILVUS_TOKEN") or ""
        self.milvus_uri = os.getenv("MILVUS_URI") or "http://localhost:19530"
        self.milvus_db = os.getenv("MILVUS_DB") or "copiaclaw"
        self.connection_alias = f"milvus_graph_{hashstr(self.milvus_uri, 6)}"
        self._init_connection()

    def _init_connection(self) -> None:
        """确保独立连接 alias 已连接，并创建/切换到配置的 Milvus 数据库；数据库操作失败时告警并回退默认库。"""
        if not connections.has_connection(self.connection_alias):
            connections.connect(alias=self.connection_alias, uri=self.milvus_uri, token=self.milvus_token)
        try:
            if self.milvus_db not in db.list_database(using=self.connection_alias):
                db.create_database(self.milvus_db, using=self.connection_alias)
            db.using_database(self.milvus_db, using=self.connection_alias)
        except Exception as exc:
            logger.warning(f"Milvus graph database operation failed, using default: {exc}")

    async def upsert_graph_records(
        self,
        *,
        kb_id: str,
        embedding_model_spec: str,
        record_type: str,
        records: list[dict[str, Any]],
    ) -> None:
        """为知识库批量写入或更新图谱实体/三元组记录。

        空记录直接返回；校验嵌入模型为 embedding 类型后按 ``record_type`` 选择集合并批量编码 content，
        再在线程内 upsert。

        异常：
            ValueError: 嵌入模型不受支持或 record_type 不是 entity/triple。
        """
        if not records:
            return
        embedding_info = model_cache.get_model_info(embedding_model_spec)
        if not embedding_info or embedding_info.model_type != "embedding":
            raise ValueError(f"Unsupported embedding model: {embedding_model_spec}")

        if record_type == "entity":
            collection = await asyncio.to_thread(self._get_or_create_entity_collection, kb_id, embedding_info)
        elif record_type == "triple":
            collection = await asyncio.to_thread(self._get_or_create_triple_collection, kb_id, embedding_info)
        else:
            raise ValueError(f"Unsupported graph vector record type: {record_type}")

        embed = self._get_embedding_function(embedding_model_spec)
        embeddings = await embed([record["content"] for record in records])
        if record_type == "entity":
            await asyncio.to_thread(self._upsert_entities, collection, records, embeddings)
        else:
            await asyncio.to_thread(self._upsert_triples, collection, records, embeddings)

    async def delete_graph_records(self, kb_id: str, *, entity_ids: list[str], triple_ids: list[str]) -> None:
        """并发删除知识库下的实体与三元组向量记录；对应 ID 列表为空时跳过该集合。"""
        tasks = []
        if entity_ids:
            tasks.append(asyncio.to_thread(self._delete_ids, graph_entity_collection_name(kb_id), entity_ids))
        if triple_ids:
            tasks.append(asyncio.to_thread(self._delete_ids, graph_triple_collection_name(kb_id), triple_ids))
        if tasks:
            await asyncio.gather(*tasks)

    async def search_entities(
        self,
        *,
        kb_id: str,
        query_text: str,
        embedding_model_spec: str,
        top_k: int,
    ) -> list[dict[str, Any]]:
        """在知识库实体集合中按查询文本向量检索 top_k 条记录（返回 id、content、score）；集合不存在时返回空列表。"""
        collection_name = graph_entity_collection_name(kb_id)
        has_collection = await _run_milvus_query_io(
            utility.has_collection, collection_name, using=self.connection_alias
        )
        if not has_collection:
            return []
        return await self._search_graph_collection(
            collection_name=collection_name,
            query_text=query_text,
            embedding_model_spec=embedding_model_spec,
            top_k=top_k,
            output_fields=["id", "content"],
        )

    async def search_triples(
        self,
        *,
        kb_id: str,
        query_text: str,
        embedding_model_spec: str,
        top_k: int,
    ) -> list[dict[str, Any]]:
        """在知识库三元组集合中按查询文本向量检索 top_k 条记录（返回 id、content、source_id、target_id、score）
        ；集合不存在时返回空列表。"""
        collection_name = graph_triple_collection_name(kb_id)
        has_collection = await _run_milvus_query_io(
            utility.has_collection, collection_name, using=self.connection_alias
        )
        if not has_collection:
            return []
        return await self._search_graph_collection(
            collection_name=collection_name,
            query_text=query_text,
            embedding_model_spec=embedding_model_spec,
            top_k=top_k,
            output_fields=["id", "content", "source_id", "target_id"],
        )

    def drop_graph_collections(self, kb_id: str) -> None:
        """删除知识库对应的实体与三元组集合；单个集合不存在或删除失败仅记录日志并继续。"""
        for collection_name in [graph_entity_collection_name(kb_id), graph_triple_collection_name(kb_id)]:
            try:
                if utility.has_collection(collection_name, using=self.connection_alias):
                    utility.drop_collection(collection_name, using=self.connection_alias)
                    logger.info(f"Dropped Milvus graph collection {collection_name}")
            except Exception as exc:
                logger.error(f"Failed to drop Milvus graph collection {collection_name}: {exc}")

    def _get_embedding_function(self, embedding_model_spec: str):
        """按模型规格构建文本批量编码函数（绑定模型 batch_size）。"""
        model = select_embedding_model(embedding_model_spec)
        batch_size = int(getattr(model, "batch_size", 40) or 40)
        return partial(model.abatch_encode, batch_size=batch_size)

    async def _search_graph_collection(
        self,
        *,
        collection_name: str,
        query_text: str,
        embedding_model_spec: str,
        top_k: int,
        output_fields: list[str],
    ) -> list[dict[str, Any]]:
        """对指定图集合执行向量检索：``top_k`` 非正时返回空列表，否则嵌入查询文本后经 Milvus IO 卸载线程查询。"""
        if top_k <= 0:
            return []
        embed = self._get_embedding_function(embedding_model_spec)
        query_embedding = await embed([query_text])
        return await _run_milvus_query_io(
            self._search_graph_collection_sync,
            collection_name,
            query_embedding,
            max(top_k, 1),
            output_fields,
        )

    def _search_graph_collection_sync(
        self,
        collection_name: str,
        query_embedding: list,
        top_k: int,
        output_fields: list[str],
    ) -> list[dict[str, Any]]:
        """同步加载指定集合后执行向量检索（供线程卸载调用）。"""
        collection = Collection(name=collection_name, using=self.connection_alias)
        collection.load()
        return self._search_loaded_collection(collection, query_embedding, top_k, output_fields)

    def _search_loaded_collection(
        self,
        collection: Collection,
        query_embedding: list,
        top_k: int,
        output_fields: list[str],
    ) -> list[dict[str, Any]]:
        """在已加载集合上执行 ANN 检索，按 output_fields 提取字段并附带命中距离作为 score。"""
        results = collection.search(
            data=query_embedding,
            anns_field="embedding",
            param={"metric_type": VECTOR_METRIC_TYPE, "params": {"nprobe": 10}},
            limit=top_k,
            output_fields=output_fields,
        )
        if not results or not results[0]:
            return []

        records = []
        for hit in results[0]:
            entity = hit.entity
            record = {field: entity.get(field) for field in output_fields}
            record["score"] = float(hit.distance or 0.0)
            records.append(record)
        return records

    def _get_or_create_entity_collection(self, kb_id: str, embedding_info: Any) -> Collection:
        """获取或创建知识库实体集合，定义 id、content、稠密向量与 BM25 稀疏字段。"""
        collection_name = graph_entity_collection_name(kb_id)
        fields = [
            FieldSchema(name="id", dtype=DataType.VARCHAR, max_length=100, is_primary=True),
            FieldSchema(
                name="content",
                dtype=DataType.VARCHAR,
                max_length=65535,
                enable_analyzer=True,
                analyzer_params=CONTENT_ANALYZER_PARAMS,
            ),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=embedding_info.dimension or 1024),
            FieldSchema(name=CONTENT_SPARSE_FIELD, dtype=DataType.SPARSE_FLOAT_VECTOR),
        ]
        return self._get_or_create_collection(collection_name, fields, embedding_info)

    def _get_or_create_triple_collection(self, kb_id: str, embedding_info: Any) -> Collection:
        """获取或创建知识库三元组集合，定义 id、content、source_id、target_id、稠密向量与 BM25 稀疏字段。"""
        collection_name = graph_triple_collection_name(kb_id)
        fields = [
            FieldSchema(name="id", dtype=DataType.VARCHAR, max_length=100, is_primary=True),
            FieldSchema(
                name="content",
                dtype=DataType.VARCHAR,
                max_length=65535,
                enable_analyzer=True,
                analyzer_params=CONTENT_ANALYZER_PARAMS,
            ),
            FieldSchema(name="source_id", dtype=DataType.VARCHAR, max_length=100),
            FieldSchema(name="target_id", dtype=DataType.VARCHAR, max_length=100),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=embedding_info.dimension or 1024),
            FieldSchema(name=CONTENT_SPARSE_FIELD, dtype=DataType.SPARSE_FLOAT_VECTOR),
        ]
        return self._get_or_create_collection(collection_name, fields, embedding_info)

    def _get_or_create_collection(
        self, collection_name: str, fields: list[FieldSchema], embedding_info: Any
    ) -> Collection:
        """集合存在则直接返回；否则附带 content_bm25 函数创建集合以及稠密向量与 BM25 稀疏索引。"""
        if utility.has_collection(collection_name, using=self.connection_alias):
            return Collection(name=collection_name, using=self.connection_alias)

        bm25_function = Function(
            name="content_bm25",
            input_field_names=["content"],
            output_field_names=[CONTENT_SPARSE_FIELD],
            function_type=FunctionType.BM25,
        )
        schema = CollectionSchema(
            fields=fields,
            description=f"Knowledge graph collection {collection_name} using {embedding_info.model_id}",
            functions=[bm25_function],
        )
        collection = Collection(name=collection_name, schema=schema, using=self.connection_alias)
        collection.create_index(
            "embedding", {"metric_type": VECTOR_METRIC_TYPE, "index_type": "IVF_FLAT", "params": {"nlist": 1024}}
        )
        collection.create_index(
            CONTENT_SPARSE_FIELD,
            {
                "metric_type": "BM25",
                "index_type": "SPARSE_INVERTED_INDEX",
                "params": {"inverted_index_algo": "DAAT_MAXSCORE"},
            },
        )
        return collection

    def _upsert_entities(self, collection: Collection, records: list[dict[str, Any]], embeddings: list) -> None:
        """按 id、content、embedding 列顺序 upsert 实体记录。"""
        collection.upsert(
            [
                [record["id"] for record in records],
                [record["content"] for record in records],
                embeddings,
            ]
        )

    def _upsert_triples(self, collection: Collection, records: list[dict[str, Any]], embeddings: list) -> None:
        """按 id、content、source_id、target_id、embedding 列顺序 upsert 三元组记录。"""
        collection.upsert(
            [
                [record["id"] for record in records],
                [record["content"] for record in records],
                [record["source_id"] for record in records],
                [record["target_id"] for record in records],
                embeddings,
            ]
        )

    def _delete_ids(self, collection_name: str, ids: list[str]) -> None:
        """集合存在时按每批 1000 个 ID 分批删除记录；集合不存在则跳过。"""
        if not utility.has_collection(collection_name, using=self.connection_alias):
            return
        collection = Collection(name=collection_name, using=self.connection_alias)
        for start in range(0, len(ids), 1000):
            batch = ids[start : start + 1000]
            quoted_ids = ", ".join(f'"{item}"' for item in batch)
            collection.delete(expr=f"id in [{quoted_ids}]")
