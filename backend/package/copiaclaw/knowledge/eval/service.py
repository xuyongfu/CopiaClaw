"""RAG 评估数据集与评估运行的应用服务。

负责评估数据集的上传/生成/导出/恢复，以及评估运行（EvaluationRun）的创建、任务执行、结果查询与删除；
数据集生成和评估执行均以 Durable Task（TaskContext）驱动，状态经 PostgreSQL 事务持久化，
并通过 tasker 发布后台任务。
"""

import asyncio
import json
import os
import re
import uuid
from datetime import UTC, timedelta
from typing import Any

from sqlalchemy import select

from copiaclaw.knowledge.eval.benchmark_generation import (
    dump_benchmark_item,
    iter_generated_benchmark_items,
    normalize_generation_concurrency_count,
)
from copiaclaw.knowledge.eval.evaluator import aggregate_metrics, evaluate_question
from copiaclaw.knowledge.runtime import knowledge_base as kb_manager
from copiaclaw.models import select_model
from copiaclaw.repositories.evaluation_repository import EvaluationRepository
from copiaclaw.repositories.knowledge_base_repository import KnowledgeBaseRepository
from copiaclaw.repositories.knowledge_chunk_repository import KnowledgeChunkRepository
from copiaclaw.repositories.task_repository import TaskRepository
from copiaclaw.services.task_service import TaskContext, tasker
from copiaclaw.storage.postgres.manager import pg_manager
from copiaclaw.storage.postgres.models_knowledge import EvaluationDataset, EvaluationRun
from copiaclaw.utils import logger
from copiaclaw.utils.datetime_utils import coerce_any_to_utc_datetime, format_utc_datetime, utc_now, utc_now_naive

DATASET_PERSIST_BATCH_SIZE = max(1, int(os.getenv("COPIACLAW_DATASET_PERSIST_BATCH_SIZE") or 1))
_TASK_NOT_LOADED = object()


class _DatasetAlreadyCompleted(RuntimeError):
    """并发 resume 取得行锁时数据集已经完成。"""


def build_evaluation_run_name(started_at=None, hash_value: str | None = None) -> str:
    """生成 eval-<日期>-<6位十六进制> 形式的评估运行名称；hash 不足 6 位时用随机值补齐。"""
    date_part = (started_at or utc_now_naive()).strftime("%Y%m%d")
    hash_part = re.sub(r"[^a-fA-F0-9]", "", hash_value or uuid.uuid4().hex).lower()[:6]
    if len(hash_part) < 6:
        hash_part = (hash_part + uuid.uuid4().hex)[:6]
    return f"eval-{date_part}-{hash_part}"


class EvaluationService:
    """RAG评估服务"""

    def __init__(self):
        """初始化评估服务使用的各仓储依赖。"""
        self.eval_repo = EvaluationRepository()
        self.kb_repo = KnowledgeBaseRepository()
        self.chunk_repo = KnowledgeChunkRepository()
        self.task_repo = TaskRepository()

    def _dataset_to_dict(self, row) -> dict[str, Any]:
        """将数据集 ORM 行序列化为接口返回字典。"""
        return {
            "id": row.dataset_id,
            "dataset_id": row.dataset_id,
            "name": row.name,
            "description": row.description,
            "kb_id": row.kb_id,
            "item_count": row.item_count,
            "has_gold_chunks": row.has_gold_chunks,
            "has_gold_answers": row.has_gold_answers,
            "build_metadata": row.build_metadata or {},
            "created_by": row.created_by,
            "created_at": format_utc_datetime(row.created_at),
            "updated_at": format_utc_datetime(row.updated_at),
        }

    def _dataset_item_to_dict(self, item) -> dict[str, Any]:
        """将数据集题目行序列化为接口返回字典，空金标字段归一化为空列表。"""
        return {
            "item_id": item.item_id,
            "item_index": item.item_index,
            "query": item.query_text,
            "gold_chunk_ids": item.gold_chunk_ids or [],
            "gold_answer": item.gold_answer,
        }

    def _run_item_to_dict(self, item) -> dict[str, Any]:
        """将评估运行题目结果行序列化为接口返回字典。"""
        return {
            "item_index": item.item_index,
            "query": item.query_text,
            "gold_chunk_ids": item.gold_chunk_ids,
            "gold_answer": item.gold_answer,
            "generated_answer": item.generated_answer,
            "retrieved_chunks": item.retrieved_chunks,
            "metrics": item.metrics or {},
        }

    def _matches_result_filter(self, item, result_filter: str) -> bool:
        """判断评估结果是否符合指定筛选条件。"""
        if result_filter == "all":
            return True

        metrics = item.metrics or {}
        answer_error = metrics.get("score", 1.0) <= 0.5
        if result_filter == "answer_errors":
            return answer_error
        if result_filter == "legacy_errors":
            return answer_error or any(metrics.get(key, 1.0) < 0.3 for key in metrics if key.startswith("recall@"))

        return answer_error or metrics.get("recall@10", 1.0) < 1

    def _normalize_run_name(self, name: str | None, run_id: str) -> str:
        """规范化运行名称：优先使用去空白后的自定义名称，否则由 run_id 生成默认名。"""
        run_name = (name or "").strip()
        if run_name:
            return run_name
        return build_evaluation_run_name(hash_value=run_id.removeprefix("run_"))

    def _run_name_from_row(self, row) -> str:
        """从运行记录推导展示名称，缺失名称时按开始时间与 run_id 生成默认名。"""
        name = (getattr(row, "name", None) or "").strip()
        if name:
            return name
        return build_evaluation_run_name(row.started_at, hash_value=row.run_id.removeprefix("run_"))

    async def _sync_dataset_build_metadata(self, row) -> None:
        """将关联的 dataset_generation 任务状态投影到自动生成数据集的 build_metadata。

        仅对 source=generated 且状态为 pending/running 的数据集同步；优先按记录的 task_id 查询任务，
        否则按 payload 中的 dataset_id 查找进行中任务；任务不存在时将数据集标记为 failed，
        状态变化时写回数据库并更新行对象。
        """
        metadata = dict(row.build_metadata or {})
        if metadata.get("source") != "generated" or metadata.get("status") not in {"pending", "running"}:
            return

        task_id = metadata.get("task_id")
        task = await self.task_repo.get_by_id(task_id) if task_id else None
        if task is None and not task_id:
            task = await tasker.find_task_by_payload(
                task_type="dataset_generation",
                payload_match={"dataset_id": row.dataset_id},
                statuses={"pending", "running"},
            )
            if task is not None:
                task_id = task.id
                metadata["task_id"] = task_id
        if task is None and not task_id:
            return
        if task is None:
            metadata.pop("progress", None)
            metadata.update(status="failed", message="生成任务不存在")
        elif task.status == "success":
            metadata.update(status="completed", progress=100, message=task.message or "完成")
        elif task.status in {"failed", "cancelled"}:
            metadata.pop("progress", None)
            metadata.update(status="failed", message=task.error or task.message or "生成任务失败")
        else:
            metadata.update(status=task.status, progress=task.progress, message=task.message)

        if metadata != (row.build_metadata or {}):
            await self.eval_repo.update_dataset(row.dataset_id, {"build_metadata": metadata})
            row.build_metadata = metadata

    async def _sync_evaluation_run(self, row, task: Any = _TASK_NOT_LOADED):
        """把 Durable Task 终态投影到单条 EvaluationRun。"""
        if row.status != "running":
            return None
        if task is _TASK_NOT_LOADED:
            task = await self.task_repo.find_latest_by_payload(
                task_type="rag_evaluation",
                payload_match={"run_id": row.run_id},
            )

        error = None
        completed_at = None
        if task is not None and task.status in {"failed", "cancelled"}:
            error = task.error or task.message or "评估任务失败"
            completed_at = task.completed_at or utc_now()
            if completed_at.tzinfo is None:
                completed_at = completed_at.replace(tzinfo=UTC)
        elif (
            task is None
            and row.started_at
            and coerce_any_to_utc_datetime(row.started_at).replace(tzinfo=None) < utc_now_naive() - timedelta(minutes=1)
        ):
            error = "评估任务提交中断"
            completed_at = utc_now()

        if error is not None:
            await self.eval_repo.update_run(
                row.run_id,
                {"status": "failed", "metrics": {"error": error}, "completed_at": completed_at},
            )
            row.status = "failed"
            row.metrics = {"error": error}
            row.completed_at = completed_at
        return task

    def _build_dataset_items(
        self, dataset_id: str, kb_id: str, questions: list[dict[str, Any]], start_index: int = 0
    ) -> list[dict[str, Any]]:
        """将题目字典列表转换为待持久化的数据集题目行，item_index 从 ``start_index`` 连续编号。"""
        return [
            {
                "item_id": f"dataset_item_{uuid.uuid4().hex[:12]}",
                "dataset_id": dataset_id,
                "kb_id": kb_id,
                "item_index": start_index + index,
                "query_text": item["query"],
                "gold_chunk_ids": item.get("gold_chunk_ids") or [],
                "gold_answer": item.get("gold_answer"),
            }
            for index, item in enumerate(questions)
        ]

    def _build_jsonl_content(self, items: list[Any]) -> str:
        """将数据集题目列表序列化为 JSONL 文本，省略空的金标字段，非空内容以换行结尾。"""
        lines = []
        for item in items:
            payload = {"query": item.query_text}
            if item.gold_chunk_ids:
                payload["gold_chunk_ids"] = item.gold_chunk_ids
            if item.gold_answer:
                payload["gold_answer"] = item.gold_answer
            lines.append(dump_benchmark_item(payload).rstrip("\n"))
        return "\n".join(lines) + ("\n" if lines else "")

    def _safe_jsonl_filename(self, name: str | None, fallback: str) -> str:
        """清理导出文件名中的非法字符，空名或特殊路径名回退到 fallback，并确保 .jsonl 后缀。"""
        filename = (name or "").strip() or fallback
        filename = re.sub(r"[\\/:*?\"<>|]+", "_", filename).strip()
        if not filename or filename in {".", ".."}:
            filename = fallback
        return filename if filename.endswith(".jsonl") else f"{filename}.jsonl"

    def _parse_jsonl_questions(self, file_content: bytes) -> tuple[list[dict[str, Any]], bool, bool]:
        """解析 UTF-8 JSONL 题目文件，校验每行 JSON 与必需 query 字段。

        返回值：
            (题目列表, 是否含 gold_chunk_ids, 是否含 gold_answer)。

        异常：
            ValueError: 行 JSON 非法、缺少 query 或没有任何有效题目。
        """
        questions = []
        has_gold_chunks = False
        has_gold_answers = False
        content = file_content.decode("utf-8")

        for line_num, line in enumerate(content.strip().split("\n"), 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"第{line_num}行JSON格式错误: {str(e)}")
            if "query" not in item:
                raise ValueError(f"第{line_num}行缺少必需的'query'字段")
            if item.get("gold_chunk_ids"):
                has_gold_chunks = True
            if item.get("gold_answer"):
                has_gold_answers = True
            questions.append(item)

        if not questions:
            raise ValueError("文件中没有有效的问题数据")
        return questions, has_gold_chunks, has_gold_answers

    async def upload_dataset(
        self, kb_id: str, file_content: bytes, filename: str, name: str, description: str, created_by: str
    ) -> dict[str, Any]:
        """解析上传的 JSONL 并原子创建数据集及其题目行，返回数据集字典；失败时记录日志并重新抛出。"""
        try:
            questions, has_gold_chunks, has_gold_answers = self._parse_jsonl_questions(file_content)
            dataset_id = f"dataset_{uuid.uuid4().hex[:8]}"
            dataset_name = name.strip() or filename or dataset_id

            row = await self.eval_repo.create_dataset_with_items(
                {
                    "dataset_id": dataset_id,
                    "kb_id": kb_id,
                    "name": dataset_name,
                    "description": description,
                    "item_count": len(questions),
                    "has_gold_chunks": has_gold_chunks,
                    "has_gold_answers": has_gold_answers,
                    "build_metadata": {
                        "source": "upload",
                        "status": "completed",
                        "progress": 100,
                        "filename": filename,
                    },
                    "created_by": created_by,
                },
                self._build_dataset_items(dataset_id, kb_id, questions),
            )
            return self._dataset_to_dict(row)
        except Exception as e:
            logger.error(f"上传评估数据集失败: {e}")
            raise

    async def list_datasets(self, kb_id: str) -> list[dict[str, Any]]:
        """列出知识库下所有评估数据集，并同步自动生成数据集的构建状态。"""
        try:
            rows = await self.eval_repo.list_datasets(kb_id)
            for row in rows:
                await self._sync_dataset_build_metadata(row)
            return [self._dataset_to_dict(row) for row in rows]
        except Exception as e:
            logger.error(f"获取评估数据集列表失败: {e}")
            raise

    async def get_dataset_detail(
        self, kb_id: str, dataset_id: str, page: int = 1, page_size: int = 10
    ) -> dict[str, Any]:
        """分页获取知识库内数据集详情及题目列表，并同步构建状态；数据集未完成/失败状态不可查看，
        失败或无权限时抛出 ValueError。"""
        try:
            row = await self.eval_repo.get_dataset(dataset_id)
            if row is None or row.kb_id != kb_id:
                raise ValueError("Dataset not found")
            await self._sync_dataset_build_metadata(row)
            if (row.build_metadata or {}).get("status", "completed") not in {"completed", "failed"}:
                raise ValueError("Dataset is not ready")

            total_items = await self.eval_repo.count_dataset_items(dataset_id)
            items = await self.eval_repo.list_dataset_items(dataset_id, (page - 1) * page_size, page_size)
            total_pages = (total_items + page_size - 1) // page_size
            data = self._dataset_to_dict(row)
            data.update(
                {
                    "items": [self._dataset_item_to_dict(item) for item in items],
                    "pagination": {
                        "current_page": page,
                        "page_size": page_size,
                        "total_items": total_items,
                        "total_pages": total_pages,
                        "has_next": page < total_pages,
                        "has_prev": page > 1,
                    },
                }
            )
            return data
        except Exception as e:
            logger.error(f"获取评估数据集详情失败: {e}")
            raise

    async def export_dataset_jsonl(self, dataset_id: str) -> dict[str, str]:
        """导出已完成的数据集为 JSONL，返回文件名与文本内容；数据集不存在或未完成时抛出 ValueError。"""
        row = await self.eval_repo.get_dataset(dataset_id)
        if row is None:
            raise ValueError("Dataset not found")
        await self._sync_dataset_build_metadata(row)
        if (row.build_metadata or {}).get("status", "completed") != "completed":
            raise ValueError("Dataset is not ready")
        items = await self.eval_repo.list_all_dataset_items(dataset_id)
        return {
            "filename": self._safe_jsonl_filename(row.name, row.dataset_id),
            "content": self._build_jsonl_content(items),
        }

    async def delete_dataset(self, dataset_id: str) -> None:
        """删除指定数据集；不存在时抛出 ValueError，异常时记录日志并重新抛出。"""
        try:
            row = await self.eval_repo.get_dataset(dataset_id)
            if row is None:
                raise ValueError("Dataset not found")
            await self.eval_repo.delete_dataset(dataset_id)
            logger.info(f"成功删除评估数据集: {dataset_id}")
        except Exception as e:
            logger.error(f"删除评估数据集失败: {e}")
            raise

    async def resume_dataset_generation(self, kb_id: str, dataset_id: str, created_by: str) -> dict[str, Any]:
        """恢复中断的自动数据集生成：校验来源与生成参数，已生成足量时直接标记完成。

        否则创建或复用唯一区分 payload 的 dataset_generation 任务，并在同一事务内将任务挂到数据集上；
        仅新创建任务时发布执行。返回值中的 message 说明完成/复用/恢复状态。
        """
        row = await self.eval_repo.get_dataset(dataset_id)
        if row is None or row.kb_id != kb_id:
            raise ValueError("Dataset not found")
        metadata = dict(row.build_metadata or {})
        if metadata.get("source") != "generated":
            raise ValueError("只能恢复自动生成的数据集")
        params = metadata.get("params") or {}
        if not params:
            raise ValueError("数据集缺少生成参数")

        existing_count = await self.eval_repo.count_dataset_items(dataset_id)
        total_count = int(params.get("count", 0))
        if existing_count >= total_count:
            metadata.update(status="completed", progress=100, message="完成")
            await self.eval_repo.update_dataset(
                dataset_id,
                {"item_count": existing_count, "build_metadata": metadata},
            )
            return {"dataset_id": dataset_id, "message": "数据集已完成生成"}

        payload = {
            "dataset_id": dataset_id,
            "kb_id": kb_id,
            "created_by": created_by,
            "name": row.name,
            "description": row.description,
            "count": total_count,
            "neighbors_count": int(params.get("neighbors_count", 1)),
            "concurrency_count": int(params.get("concurrency_count", 10)),
            "llm_model_spec": params.get("llm_model_spec"),
            "generation_mode": params.get("generation_mode", "vector"),
            "graph_expand_top_k": int(params.get("graph_expand_top_k", 1)),
        }
        try:
            async with pg_manager.get_async_session_context() as session:
                task, created = await tasker.create_unique_in_session(
                    session,
                    name="继续生成评估数据集",
                    task_type="dataset_generation",
                    payload=payload,
                    payload_match={"dataset_id": dataset_id},
                )
                attached = await self.eval_repo.attach_dataset_generation_task_in_session(session, dataset_id, task.id)
                if attached is None:
                    raise ValueError("Dataset not found")
                attached_metadata = attached.build_metadata or {}
                if attached_metadata.get("status") == "completed" and attached_metadata.get("task_id") != task.id:
                    raise _DatasetAlreadyCompleted
        except _DatasetAlreadyCompleted:
            return {"dataset_id": dataset_id, "message": "数据集已完成生成"}
        if created:
            await tasker.publish(task)
        if not created:
            return {
                "dataset_id": dataset_id,
                "task_id": task.id,
                "message": "已有进行中的生成任务",
            }
        return {
            "dataset_id": dataset_id,
            "task_id": task.id,
            "message": "评估数据集生成任务已恢复",
        }

    async def generate_dataset(
        self,
        kb_id: str,
        name: str,
        description: str,
        count: int,
        neighbors_count: int,
        concurrency_count: int,
        llm_model_spec: str,
        generation_mode: str = "vector",
        graph_expand_top_k: int = 1,
        created_by: str = "system",
    ) -> dict[str, Any]:
        """提交自动生成评估数据集的后台任务。

        归一化并发数与图扩展参数，校验生成方式及图索引可用性；在同一事务内创建 dataset_generation 任务与 pending
        数据集记录，提交后发布任务并返回 dataset_id/task_id。
        不支持的生成方式或知识库未完成图索引时抛出 ValueError。
        """
        dataset_id = f"dataset_{uuid.uuid4().hex[:8]}"
        count = int(count)
        neighbors_count = int(neighbors_count)
        concurrency_count = normalize_generation_concurrency_count(concurrency_count)
        graph_expand_top_k = min(max(1, int(graph_expand_top_k)), 3)
        if generation_mode not in {"vector", "graph_enhanced"}:
            raise ValueError("不支持的评估基准生成方式")
        if generation_mode == "graph_enhanced":
            indexed_count = await self.chunk_repo.count_graph_indexed_by_kb_id(kb_id)
            if indexed_count <= 0:
                raise ValueError("当前知识库尚未完成图索引，无法使用图增强构建")
        generation_params = {
            "count": count,
            "neighbors_count": neighbors_count,
            "concurrency_count": concurrency_count,
            "llm_model_spec": llm_model_spec,
            "generation_mode": generation_mode,
            "graph_expand_top_k": graph_expand_top_k,
        }
        build_metadata = {
            "source": "generated",
            "status": "pending",
            "progress": 0,
            "params": generation_params,
        }
        task_payload = {
            "dataset_id": dataset_id,
            "kb_id": kb_id,
            "created_by": created_by,
            "name": name,
            "description": description,
            **generation_params,
        }
        async with pg_manager.get_async_session_context() as session:
            task = await tasker.create_in_session(
                session,
                name="生成评估数据集",
                task_type="dataset_generation",
                payload=task_payload,
                payload_match={"dataset_id": dataset_id},
            )
            build_metadata["task_id"] = task.id
            await self.eval_repo.create_dataset_in_session(
                session,
                {
                    "dataset_id": dataset_id,
                    "kb_id": kb_id,
                    "name": name,
                    "description": description,
                    "item_count": 0,
                    "has_gold_chunks": True,
                    "has_gold_answers": True,
                    "build_metadata": build_metadata,
                    "created_by": created_by,
                },
            )
        await tasker.publish(task)
        return {"dataset_id": dataset_id, "task_id": task.id, "message": "评估数据集生成任务已提交"}

    async def _generate_dataset_task(self, context: TaskContext):
        """dataset_generation 任务的执行 Handler：从已有题目数续跑并流式生成剩余题目。

        通过 ``iter_generated_benchmark_items`` 获取题目，按 ``DATASET_PERSIST_BATCH_SIZE``
        缓冲并借助所属事务批量写入；持续更新任务进度与 build_metadata，仅支持 milvus 类型知识库，
        最终返回完成结果供 Task 提交事务落库。异常或取消时尽力刷写缓冲后重新抛出（lease_lost 除外）。
        """
        await context.set_progress(0, "初始化")
        payload = context.payload

        dataset_id = payload.get("dataset_id")
        kb_id = payload.get("kb_id")
        total_count = int(payload.get("count", 10))
        neighbors_count = int(payload.get("neighbors_count", 1))
        concurrency_count = normalize_generation_concurrency_count(payload.get("concurrency_count"))
        llm_model_spec = payload.get("llm_model_spec")
        generation_mode = payload.get("generation_mode") or "vector"
        graph_expand_top_k = min(max(1, int(payload.get("graph_expand_top_k", 1))), 3)
        generation_params = {
            "count": total_count,
            "neighbors_count": neighbors_count,
            "concurrency_count": concurrency_count,
            "llm_model_spec": llm_model_spec,
            "generation_mode": generation_mode,
            "graph_expand_top_k": graph_expand_top_k,
        }

        existing_count = await self.eval_repo.count_dataset_items(dataset_id)
        if existing_count >= total_count:
            completed_metadata = {
                "source": "generated",
                "status": "completed",
                "progress": 100,
                "task_id": context.task_id,
                "params": generation_params,
            }
            await context.set_progress(100, "完成")
            return {
                "dataset_id": dataset_id,
                "item_count": existing_count,
                "build_metadata": completed_metadata,
            }

        remaining_count = total_count - existing_count
        start_index = existing_count

        build_metadata = {
            "source": "generated",
            "status": "running",
            "progress": int(99 * existing_count / total_count),
            "task_id": context.task_id,
            "params": generation_params,
        }

        async def persist_build_metadata(**updates) -> None:
            """合并更新内存中的 build_metadata，并通过所属事务持久化到数据集行。"""
            build_metadata.update(updates)

            async def operation(session, _task_record) -> None:
                """事务内更新数据集的 build_metadata；数据集不存在时抛出 ValueError。"""
                record = await self.eval_repo.update_dataset_in_session(
                    session,
                    dataset_id,
                    {"build_metadata": build_metadata},
                )
                if record is None:
                    raise ValueError("Dataset not found")

            await context.run_owned_transaction(operation)

        await persist_build_metadata()

        async def report_progress(progress: float, message: str | None = None) -> None:
            """上报任务进度，并把取整后的进度与消息同步写入 build_metadata。"""
            await context.set_progress(progress, message)
            await persist_build_metadata(
                progress=max(0, min(round(progress), 100)),
                message=message or build_metadata.get("message", ""),
            )

        batch_size = DATASET_PERSIST_BATCH_SIZE
        buffer: list[dict[str, Any]] = []

        async def flush_items() -> None:
            """将缓冲中的题目批量写入数据集并推进 item_count 与 start_index；缓冲为空时直接返回。"""
            if not buffer:
                return
            nonlocal start_index
            items = self._build_dataset_items(dataset_id, kb_id, buffer, start_index)
            next_index = start_index + len(items)

            async def operation(session, _task_record) -> None:
                """事务内写入本批数据集题目并更新 item_count；数据集不存在时抛出 ValueError。"""
                await self.eval_repo.add_dataset_items_in_session(session, items)
                record = await self.eval_repo.update_dataset_in_session(
                    session,
                    dataset_id,
                    {"item_count": next_index},
                )
                if record is None:
                    raise ValueError("Dataset not found")

            await context.run_owned_transaction(operation)
            start_index = next_index
            buffer.clear()

        async def flush_items_best_effort() -> None:
            """尽力刷写缓冲题目，失败仅记录异常日志而不向外抛出。"""
            try:
                await flush_items()
            except Exception:
                logger.exception(f"保存残余题目失败: {dataset_id}")

        try:
            kb_config = await kb_manager.get_kb_config(kb_id)
            if kb_config.kb_type != "milvus":
                await report_progress(100, "仅支持 commonrag/Milvus 类型知识库生成评估数据集")
                raise ValueError("Unsupported KB type for dataset generation")

            try:
                async for item in iter_generated_benchmark_items(
                    kb_id=kb_id,
                    count=remaining_count,
                    neighbors_count=neighbors_count,
                    llm_model_spec=llm_model_spec,
                    concurrency_count=concurrency_count,
                    generation_mode=generation_mode,
                    graph_expand_top_k=graph_expand_top_k,
                    progress_base=existing_count,
                    total_progress=total_count,
                    progress_cb=report_progress,
                    cancel_cb=context.raise_if_cancelled,
                ):
                    buffer.append(item)
                    if len(buffer) >= batch_size:
                        await flush_items_best_effort()
            except ValueError as e:
                if str(e) == "No chunks found in knowledge base":
                    await report_progress(100, "知识库为空或未解析到chunks")
                raise

            await flush_items()

            if start_index < total_count:
                raise ValueError(f"仅生成 {start_index}/{total_count} 道有效评估题目")

            await context.raise_if_cancelled()
            completed_metadata = {
                **build_metadata,
                "status": "completed",
                "progress": 100,
                "message": "完成",
            }
            await context.set_progress(100, "完成")
            return {
                "dataset_id": dataset_id,
                "item_count": start_index,
                "build_metadata": completed_metadata,
            }
        except (Exception, asyncio.CancelledError) as e:
            if isinstance(e, asyncio.CancelledError) and context.cancellation_reason == "lease_lost":
                raise
            if isinstance(e, asyncio.CancelledError):
                current_task = asyncio.current_task()
                if current_task is not None and current_task.cancelling():
                    current_task.uncancel()
            await flush_items_best_effort()
            raise

    async def run_evaluation(
        self,
        kb_id: str,
        dataset_id: str,
        name: str | None = None,
        model_config: dict[str, Any] = None,
        created_by: str = "system",
    ) -> str:
        """提交一次 RAG 评估运行并返回 run_id。

        校验数据集归属与完成状态，加载知识库检索配置并合并 ``model_config`` 覆盖项；
        同一事务内创建 rag_evaluation 任务与 running 状态的 EvaluationRun，提交后发布任务。
        """
        try:
            run_id = f"run_{uuid.uuid4().hex[:8]}"
            run_name = self._normalize_run_name(name, run_id)
            dataset_row = await self.eval_repo.get_dataset(dataset_id)
            if dataset_row is None or dataset_row.kb_id != kb_id:
                raise ValueError("Dataset not found")
            if (dataset_row.build_metadata or {}).get("status", "completed") != "completed":
                raise ValueError("Dataset is not ready")

            retrieval_config = {}
            try:
                kb_row = await self.kb_repo.get_by_kb_id(kb_id)
                query_params = (kb_row.query_params if kb_row else None) or {}
                retrieval_config = query_params.get("options", {}) if isinstance(query_params, dict) else {}
                if not retrieval_config:
                    retrieval_config = (await kb_manager.get_kb_config(kb_id)).query_options
                logger.info(f"从知识库 {kb_id} 加载检索配置: {list(retrieval_config.keys())}")
            except Exception as e:
                logger.error(f"获取知识库检索配置失败: {e}")

            if model_config:
                retrieval_config.update(model_config)

            task_payload = {
                "run_id": run_id,
                "name": run_name,
                "kb_id": kb_id,
                "dataset_id": dataset_id,
                "retrieval_config": retrieval_config,
                "created_by": created_by,
            }
            async with pg_manager.get_async_session_context() as session:
                task = await tasker.create_in_session(
                    session,
                    name=f"RAG评估({run_name})",
                    task_type="rag_evaluation",
                    payload=task_payload,
                    payload_match={"run_id": run_id},
                )
                await self.eval_repo.create_run_in_session(
                    session,
                    {
                        "run_id": run_id,
                        "name": run_name,
                        "kb_id": kb_id,
                        "dataset_id": dataset_id,
                        "status": "running",
                        "retrieval_config": retrieval_config,
                        "metrics": {},
                        "overall_score": None,
                        "total_items": dataset_row.item_count or 0,
                        "completed_items": 0,
                        "started_at": utc_now(),
                        "completed_at": None,
                        "created_by": created_by,
                    },
                )
            await tasker.publish(task)
            return run_id
        except Exception as e:
            logger.error(f"启动评估失败: {e}")
            raise

    async def _run_evaluation_task(self, context: TaskContext):
        """rag_evaluation 任务的执行 Handler：逐题评估并持久化题目结果与汇总指标。

        遍历数据集题目调用 ``evaluate_question``，每题在所属事务内 upsert 运行题目结果；
        每 5 题及末题聚合一次当前指标并更新 completed_items。最终返回 run_id、指标与总分。
        取消或异常会统一映射错误信息后抛出（lease_lost 直接抛出）。
        """
        try:
            payload = context.payload

            run_id = payload["run_id"]
            kb_id = payload["kb_id"]
            dataset_id = payload["dataset_id"]
            retrieval_config = payload["retrieval_config"]

            await context.set_progress(5, "加载评估数据集")
            dataset_row = await self.eval_repo.get_dataset(dataset_id)
            if dataset_row is None or dataset_row.kb_id != kb_id:
                raise ValueError("Dataset not found")
            dataset_items = await self.eval_repo.list_all_dataset_items(dataset_id)
            if not dataset_items:
                raise ValueError("Dataset has no items")

            judge_llm = None
            if dataset_row.has_gold_answers:
                judge_model_spec = retrieval_config.get("judge_llm") or retrieval_config.get("answer_llm")
                if judge_model_spec:
                    try:
                        logger.debug(f"Initializing Judge LLM: {judge_model_spec}")
                        judge_llm = select_model(model_spec=judge_model_spec)
                    except Exception as e:
                        logger.error(f"Failed to load judge LLM: {e}")

            all_retrieval_metrics = []
            all_answer_metrics = []
            total_items = len(dataset_items)

            async def persist_completed_items(completed_items: int) -> None:
                """在所属事务内持久化 EvaluationRun 的已完成题目数。"""

                async def operation(session, _task_record) -> None:
                    """事务内更新运行记录的 completed_items；记录不存在时抛出 ValueError。"""
                    record = await self.eval_repo.update_run_in_session(
                        session,
                        run_id,
                        {"completed_items": completed_items},
                    )
                    if record is None:
                        raise ValueError("EvaluationRun not found")

                await context.run_owned_transaction(operation)

            for index, item in enumerate(dataset_items):
                await context.raise_if_cancelled()
                progress = 10 + (index / total_items) * 80
                await context.set_progress(progress, f"评估 {index + 1}/{total_items}")

                question_data = {
                    "query": item.query_text,
                    "gold_chunk_ids": item.gold_chunk_ids or [],
                    "gold_answer": item.gold_answer,
                }
                question_result = await evaluate_question(
                    kb_id=kb_id,
                    question_data=question_data,
                    retrieval_config=retrieval_config,
                    has_gold_chunks=dataset_row.has_gold_chunks,
                    has_gold_answers=dataset_row.has_gold_answers,
                    judge_llm=judge_llm,
                    select_model_fn=select_model,
                )

                if dataset_row.has_gold_chunks and question_data.get("gold_chunk_ids"):
                    all_retrieval_metrics.append(question_result["retrieval_scores"])
                if dataset_row.has_gold_answers and question_data.get("gold_answer") and judge_llm:
                    all_answer_metrics.append(question_result["answer_scores"])

                async def persist_run_item(session, _task_record) -> None:
                    """事务内按 item_index 写入或更新单题评估结果。"""
                    await self.eval_repo.upsert_run_item_in_session(
                        session,
                        run_id=run_id,
                        item_index=index,
                        data={"dataset_item_id": item.item_id, **question_result["detail"]},
                    )

                await context.run_owned_transaction(persist_run_item)

                if (index + 1) % 5 == 0 or (index + 1) == total_items:
                    current_metrics, _ = aggregate_metrics(all_retrieval_metrics, all_answer_metrics)
                    await context.set_result(
                        {"current_metrics": current_metrics, "completed_items": index + 1, "total_items": total_items}
                    )
                    await persist_completed_items(index + 1)

            await context.set_progress(95, "计算最终指标")
            overall_metrics, overall_score = aggregate_metrics(
                all_retrieval_metrics, all_answer_metrics, include_overall_score=True
            )
            await context.raise_if_cancelled()
            await context.set_progress(100, "完成")
            return {
                "run_id": run_id,
                "completed_items": total_items,
                "metrics": overall_metrics,
                "overall_score": overall_score,
            }
        except (Exception, asyncio.CancelledError) as e:
            if isinstance(e, asyncio.CancelledError) and context.cancellation_reason == "lease_lost":
                raise
            if isinstance(e, asyncio.CancelledError):
                current_task = asyncio.current_task()
                if current_task is not None and current_task.cancelling():
                    current_task.uncancel()
            error = str(e)
            if isinstance(e, asyncio.CancelledError):
                if context.is_cancel_requested():
                    error = "任务已取消"
                elif context.cancellation_reason == "timeout":
                    error = "任务执行超时"
                else:
                    error = "服务停止，任务执行中断"
            logger.error(f"Task failed: {error}")
            await context.set_message(f"Error: {error}")
            raise

    async def list_runs(self, kb_id: str) -> list[dict[str, Any]]:
        """列出知识库的评估运行记录，并把 running 运行与最新 rag_evaluation 任务终态/进度同步后返回。"""
        try:
            rows = await self.eval_repo.list_runs(kb_id)
            running_run_ids = {row.run_id for row in rows if row.status == "running"}
            task_by_run_id = {}
            if running_run_ids:
                tasks = await self.task_repo.list_by_payload_values(
                    task_type="rag_evaluation",
                    payload_key="run_id",
                    payload_values=running_run_ids,
                )
                for task in tasks:
                    task_run_id = (task.payload or {}).get("run_id")
                    if task_run_id not in task_by_run_id:
                        task_by_run_id[task_run_id] = task

            runs = []
            for row in rows:
                task = await self._sync_evaluation_run(row, task_by_run_id.get(row.run_id))
                run = {
                    "run_id": row.run_id,
                    "name": self._run_name_from_row(row),
                    "dataset_id": row.dataset_id,
                    "status": row.status,
                    "started_at": format_utc_datetime(row.started_at),
                    "completed_at": format_utc_datetime(row.completed_at),
                    "total_items": row.total_items,
                    "completed_items": row.completed_items,
                    "overall_score": row.overall_score,
                    "retrieval_config": row.retrieval_config or {},
                    "metrics": row.metrics or {},
                }
                if row.status == "running" and task is not None:
                    run.update(progress=task.progress, message=task.message)
                runs.append(run)
            return runs
        except Exception as e:
            logger.error(f"获取评估运行历史失败: {e}")
            raise

    async def get_run_results(
        self,
        kb_id: str,
        run_id: str,
        page: int = 1,
        page_size: int = 20,
        result_filter: str = "all",
    ) -> dict[str, Any]:
        """分页获取评估运行结果，并按结果类型筛选。"""
        if not re.match(r"^run_[a-f0-9]{8}$", run_id):
            raise ValueError("Invalid run_id format")
        row = await self.eval_repo.get_run(run_id)
        if row is None or row.kb_id != kb_id:
            task = await tasker.get_task(run_id)
            if task:
                return {"run_id": run_id, "status": task.status, "progress": task.progress, "message": task.message}
            raise ValueError(f"Run not found for {run_id}")

        await self._sync_evaluation_run(row)
        start_idx = (page - 1) * page_size
        if result_filter != "all":
            total = 0
            paged_items = []
            offset = 0
            batch_size = 200
            while True:
                batch = await self.eval_repo.list_run_items(run_id, offset, batch_size)
                if not batch:
                    break
                for item in batch:
                    if not self._matches_result_filter(item, result_filter):
                        continue
                    if start_idx <= total < start_idx + page_size:
                        paged_items.append(self._run_item_to_dict(item))
                    total += 1
                offset += batch_size
        else:
            total = await self.eval_repo.count_run_items(run_id)
            details = await self.eval_repo.list_run_items(run_id, start_idx, page_size)
            paged_items = [self._run_item_to_dict(item) for item in details]
        return {
            "run_id": row.run_id,
            "name": self._run_name_from_row(row),
            "status": row.status,
            "started_at": format_utc_datetime(row.started_at),
            "completed_at": format_utc_datetime(row.completed_at),
            "total_items": row.total_items or 0,
            "completed_items": row.completed_items or 0,
            "overall_score": row.overall_score,
            "retrieval_config": row.retrieval_config or {},
            "items": paged_items,
            "pagination": {
                "current_page": page,
                "page_size": page_size,
                "total": total,
                "total_pages": (total + page_size - 1) // page_size,
                "result_filter": result_filter,
                "error_only": result_filter == "legacy_errors",
            },
        }

    async def delete_run(self, kb_id: str, run_id: str) -> None:
        """删除知识库下的指定评估运行；run_id 格式非法、不存在或不属于该知识库时抛出 ValueError。"""
        if not re.match(r"^run_[a-f0-9]{8}$", run_id):
            raise ValueError("Invalid run_id format")
        row = await self.eval_repo.get_run(run_id)
        if row is None or row.kb_id != kb_id:
            raise ValueError("Run not found")
        await self.eval_repo.delete_run(run_id)
        logger.info(f"成功删除评估运行: {run_id}")


async def run_dataset_generation_task(context: TaskContext):
    """从持久 payload 重建评估数据集生成 Handler。"""
    return await EvaluationService()._generate_dataset_task(context)


async def finish_dataset_generation_task(session, task_record, result) -> None:
    """在 Task 成功事务内提交数据集完成事实。"""
    if not isinstance(result, dict) or result.get("dataset_id") != (task_record.payload or {}).get("dataset_id"):
        raise ValueError("Dataset generation result does not match Task payload")
    dataset = await session.scalar(
        select(EvaluationDataset).where(EvaluationDataset.dataset_id == result["dataset_id"]).with_for_update()
    )
    if dataset is None:
        raise ValueError("Dataset not found during Task completion")
    dataset.item_count = int(result["item_count"])
    dataset.build_metadata = dict(result["build_metadata"])


async def fail_dataset_generation_task(session, task_record, error: str) -> None:
    """在 Task 失败事务内收敛数据集构建状态。"""
    dataset_id = (task_record.payload or {}).get("dataset_id")
    dataset = await session.scalar(
        select(EvaluationDataset).where(EvaluationDataset.dataset_id == dataset_id).with_for_update()
    )
    if dataset is None:
        return
    metadata = dict(dataset.build_metadata or {})
    if metadata.get("status") == "completed":
        return
    metadata.update(
        status="failed",
        task_id=task_record.id,
        progress=100,
        error_message=error,
        message=error,
    )
    dataset.build_metadata = metadata


async def run_rag_evaluation_task(context: TaskContext):
    """从持久 payload 重建 RAG 评估 Handler。"""
    return await EvaluationService()._run_evaluation_task(context)


async def finish_rag_evaluation_task(session, task_record, result) -> None:
    """在 Task 成功事务内提交评估 Run 完成事实。"""
    if not isinstance(result, dict) or result.get("run_id") != (task_record.payload or {}).get("run_id"):
        raise ValueError("Evaluation result does not match Task payload")
    run = await session.scalar(select(EvaluationRun).where(EvaluationRun.run_id == result["run_id"]).with_for_update())
    if run is None:
        raise ValueError("EvaluationRun not found during Task completion")
    run.status = "completed"
    run.completed_items = int(result["completed_items"])
    run.metrics = dict(result["metrics"])
    run.overall_score = result["overall_score"]
    run.completed_at = utc_now()


async def fail_rag_evaluation_task(session, task_record, error: str) -> None:
    """在 Task 失败事务内收敛评估 Run。"""
    run_id = (task_record.payload or {}).get("run_id")
    run = await session.scalar(select(EvaluationRun).where(EvaluationRun.run_id == run_id).with_for_update())
    if run is None or run.status == "completed":
        return
    run.status = "failed"
    run.metrics = {"error": error}
    run.completed_at = utc_now()
