"""只读外部检索连接器的共享基类。

该类知识库仅保存连接参数并执行检索 Query，所有文档、文件树与解析索引类操作
一律显式拒绝，防止调用方把外部连接器当作可写知识库使用。
"""

from typing import Any

from copiaclaw.knowledge.base import KnowledgeBase


class ReadOnlyConnectors(KnowledgeBase):
    """只读外部检索连接器基类。

    这类知识库只负责保存连接参数和执行 Query，不承载文档上传、解析、索引和文件预览能力。
    """

    requires_embedding_model = False
    supports_documents = False
    apply_chunk_defaults = False

    @staticmethod
    def _readonly_error() -> ValueError:
        """构造统一的只读能力拒绝异常，供各禁用操作抛出。"""
        return ValueError("只读检索连接器不支持该操作")

    async def _create_kb_instance(self, kb_id: str, embedding_model_spec: str | None) -> Any:
        """只读连接器没有本地存储实例，返回 None 而不创建持久化后端。"""
        del kb_id, embedding_model_spec
        return None

    async def _initialize_kb_instance(self, instance: Any) -> None:
        """只读连接器无需初始化底层实例，空实现以满足基类钩子契约。"""
        del instance
        return None

    async def add_file_record(
        self,
        kb_id: str,
        item: str,
        params: dict | None = None,
        operator_id: str | None = None,
        *,
        additional_params: dict[str, Any],
    ) -> dict:
        """拒绝向只读连接器新增文件记录。"""
        del kb_id, item, params, operator_id, additional_params
        raise self._readonly_error()

    async def parse_file(
        self,
        kb_id: str,
        file_id: str,
        operator_id: str | None = None,
        *,
        additional_params: dict[str, Any],
        processing_task_id: str | None = None,
        processing_owner: str | None = None,
    ) -> dict:
        """拒绝解析只读连接器中的文件。"""
        del kb_id, file_id, operator_id, additional_params, processing_task_id, processing_owner
        raise self._readonly_error()

    async def update_file_params(
        self,
        kb_id: str,
        file_id: str,
        params: dict,
        operator_id: str | None = None,
        *,
        additional_params: dict[str, Any],
    ) -> None:
        """拒绝修改只读连接器文件参数。"""
        del kb_id, file_id, params, operator_id, additional_params
        raise self._readonly_error()

    async def create_folder(
        self,
        kb_id: str,
        folder_name: str,
        parent_id: str | None = None,
        operator_id: str | None = None,
    ) -> dict:
        """拒绝在只读连接器中创建文件夹。"""
        raise self._readonly_error()

    async def move_file(self, kb_id: str, file_id: str, new_parent_id: str | None) -> dict:
        """拒绝移动只读连接器中的文件。"""
        raise self._readonly_error()

    async def rename_folder(self, kb_id: str, folder_id: str, folder_name: str) -> dict:
        """拒绝重命名只读连接器中的文件夹。"""
        raise self._readonly_error()

    async def delete_folder(self, kb_id: str, folder_id: str) -> None:
        """拒绝删除只读连接器中的文件夹。"""
        raise self._readonly_error()

    async def index_file(
        self,
        kb_id: str,
        file_id: str,
        operator_id: str | None = None,
        params: dict | None = None,
        *,
        embedding_model_spec: str | None,
        additional_params: dict[str, Any],
        processing_task_id: str | None = None,
        processing_owner: str | None = None,
    ) -> dict:
        """拒绝为只读连接器文件创建索引。"""
        del (
            kb_id,
            file_id,
            operator_id,
            params,
            embedding_model_spec,
            additional_params,
            processing_task_id,
            processing_owner,
        )
        raise self._readonly_error()

    async def delete_file(self, kb_id: str, file_id: str) -> None:
        """拒绝删除只读连接器文件。"""
        raise self._readonly_error()

    async def get_file_basic_info(self, kb_id: str, file_id: str) -> dict:
        """拒绝读取只读连接器文件基本信息。"""
        raise self._readonly_error()

    async def get_file_content(self, kb_id: str, file_id: str) -> dict:
        """拒绝读取只读连接器文件内容。"""
        raise self._readonly_error()

    async def open_file_content(self, kb_id: str, file_id: str, offset: int = 0, limit: int = 800) -> dict:
        """拒绝打开只读连接器文件内容预览。"""
        del offset, limit
        raise self._readonly_error()

    async def find_file_content(
        self,
        kb_id: str,
        file_id: str,
        patterns: list[str],
        *,
        use_regex: bool = False,
        case_sensitive: bool = False,
        max_windows: int = 5,
        window_size: int = 80,
    ) -> dict:
        """拒绝在只读连接器文件中查找内容模式。"""
        del kb_id, file_id, patterns, use_regex, case_sensitive, max_windows, window_size
        raise self._readonly_error()

    async def get_file_info(self, kb_id: str, file_id: str) -> dict:
        """拒绝获取只读连接器文件详情。"""
        raise self._readonly_error()

    async def list_file_tree(
        self,
        kb_id: str,
        parent_id: str | None = None,
        recursive: bool = False,
        files_only: bool = False,
    ) -> dict:
        """拒绝列出只读连接器的文件树。"""
        del kb_id, parent_id, recursive, files_only
        raise ValueError("只读检索连接器不支持文件树预览")

    async def get_file_download(self, kb_id: str, file_id: str, variant: str = "original") -> dict:
        """拒绝提供只读连接器文件的下载信息。"""
        del kb_id, file_id, variant
        raise ValueError("只读检索连接器不支持文件下载")
