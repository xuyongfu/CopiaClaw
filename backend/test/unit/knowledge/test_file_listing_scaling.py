"""覆盖知识库信息/列表查询不触发后端初始化、权限与密钥脱敏、文档文件列表参数与虚拟目录契约。"""
from types import SimpleNamespace

import pytest

from copiaclaw.knowledge.manager import KnowledgeBaseManager
from copiaclaw.permissions import ResourcePermission

pytestmark = pytest.mark.asyncio


class FakeKnowledgeBaseClass:
    """提供 additional_params 归一化静态方法的知识库类替身。"""
    @classmethod
    def normalize_additional_params(cls, additional_params):
        """返回 additional_params 的浅拷贝。"""
        return dict(additional_params or {})


class FakeKnowledgeBaseRepository:
    """返回预置知识库记录并补充统计与创建者的仓储替身。"""
    async def get_all(self):
        """补充统计与 created_by 后返回唯一知识库记录。"""
        record = await self.get_by_kb_id("kb_1")
        record.additional_params = {
            "chunk_preset_id": "general",
            "stats": {"file_count": 2, "folder_count": 1, "row_count": 3},
        }
        record.created_by = "user_1"
        return [record]

    async def get_by_kb_id(self, kb_id):
        """仅对 kb_1 返回最小知识库记录，其他返回 None。"""
        if kb_id != "kb_1":
            return None
        return SimpleNamespace(
            kb_id="kb_1",
            name="知识库",
            description="desc",
            kb_type="milvus",
            embedding_model_spec="embedding:model",
            llm_model_spec="llm:model",
            query_params={"options": {}},
            additional_params={"chunk_preset_id": "general"},
            share_config=None,
            mindmap=None,
            sample_questions=[],
            created_by="user_1",
            created_at=None,
        )


class FakeKnowledgeFileRepository:
    """记录列表/存在性查询参数并返回预置文件与统计的仓储替身。"""
    list_calls = []
    exists_calls = []
    action_id_calls = []

    def __init__(self):
        """初始化目录与文件两条最小记录。"""
        self.records = [
            SimpleNamespace(
                file_id="folder_1",
                kb_id="kb_1",
                parent_id=None,
                filename="资料",
                file_type=None,
                status="done",
                is_folder=True,
                path=None,
                minio_url=None,
                markdown_file=None,
                created_at=None,
                updated_at=None,
                file_size=0,
                chunk_count=0,
                token_count=0,
                created_by="user_1",
            ),
            SimpleNamespace(
                file_id="file_1",
                kb_id="kb_1",
                parent_id=None,
                filename="alpha.pdf",
                file_type="pdf",
                status="indexed",
                is_folder=False,
                path="minio://bucket/file",
                minio_url="minio://bucket/file",
                markdown_file="minio://bucket/parsed",
                created_at=None,
                updated_at=None,
                file_size=1024,
                chunk_count=9,
                token_count=128,
                created_by="user_1",
            ),
        ]

    async def get_kb_file_stats(self, kb_id):
        """返回包含文件/文件夹/行数及处理计数的固定统计。"""
        return {
            "row_count": 3,
            "file_count": 2,
            "folder_count": 1,
            "total_size": 1024,
            "chunk_count": 9,
            "token_count": 128,
            "pending_parse_count": 1,
            "pending_index_count": 0,
            "processing_count": 0,
        }

    async def get_by_file_id(self, file_id):
        """按 file_id 查找预置记录。"""
        return next((record for record in self.records if record.file_id == file_id), None)

    async def list_documents(self, **kwargs):
        """记录查询参数并返回固定记录与总数。"""
        self.__class__.list_calls.append(kwargs)
        return self.records, 2

    async def list_file_ids_by_exact_statuses(self, **kwargs):
        """记录状态筛选参数并返回 file_2。"""
        self.__class__.action_id_calls.append(kwargs)
        return ["file_2"]

    async def exists_by_filename(self, *, kb_id, filename):
        """记录存在性判断参数，仅 docs/Guide.md 返回 True。"""
        self.__class__.exists_calls.append({"kb_id": kb_id, "filename": filename})
        return filename == "docs/Guide.md"

    async def count_children_by_parent_ids(self, *, kb_id, parent_ids):
        """返回 folder_1 含 1 个子项的固定映射。"""
        return {"folder_1": 1}


class FakeUserRepository:
    """按 uid 返回测试用户及其头像信息的用户仓储替身。"""
    async def list_by_uids(self, uids):
        """包含 user_1 时返回其用户名与头像字典，否则返回空列表。"""
        if "user_1" not in uids:
            return []
        return [
            SimpleNamespace(
                uid="user_1",
                username="测试用户",
                to_dict=lambda: {"avatar": "https://example.com/avatar.png"},
            )
        ]


@pytest.fixture(autouse=True)
def patch_repositories(monkeypatch):
    """autouse fixture：重置假仓储调用记录并注入仓储与知识库工厂替身。"""
    FakeKnowledgeFileRepository.list_calls = []
    FakeKnowledgeFileRepository.exists_calls = []
    FakeKnowledgeFileRepository.action_id_calls = []
    monkeypatch.setattr(
        "copiaclaw.repositories.knowledge_base_repository.KnowledgeBaseRepository",
        FakeKnowledgeBaseRepository,
    )
    monkeypatch.setattr(
        "copiaclaw.repositories.knowledge_file_repository.KnowledgeFileRepository",
        FakeKnowledgeFileRepository,
    )
    monkeypatch.setattr(
        "copiaclaw.repositories.user_repository.UserRepository",
        FakeUserRepository,
    )
    monkeypatch.setattr(
        "copiaclaw.knowledge.manager.KnowledgeBaseFactory.is_type_supported",
        staticmethod(lambda _kb_type: True),
    )
    monkeypatch.setattr(
        "copiaclaw.knowledge.manager.KnowledgeBaseFactory.get_kb_class",
        staticmethod(lambda _kb_type: FakeKnowledgeBaseClass),
    )


async def test_get_database_info_omits_files_by_default():
    """默认获取知识库信息不返回文件列表，仅返回统计计数。"""
    manager = KnowledgeBaseManager("/tmp/copiaclaw-test")

    result = await manager.get_database_info("kb_1")

    assert result.kb_id == "kb_1"
    assert result.files is None
    assert result.file_count == 2
    assert result.total_size == 1024


async def test_get_databases_does_not_initialize_knowledge_backend(monkeypatch):
    """列出知识库不创建 Milvus 等后端实例，且剥离临时 stats 并保留归一化参数。"""
    manager = KnowledgeBaseManager("/tmp/copiaclaw-test")

    def fail_if_initialized(_kb_type):
        """若查询列表时初始化后端实例则失败。"""
        pytest.fail("知识库列表不应初始化 Milvus 等后端实例")

    monkeypatch.setattr(manager, "_get_or_create_kb_instance", fail_if_initialized)

    result = await manager.get_databases()

    database = result[0]
    assert database.kb_id == "kb_1"
    assert database.name == "知识库"
    assert database.row_count == 3
    assert database.file_count == 2
    assert database.additional_params["chunk_preset_id"] == "general"
    assert "stats" not in database.additional_params
    assert database.created_by == "user_1"


async def test_get_databases_skips_rows_with_invalid_metadata(monkeypatch):
    """元数据归一化失败的知识库行被跳过，只返回可用知识库。"""
    class BrokenKnowledgeBaseClass:
        """归一化 additional_params 时总是抛错的坏配置知识库类替身。"""
        @classmethod
        def normalize_additional_params(cls, _additional_params):
            """抛出缺少 Notion 数据源参数错误。"""
            raise ValueError("Notion 参数缺失: notion_data_source_id")

    class MultiKnowledgeBaseRepository:
        """返回坏配置与可用两条知识库记录的仓储替身。"""
        async def get_all(self):
            """返回 notion 坏配置与 milvus 可用两条记录。"""
            return [
                SimpleNamespace(
                    kb_id="kb_bad",
                    name="坏配置",
                    description="",
                    kb_type="notion",
                    embedding_model_spec=None,
                    llm_model_spec=None,
                    query_params=None,
                    additional_params={},
                    share_config=None,
                    created_at=None,
                    created_by="user_1",
                ),
                SimpleNamespace(
                    kb_id="kb_good",
                    name="可用库",
                    description="",
                    kb_type="milvus",
                    embedding_model_spec=None,
                    llm_model_spec=None,
                    query_params=None,
                    additional_params={"chunk_preset_id": "general"},
                    share_config=None,
                    created_at=None,
                    created_by="user_1",
                ),
            ]

    monkeypatch.setattr(
        "copiaclaw.knowledge.manager.KnowledgeBaseFactory.get_kb_class",
        staticmethod(lambda kb_type: BrokenKnowledgeBaseClass if kb_type == "notion" else FakeKnowledgeBaseClass),
    )
    monkeypatch.setattr(
        "copiaclaw.repositories.knowledge_base_repository.KnowledgeBaseRepository",
        MultiKnowledgeBaseRepository,
    )

    manager = KnowledgeBaseManager("/tmp/copiaclaw-test")
    result = await manager.get_databases()

    assert [db.kb_id for db in result] == ["kb_good"]


async def test_get_databases_by_user_sets_permission_and_redacts_readonly_secrets(monkeypatch):
    """按用户角色计算 effective_permission，对只读用户脱敏敏感参数，对 owner 保留。"""
    class SecretKnowledgeBaseRepository(FakeKnowledgeBaseRepository):
        """返回含 dify_token 参数字段的知识库仓储替身。"""
        async def get_all(self):
            """返回带 dify_token 与 chunk_preset_id 的知识库记录。"""
            record = await self.get_by_kb_id("kb_1")
            record.additional_params = {"dify_token": "secret", "chunk_preset_id": "general"}
            record.created_by = "user_1"
            return [record]

    monkeypatch.setattr(
        "copiaclaw.repositories.knowledge_base_repository.KnowledgeBaseRepository",
        SecretKnowledgeBaseRepository,
    )
    manager = KnowledgeBaseManager("/tmp/copiaclaw-test")

    readonly = await manager.get_databases_by_user({"uid": "user_2", "role": "admin", "department_id": None})
    owner = await manager.get_databases_by_user({"uid": "user_1", "role": "admin", "department_id": None})

    assert readonly[0].effective_permission == ResourcePermission.READ
    assert readonly[0].can_manage is False
    assert "dify_token" not in readonly[0].additional_params
    assert owner[0].effective_permission == ResourcePermission.MANAGE
    assert owner[0].can_manage is True
    assert owner[0].additional_params["dify_token"] == "secret"


@pytest.mark.parametrize(
    ("scenario", "kwargs", "expected_call"),
    [
        (
            "paginated",
            {"parent_id": "folder_1", "status": "indexed", "page": 2, "page_size": 50},
            {
                "kb_id": "kb_1",
                "parent_id": "folder_1",
                "path_prefix": None,
                "status": "indexed",
                "page": 2,
                "page_size": 50,
                "recursive": False,
                "files_only": False,
            },
        ),
        (
            "files_only",
            {"files_only": True, "include_stats": False},
            {
                "kb_id": "kb_1",
                "parent_id": None,
                "path_prefix": None,
                "status": None,
                "page": 1,
                "page_size": 100,
                "recursive": False,
                "files_only": True,
            },
        ),
        (
            "recursive",
            {"recursive": True, "include_stats": False},
            {
                "kb_id": "kb_1",
                "parent_id": None,
                "path_prefix": None,
                "status": None,
                "page": 1,
                "page_size": 100,
                "recursive": False,
                "files_only": False,
            },
        ),
    ],
)
async def test_list_document_files_passes_expected_parameters(scenario, kwargs, expected_call):
    """document 文件列表按场景传递查询参数，分页态补齐统计与创建者信息并隐藏内部路径字段。"""
    manager = KnowledgeBaseManager("/tmp/copiaclaw-test")

    result = await manager.list_document_files("kb_1", **kwargs)

    assert FakeKnowledgeFileRepository.list_calls == [expected_call]
    if scenario == "paginated":
        assert result["page"] == 2
        assert result["page_size"] == 50
        assert result["total"] == 2
        assert result["items"][0]["has_children"] is True
        assert result["items"][1]["file_size"] == 1024
        assert result["items"][1]["chunk_count"] == 9
        assert result["items"][1]["token_count"] == 128
        assert result["items"][1]["created_by"] == "user_1"
        assert result["items"][1]["created_by_name"] == "测试用户"
        assert result["items"][1]["created_by_avatar"] == "https://example.com/avatar.png"
        assert result["items"][1]["has_original_file"] is True
        assert result["items"][1]["has_parsed_markdown"] is True

        returned_keys = set(result["items"][1])
        assert "path" not in returned_keys
        assert "markdown_file" not in returned_keys
        assert "processing_params" not in returned_keys
    elif scenario == "files_only":
        assert "stats" not in result
    else:
        assert result["recursive"] is False


async def test_list_document_files_keeps_virtual_folder_contract():
    """虚拟文件夹记录保留 is_virtual_folder、path_prefix 与子项计数字段。"""
    manager = KnowledgeBaseManager("/tmp/copiaclaw-test")
    virtual_record = SimpleNamespace(
        file_id="__virtual_folder__:root:资料/",
        kb_id="kb_1",
        parent_id=None,
        filename="资料",
        file_type="folder",
        status="done",
        is_folder=True,
        is_virtual_folder=True,
        path_prefix="资料/",
        virtual_children_count=3,
        path=None,
        minio_url=None,
        markdown_file=None,
        created_at=None,
        updated_at=None,
        file_size=0,
    )

    item = manager._file_record_list_item(virtual_record)

    assert item["is_folder"] is True
    assert item["is_virtual_folder"] is True
    assert item["path_prefix"] == "资料/"
    assert item["has_children"] is True
    assert item["children_count"] == 3


async def test_document_file_exists_delegates_exact_filename_to_repository():
    """文件名存在性判断先去首尾空白再交给仓储，大小写保持敏感。"""
    manager = KnowledgeBaseManager("/tmp/copiaclaw-test")

    assert await manager.document_file_exists("kb_1", " docs/Guide.md ") is True
    assert await manager.document_file_exists("kb_1", "docs/guide.md") is False
    assert FakeKnowledgeFileRepository.exists_calls == [
        {"kb_id": "kb_1", "filename": "docs/Guide.md"},
        {"kb_id": "kb_1", "filename": "docs/guide.md"},
    ]


async def test_list_document_file_ids_by_statuses_delegates_to_repository():
    """按状态分页获取文件 id 时原样转发状态、游标与 limit 参数。"""
    manager = KnowledgeBaseManager("/tmp/copiaclaw-test")

    result = await manager.list_document_file_ids_by_statuses(
        "kb_1",
        statuses=["parsed", "error_indexing"],
        after_file_id="file_1",
        limit=500,
    )

    assert result == ["file_2"]
    assert FakeKnowledgeFileRepository.action_id_calls == [
        {
            "kb_id": "kb_1",
            "statuses": ["parsed", "error_indexing"],
            "after_file_id": "file_1",
            "limit": 500,
        }
    ]
