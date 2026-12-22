"""知识库工具（query_kb、find_kb_document、open_kb_document、get_mindmap、search_file、download_kb_file）的单元契约测试。覆盖会话可见性边界、检索结果 schema、文档窗口读取、文件搜索分页与下载落盘路径，并锁定不向模型暴露沙盒路径、只读知识库拒绝等行为。"""
from __future__ import annotations

import inspect
from pathlib import Path
from types import MethodType, SimpleNamespace

import pytest

from copiaclaw.agents.toolkits.kbs import tools
from copiaclaw.knowledge.base import KnowledgeBase
from copiaclaw.knowledge.manager import KnowledgeBaseManager
from copiaclaw.knowledge.read_models import KnowledgeBaseDetail
from copiaclaw.repositories.knowledge_base_repository import KnowledgeBaseRepository


def _tool_callable(tool):
    """提取工具实例的可调用入口：优先异步 coroutine，其次同步 func。"""
    callback = getattr(tool, "coroutine", None)
    if callback is not None:
        return callback

    callback = getattr(tool, "func", None)
    if callback is not None:
        return callback

    raise AssertionError(f"{tool.name} tool has no callable entry")


def _query_kb_callable():
    """返回 query_kb 工具的可调用入口。"""
    return _tool_callable(tools.query_kb)


def _find_kb_document_callable():
    """返回 find_kb_document 工具的可调用入口。"""
    return _tool_callable(tools.find_kb_document)


def _open_kb_document_callable():
    """返回 open_kb_document 工具的可调用入口。"""
    return _tool_callable(tools.open_kb_document)


def _get_mindmap_callable():
    """返回 get_mindmap 工具的可调用入口。"""
    return _tool_callable(tools.get_mindmap)


async def _run_tool(callback, **kwargs):
    """调用工具入口并兼容同步或异步返回值，统一以可等待方式返回。"""
    result = callback(**kwargs)
    if inspect.isawaitable(result):
        return await result
    return result


async def _run_query_kb(**kwargs):
    """以可等待方式调用 query_kb 工具。"""
    return await _run_tool(_query_kb_callable(), **kwargs)


async def _run_find_kb_document(**kwargs):
    """以可等待方式调用 find_kb_document 工具。"""
    return await _run_tool(_find_kb_document_callable(), **kwargs)


async def _run_open_kb_document(**kwargs):
    """以可等待方式调用 open_kb_document 工具。"""
    return await _run_tool(_open_kb_document_callable(), **kwargs)


async def _run_get_mindmap(**kwargs):
    """以可等待方式调用 get_mindmap 工具。"""
    return await _run_tool(_get_mindmap_callable(), **kwargs)


def _build_test_window(content: str, offset: int = 0, limit: int = 1800) -> dict:
    """按行切片构造与真实 open_file_content 一致的窗口字典，供文档读取测试替身复用。"""
    lines = content.splitlines()
    start = min(max(offset, 0), len(lines))
    selected = lines[start : start + limit]
    end = start + len(selected)
    return {
        "start_line": start + 1 if selected else 0,
        "end_line": end,
        "total_lines": len(lines),
        "offset": start,
        "window_size": limit,
        "has_more_before": start > 0,
        "has_more_after": end < len(lines),
        "next_offset": end if end < len(lines) else None,
        "content": "\n".join(f"{start + idx + 1:6d}\t{line}" for idx, line in enumerate(selected)),
    }


def _patch_retrievers(monkeypatch, *, kb_type: str = "milvus", retriever=None):
    """构造知识库管理器替身：mock 检索与支持性查询，并复用真实文档操作与校验方法；未配置方法调用即断言失败。"""
    async def _not_configured(*args, **kwargs):
        """未配置的方法替身：一旦被调用即断言失败。"""
        del args, kwargs
        raise AssertionError("knowledge base method is not configured for this test")

    async def _fake_get_database_document_support(kb_id: str):
        """根据 kb_type 返回固定 KnowledgeBaseDetail 与是否支持文档操作。"""
        return (
            KnowledgeBaseDetail(
                kb_id=kb_id,
                name="FAQ",
                description=None,
                kb_type=kb_type,
                embedding_model_spec=None,
                llm_model_spec=None,
                query_params={},
                additional_params={},
                share_config={"version": 2, "read_scope": None, "manage_scope": None},
                created_by=None,
                created_at=None,
                files=None,
            ),
            kb_type != "dify",
        )

    manager = SimpleNamespace(
        find_file_content=_not_configured,
        open_file_content=_not_configured,
        get_database_document_support=_fake_get_database_document_support,
    )

    async def _retrieve(kb_id: str, query: str, **options):
        """校验目标 kb_id 后调用注入的 retriever，或用空对象暴露未配置调用。"""
        if kb_id != "db-1":
            raise ValueError(f"知识库资源 '{kb_id}' 不存在")
        return await (retriever or object())(query, **options)

    manager.retrieve = _retrieve
    # 复用真实 manager 的文档操作方法，使其内部走上面的 mock。
    for name in (
        "open_document",
        "find_in_document",
        "_require_kb_supports_documents",
        "database_type_supports_documents",
    ):
        setattr(manager, name, MethodType(getattr(KnowledgeBaseManager, name), manager))
    monkeypatch.setattr(tools, "_get_knowledge_base", lambda: manager)
    monkeypatch.setattr(tools, "knowledge_base", manager, raising=False)
    return manager


async def _fake_visible_kbs(runtime):
    """返回当前会话可见知识库列表替身（单个 FAQ/milvus 知识库）。"""
    del runtime
    return [{"kb_id": "db-1", "name": "FAQ", "kb_type": "milvus"}]


@pytest.mark.asyncio
async def test_get_mindmap_resolves_current_visible_knowledge_base(monkeypatch) -> None:
    """通过可见知识库名称解析 kb_id 并输出思维导图层级文本。"""
    async def fake_get_by_kb_id(_self, kb_id: str):
        """校验 kb_id 并返回带 mindmap 的固定知识库对象。"""
        assert kb_id == "db-1"
        return SimpleNamespace(name="Renamed FAQ", mindmap={"content": "Root", "children": []})

    monkeypatch.setattr(tools, "_resolve_visible_knowledge_bases_for_query", _fake_visible_kbs)
    monkeypatch.setattr(KnowledgeBaseRepository, "get_by_kb_id", fake_get_by_kb_id)

    result = await _run_get_mindmap(kb_name="FAQ", runtime=SimpleNamespace(context=SimpleNamespace()))

    assert "知识库 FAQ 的思维导图结构" in result
    assert "- Root" in result


@pytest.mark.asyncio
async def test_get_mindmap_rejects_knowledge_base_outside_runtime_scope(monkeypatch) -> None:
    """不在当前会话可见范围内的知识库名称返回不存在提示。"""
    async def no_visible_kbs(_runtime):
        """模拟当前会话没有任何可见知识库。"""
        return []

    monkeypatch.setattr(tools, "_resolve_visible_knowledge_bases_for_query", no_visible_kbs)

    result = await _run_get_mindmap(kb_name="FAQ", runtime=SimpleNamespace(context=SimpleNamespace()))

    assert result == "知识库 'FAQ' 不存在或当前会话未启用"


@pytest.mark.asyncio
async def test_query_kb_returns_search_schema_without_sandbox_paths(monkeypatch) -> None:
    """知识库检索返回统一搜索 schema，并剔除 metadata 中的沙盒 filepath/parsed_path。"""
    async def _fake_retriever(query_text: str, **kwargs):
        """校验查询词与空选项，返回包含沙盒路径元数据的基础检索结果。"""
        assert query_text == "auth"
        assert kwargs == {}
        return KnowledgeBase.build_search_output(
            "db-1",
            [
                {
                    "content": "auth guide",
                    "metadata": {
                        "file_id": "file-1",
                        "source": "auth-guide.pdf",
                        "filepath": "/tmp/sandbox/auth-guide.pdf",
                    },
                }
            ],
        )

    _patch_retrievers(monkeypatch, retriever=_fake_retriever)
    monkeypatch.setattr(tools, "_resolve_visible_knowledge_bases_for_query", _fake_visible_kbs)

    runtime = SimpleNamespace(context=SimpleNamespace())
    result = await _run_query_kb(kb_id="db-1", query_text="auth", runtime=runtime)

    assert result["kb_id"] == "db-1"
    assert result["results"][0]["id"] == "file-1:1"
    assert result["results"][0]["kb_id"] == "db-1"
    assert result["results"][0]["file_id"] == "file-1"
    assert result["results"][0]["content"] == "auth guide"
    assert result["results"][0]["metadata"]["source"] == "auth-guide.pdf"
    assert "filepath" not in result["results"][0]["metadata"]
    assert "parsed_path" not in result["results"][0]["metadata"]


@pytest.mark.asyncio
async def test_query_kb_allows_dify_knowledge_base(monkeypatch) -> None:
    """dify 等只读知识库仍可通过 query_kb 检索，并保留 chunk/file 标识与分数元数据。"""
    async def _fake_retriever(query_text: str, **kwargs):
        """返回带 chunk_id、score 等元数据的 Dify 风格检索结果。"""
        assert query_text == "auth"
        return KnowledgeBase.build_search_output(
            "db-1",
            [
                {
                    "content": "auth guide",
                    "score": 0.98,
                    "metadata": {
                        "file_id": "dify-doc-1",
                        "chunk_id": "dify-segment-1",
                        "source": "Dify Doc",
                    },
                }
            ],
        )

    _patch_retrievers(monkeypatch, kb_type="dify", retriever=_fake_retriever)
    monkeypatch.setattr(tools, "_resolve_visible_knowledge_bases_for_query", _fake_visible_kbs)

    runtime = SimpleNamespace(context=SimpleNamespace())
    result = await _run_query_kb(kb_id="db-1", query_text="auth", runtime=runtime)

    assert result == {
        "kb_id": "db-1",
        "results": [
            {
                "id": "dify-segment-1",
                "kb_id": "db-1",
                "file_id": "dify-doc-1",
                "content": "auth guide",
                "metadata": {
                    "file_id": "dify-doc-1",
                    "chunk_id": "dify-segment-1",
                    "source": "Dify Doc",
                    "score": 0.98,
                },
            }
        ],
    }


@pytest.mark.asyncio
async def test_query_kb_returns_plain_result_without_path_injection(monkeypatch) -> None:
    """检索器返回纯文本时原样返回，不包装或注入路径。"""
    async def _fake_retriever(query_text: str, **kwargs):
        """返回纯文本上下文。"""
        assert query_text == "auth"
        return "Milvus context"

    _patch_retrievers(monkeypatch, retriever=_fake_retriever)
    monkeypatch.setattr(tools, "_resolve_visible_knowledge_bases_for_query", _fake_visible_kbs)

    runtime = SimpleNamespace(context=SimpleNamespace())
    result = await _run_query_kb(kb_id="db-1", query_text="auth", runtime=runtime)

    assert result == "Milvus context"


@pytest.mark.asyncio
async def test_query_kb_maps_full_doc_id_and_chunk_metadata(monkeypatch) -> None:
    """检索结果优先映射 full_doc_id/chunk_id，以 chunk_id 作为结果 id 并保留 chunk_index 元数据。"""
    async def _fake_retriever(query_text: str, **kwargs):
        """返回带 full_doc_id、chunk_id、chunk_index 的检索结果。"""
        assert query_text == "auth"
        return KnowledgeBase.build_search_output(
            "db-1",
            [
                {
                    "content": "auth guide",
                    "full_doc_id": "file-1",
                    "chunk_id": "chunk-1",
                    "chunk_index": 3,
                }
            ],
        )

    _patch_retrievers(monkeypatch, retriever=_fake_retriever)
    monkeypatch.setattr(tools, "_resolve_visible_knowledge_bases_for_query", _fake_visible_kbs)

    runtime = SimpleNamespace(context=SimpleNamespace())
    result = await _run_query_kb(kb_id="db-1", query_text="auth", runtime=runtime)

    assert result["results"][0] == {
        "id": "chunk-1",
        "kb_id": "db-1",
        "file_id": "file-1",
        "content": "auth guide",
        "metadata": {"chunk_index": 3},
    }


@pytest.mark.asyncio
async def test_find_kb_document_returns_context_windows(monkeypatch) -> None:
    """文档内定位转发全部查询参数并原样返回上下文窗口结构。"""
    _patch_retrievers(monkeypatch)
    monkeypatch.setattr(tools, "_resolve_visible_knowledge_bases_for_query", _fake_visible_kbs)

    async def _fake_find_file_content(
        kb_id: str,
        file_id: str,
        patterns: list[str],
        *,
        use_regex: bool = False,
        case_sensitive: bool = False,
        max_windows: int = 5,
        window_size: int = 80,
    ):
        """校验定位入参（kb/file/patterns/选项）并返回固定匹配窗口。"""
        assert kb_id == "db-1"
        assert file_id == "file-1"
        assert patterns == ["token"]
        assert use_regex is False
        assert case_sensitive is False
        assert max_windows == 5
        assert window_size == 80
        return {
            "semantic": False,
            "match_mode": "keyword",
            "total_matches": 2,
            "windows": [
                {
                    "start_line": 1,
                    "end_line": 3,
                    "matched_lines": [2],
                    "content": "     1\tintro\n     2\ttoken value\n     3\toutro",
                }
            ],
        }

    monkeypatch.setattr(tools.knowledge_base, "find_file_content", _fake_find_file_content)

    runtime = SimpleNamespace(context=SimpleNamespace())
    result = await _run_find_kb_document(
        kb_id="db-1",
        file_id="file-1",
        patterns=["token"],
        runtime=runtime,
    )

    assert result == {
        "kb_id": "db-1",
        "file_id": "file-1",
        "semantic": False,
        "match_mode": "keyword",
        "total_matches": 2,
        "windows": [
            {
                "start_line": 1,
                "end_line": 3,
                "matched_lines": [2],
                "content": "     1\tintro\n     2\ttoken value\n     3\toutro",
            }
        ],
    }


@pytest.mark.asyncio
async def test_find_kb_document_rejects_dify(monkeypatch) -> None:
    """只读知识库不支持文档内定位，返回只支持检索的提示。"""
    _patch_retrievers(monkeypatch, kb_type="dify")
    monkeypatch.setattr(tools, "_resolve_visible_knowledge_bases_for_query", _fake_visible_kbs)

    runtime = SimpleNamespace(context=SimpleNamespace())
    result = await _run_find_kb_document(
        kb_id="db-1",
        file_id="file-1",
        patterns=["token"],
        runtime=runtime,
    )

    assert "只支持检索" in result


@pytest.mark.asyncio
async def test_open_kb_document_reads_markdown_content_by_default_window(monkeypatch) -> None:
    """默认窗口读取文档前 1800 行，返回带行号内容与分页游标信息。"""
    lines = [f"line {index}" for index in range(1, 2001)]

    _patch_retrievers(monkeypatch)
    monkeypatch.setattr(tools, "_resolve_visible_knowledge_bases_for_query", _fake_visible_kbs)

    async def _fake_open_file_content(kb_id: str, file_id: str, offset: int = 0, limit: int = 1800):
        """校验 kb/file 并按 offset/limit 使用测试窗口构造器返回内容。"""
        assert kb_id == "db-1"
        assert file_id == "file-1"
        return _build_test_window("\n".join(lines), offset=offset, limit=limit)

    monkeypatch.setattr(tools.knowledge_base, "open_file_content", _fake_open_file_content)

    runtime = SimpleNamespace(context=SimpleNamespace())
    result = await _run_open_kb_document(kb_id="db-1", file_id="file-1", runtime=runtime)

    assert result["kb_id"] == "db-1"
    assert result["file_id"] == "file-1"
    assert result["start_line"] == 1
    assert result["end_line"] == 1800
    assert result["total_lines"] == 2000
    assert result["window_size"] == 1800
    assert result["has_more_before"] is False
    assert result["has_more_after"] is True
    assert result["next_offset"] == 1800
    assert "     1\tline 1" in result["content"]
    assert "  1800\tline 1800" in result["content"]


@pytest.mark.asyncio
async def test_open_kb_document_prefers_line_over_offset(monkeypatch) -> None:
    """同时提供 line 与 offset 时以 line 为准转换为 offset，并正确回传窗口边界。"""
    lines = [f"line {index}" for index in range(1, 1001)]

    _patch_retrievers(monkeypatch)
    monkeypatch.setattr(tools, "_resolve_visible_knowledge_bases_for_query", _fake_visible_kbs)

    async def _fake_open_file_content(kb_id: str, file_id: str, offset: int = 0, limit: int = 1800):
        """校验 kb/file 并按 offset/limit 使用测试窗口构造器返回内容。"""
        assert kb_id == "db-1"
        assert file_id == "file-1"
        return _build_test_window("\n".join(lines), offset=offset, limit=limit)

    monkeypatch.setattr(tools.knowledge_base, "open_file_content", _fake_open_file_content)

    runtime = SimpleNamespace(context=SimpleNamespace())
    result = await _run_open_kb_document(
        kb_id="db-1",
        file_id="file-1",
        line=801,
        offset=0,
        window_size=10,
        runtime=runtime,
    )

    assert result["offset"] == 800
    assert result["start_line"] == 801
    assert result["end_line"] == 810
    assert result["has_more_before"] is True
    assert result["has_more_after"] is True
    assert result["next_offset"] == 810
    assert "   801\tline 801" in result["content"]


@pytest.mark.asyncio
async def test_open_kb_document_rejects_invisible_resource(monkeypatch) -> None:
    """不在当前会话可见列表中的 kb_id 返回未启用提示。"""
    async def _fake_visible_kbs(runtime):
        """返回仅包含 db-2 的可见知识库列表。"""
        del runtime
        return [{"kb_id": "db-2", "name": "FAQ"}]

    monkeypatch.setattr(tools, "_resolve_visible_knowledge_bases_for_query", _fake_visible_kbs)

    runtime = SimpleNamespace(context=SimpleNamespace())
    result = await _run_open_kb_document(kb_id="db-1", file_id="file-1", runtime=runtime)

    assert "不存在或当前会话未启用" in result


@pytest.mark.asyncio
async def test_open_kb_document_requires_markdown_content(monkeypatch) -> None:
    """文档缺少解析后的 Markdown 时返回包含原始错误语义的提示。"""
    _patch_retrievers(monkeypatch)
    monkeypatch.setattr(tools, "_resolve_visible_knowledge_bases_for_query", _fake_visible_kbs)

    async def _fake_open_file_content(kb_id: str, file_id: str, offset: int = 0, limit: int = 1800):
        """模拟 open_file_content 抛出无 Markdown 内容异常。"""
        del kb_id, file_id, offset, limit
        raise Exception("文件 file-1 没有解析后的 Markdown 内容")

    monkeypatch.setattr(tools.knowledge_base, "open_file_content", _fake_open_file_content)

    runtime = SimpleNamespace(context=SimpleNamespace())
    result = await _run_open_kb_document(kb_id="db-1", file_id="file-1", runtime=runtime)

    assert "没有解析后的 Markdown 内容" in result


def _search_file_callable():
    """返回 search_file 工具的可调用入口。"""
    return _tool_callable(tools.search_file)


async def _run_search_file(**kwargs):
    """以可等待方式调用 search_file 工具。"""
    return await _run_tool(_search_file_callable(), **kwargs)


@pytest.mark.asyncio
async def test_search_file_requires_kb_name_or_query(monkeypatch) -> None:
    """kb_name 与 query 同时为空时返回必填校验提示。"""
    monkeypatch.setattr(tools, "_resolve_visible_knowledge_bases_for_query", _fake_visible_kbs)

    runtime = SimpleNamespace(context=SimpleNamespace())
    result = await _run_search_file(runtime=runtime)

    assert "不能同时为空" in result


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kwargs", "fake_files", "expected_filenames"),
    [
        (
            {"query": "test"},
            [
                SimpleNamespace(
                    file_id="file-1",
                    filename="test.pdf",
                    file_type="file",
                    status="indexed",
                    created_at=None,
                    updated_at=None,
                    file_size=1024,
                ),
                SimpleNamespace(
                    file_id="file-2",
                    filename="test2.pdf",
                    file_type="file",
                    status="indexed",
                    created_at=None,
                    updated_at=None,
                    file_size=2048,
                ),
                SimpleNamespace(
                    file_id="file-3",
                    filename="other.pdf",
                    file_type="file",
                    status="indexed",
                    created_at=None,
                    updated_at=None,
                    file_size=512,
                ),
            ],
            ["test.pdf", "test2.pdf"],
        ),
        (
            {"kb_name": "FAQ"},
            [
                SimpleNamespace(
                    file_id="file-1",
                    filename="test.pdf",
                    file_type="file",
                    status="indexed",
                    created_at=None,
                    updated_at=None,
                    file_size=1024,
                ),
                SimpleNamespace(
                    file_id="file-2",
                    filename="other.pdf",
                    file_type="file",
                    status="indexed",
                    created_at=None,
                    updated_at=None,
                    file_size=2048,
                ),
            ],
            ["test.pdf", "other.pdf"],
        ),
    ],
)
async def test_search_file_returns_files(monkeypatch, kwargs: dict, fake_files, expected_filenames: list[str]) -> None:
    """按 query 过滤文件名或按 kb_name 返回全部文件，并返回匹配总数与文件列表。"""
    from copiaclaw.repositories.knowledge_file_repository import KnowledgeFileRepository

    monkeypatch.setattr(tools, "_resolve_visible_knowledge_bases_for_query", _fake_visible_kbs)

    async def _fake_search_files(
        self,
        *,
        kb_id,
        filename_query=None,
        statuses=None,
        offset=0,
        limit=100,
        files_only=True,
    ):
        """按 filename_query 过滤替身文件并按分页参数切片，返回当页与总数。"""
        del self, kb_id, statuses, files_only
        matches = [file for file in fake_files if (filename_query or "") in file.filename.lower()]
        return matches[offset : offset + limit], len(matches)

    monkeypatch.setattr(KnowledgeFileRepository, "search_files", _fake_search_files)

    runtime = SimpleNamespace(context=SimpleNamespace())
    result = await _run_search_file(runtime=runtime, **kwargs)

    assert result["total"] == len(expected_filenames)
    assert [file["filename"] for file in result["files"]] == expected_filenames


@pytest.mark.asyncio
async def test_search_file_pagination(monkeypatch) -> None:
    """按 offset/limit 分页返回文件窗口，并在仍有剩余时标记 has_more。"""
    monkeypatch.setattr(tools, "_resolve_visible_knowledge_bases_for_query", _fake_visible_kbs)

    from types import SimpleNamespace as SN

    fake_files = [
        SN(
            file_id=f"file-{i}",
            filename=f"file{i}.pdf",
            file_type="file",
            status="indexed",
            created_at=None,
            updated_at=None,
            file_size=1024 * i,
        )
        for i in range(10)
    ]

    async def _fake_search_files(
        self,
        *,
        kb_id,
        filename_query=None,
        statuses=None,
        offset=0,
        limit=100,
        files_only=True,
    ):
        """返回请求分页窗口并给出固定全量总数。"""
        del self, kb_id, filename_query, statuses, files_only
        return fake_files[offset : offset + limit], len(fake_files)

    from copiaclaw.repositories.knowledge_file_repository import KnowledgeFileRepository

    monkeypatch.setattr(KnowledgeFileRepository, "search_files", _fake_search_files)

    runtime = SimpleNamespace(context=SimpleNamespace())
    result = await _run_search_file(kb_name="FAQ", offset=2, limit=3, runtime=runtime)

    assert result["total"] == 10
    assert len(result["files"]) == 3
    assert result["offset"] == 2
    assert result["limit"] == 3
    assert result["has_more"] is True


@pytest.mark.asyncio
async def test_search_file_rejects_invisible_kb(monkeypatch) -> None:
    """按名称指定不可见知识库时返回不存在或未启用提示。"""
    async def _fake_visible_kbs(runtime):
        """返回不包含目标 FAQ 的可见知识库列表。"""
        del runtime
        return [{"kb_id": "db-2", "name": "Other"}]

    monkeypatch.setattr(tools, "_resolve_visible_knowledge_bases_for_query", _fake_visible_kbs)

    runtime = SimpleNamespace(context=SimpleNamespace())
    result = await _run_search_file(kb_name="FAQ", query="test", runtime=runtime)

    assert "不存在或当前会话未启用" in result


@pytest.mark.asyncio
async def test_search_file_skips_read_only_kbs(monkeypatch) -> None:
    """可见知识库全部为只读类型时返回不支持文件搜索的提示。"""
    async def _fake_visible_read_only_kbs(runtime):
        """返回单个 dify 只读知识库作为可见列表。"""
        del runtime
        return [{"kb_id": "dify-1", "name": "Dify", "kb_type": "dify"}]

    monkeypatch.setattr(tools, "_resolve_visible_knowledge_bases_for_query", _fake_visible_read_only_kbs)

    runtime = SimpleNamespace(context=SimpleNamespace())
    result = await _run_search_file(query="report", runtime=runtime)

    assert "只支持检索，不支持文件搜索" in result


@pytest.mark.asyncio
async def test_search_file_total_reflects_full_set_not_page(monkeypatch) -> None:
    """total/has_more 必须基于全量文件，而非按 limit/offset 截断的窗口。"""
    monkeypatch.setattr(tools, "_resolve_visible_knowledge_bases_for_query", _fake_visible_kbs)

    from types import SimpleNamespace as SN

    fake_files = [
        SN(
            file_id=f"file-{i:02d}",
            filename=f"file{i}.pdf",
            file_type="file",
            status="indexed",
            created_at=None,
            updated_at=None,
            file_size=1024,
        )
        for i in range(50)
    ]

    async def _fake_search_files(
        self,
        *,
        kb_id,
        filename_query=None,
        statuses=None,
        offset=0,
        limit=100,
        files_only=True,
    ):
        """返回请求分页窗口并给出 50 条全量总数。"""
        del self, kb_id, filename_query, statuses, files_only
        return fake_files[offset : offset + limit], len(fake_files)

    from copiaclaw.repositories.knowledge_file_repository import KnowledgeFileRepository

    monkeypatch.setattr(KnowledgeFileRepository, "search_files", _fake_search_files)

    runtime = SimpleNamespace(context=SimpleNamespace())
    result = await _run_search_file(kb_name="FAQ", offset=0, limit=10, runtime=runtime)

    assert result["total"] == 50
    assert len(result["files"]) == 10
    assert result["has_more"] is True


# ========== download_kb_file ==========


def _patch_download_manager(monkeypatch, *, kb_type: str = "milvus", file_download=None):
    """复用 _patch_retrievers 的 _require_kb_supports_documents 真实逻辑，并绑定真实
    get_file_download，仅 mock get_kb_executor 与底层 kb 实例的下载方法——这样
    manager 内部的只读源校验路径会被真正走到，而非被整方法替换绕过。"""
    manager = _patch_retrievers(monkeypatch, kb_type=kb_type)
    manager.get_file_download = MethodType(KnowledgeBaseManager.get_file_download, manager)

    async def fake_get_kb_executor(kb_id: str):
        """返回带注入下载方法的固定知识库执行器。"""
        del kb_id
        return SimpleNamespace(get_file_download=file_download or _async_get_file_download(b"", "file"))

    manager.get_kb_executor = fake_get_kb_executor
    return manager


def _download_kb_file_callable():
    """返回 download_kb_file 工具的可调用入口。"""
    return _tool_callable(tools.download_kb_file)


async def _run_download_kb_file(**kwargs):
    """以可等待方式调用 download_kb_file 工具。"""
    return await _run_tool(_download_kb_file_callable(), **kwargs)


def _patch_output_backend(monkeypatch: pytest.MonkeyPatch):
    """patch 沙盒输出后端为内存文件表替身，返回记录上传文件与构造 scope 的状态对象。"""
    state = SimpleNamespace(files={}, scopes=[])

    class FakeBackend:
        """内存态沙盒后端替身，记录构造 scope 并支持文件存在检查与上传写入。"""
        def __init__(self, **kwargs):
            """记录后端构造参数到共享状态。"""
            state.scopes.append(kwargs)

        def regular_file_exists(self, path):
            """按内存文件表判断目标路径是否存在。"""
            return path in state.files

        def upload_authorized_file_from_path(self, path, source_path):
            """读取本地源文件字节写入内存路径表。"""
            state.files[path] = Path(source_path).read_bytes()

    monkeypatch.setattr(tools, "ProvisionerSandboxBackend", FakeBackend)
    return state


@pytest.mark.asyncio
async def test_download_kb_file_writes_original_to_outputs_and_returns_virtual_path(monkeypatch, tmp_path) -> None:
    """下载原始文件到当前 Workdir 的 outputs 目录，使用 runtime_scope_id 与 uid 构造沙盒 scope，并返回虚拟路径与元数据。"""
    del tmp_path
    sandbox = _patch_output_backend(monkeypatch)

    monkeypatch.setattr(tools, "_resolve_visible_knowledge_bases_for_query", _fake_visible_kbs)
    _patch_download_manager(
        monkeypatch,
        file_download=_async_get_file_download(b"%PDF-1.4 bytes", "report.pdf"),
    )

    runtime = SimpleNamespace(
        context=SimpleNamespace(
            thread_id="child-thread",
            runtime_scope_id="thread-1",
            workdir_relative_path="projects/11111111-1111-4111-8111-111111111111",
            workdir_path="/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111",
            uid="user-1",
        )
    )
    result = await _run_download_kb_file(kb_id="db-1", file_id="file-1", runtime=runtime)

    assert (
        sandbox.files["/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/outputs/report.pdf"]
        == b"%PDF-1.4 bytes"
    )
    assert sandbox.scopes == [
        {
            "thread_id": "thread-1",
            "uid": "user-1",
            "workdir_path": "projects/11111111-1111-4111-8111-111111111111",
            "create_if_missing": True,
        }
    ]
    assert result == {
        "virtual_path": "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/outputs/report.pdf",
        "filename": "report.pdf",
        "media_type": "application/octet-stream",
        "size_bytes": len(b"%PDF-1.4 bytes"),
        "saved_as": "report.pdf",
    }


@pytest.mark.asyncio
async def test_download_kb_file_passes_save_as_argument(monkeypatch, tmp_path) -> None:
    """save_as 指定落盘文件名时按该名称写入 outputs 并回显 saved_as。"""
    del tmp_path
    sandbox = _patch_output_backend(monkeypatch)

    monkeypatch.setattr(tools, "_resolve_visible_knowledge_bases_for_query", _fake_visible_kbs)
    _patch_download_manager(
        monkeypatch,
        file_download=_async_get_file_download(b"xlsx bytes", "origin.xlsx"),
    )

    runtime = SimpleNamespace(
        context=SimpleNamespace(
            thread_id="thread-1",
            runtime_scope_id="thread-1",
            workdir_relative_path="projects/11111111-1111-4111-8111-111111111111",
            workdir_path="/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111",
            uid="user-1",
        )
    )
    result = await _run_download_kb_file(kb_id="db-1", file_id="file-1", save_as="renamed.xlsx", runtime=runtime)

    assert (
        sandbox.files["/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/outputs/renamed.xlsx"]
        == b"xlsx bytes"
    )
    assert result["saved_as"] == "renamed.xlsx"


@pytest.mark.asyncio
async def test_download_kb_file_rejects_invisible_resource(monkeypatch) -> None:
    """目标知识库不在当前会话可见范围时返回未启用提示。"""
    async def _visible_kbs(runtime):
        """返回不包含 db-1 的可见知识库列表。"""
        del runtime
        return [{"kb_id": "db-2", "name": "Other"}]

    monkeypatch.setattr(tools, "_resolve_visible_knowledge_bases_for_query", _visible_kbs)

    runtime = SimpleNamespace(context=SimpleNamespace())
    result = await _run_download_kb_file(kb_id="db-1", file_id="file-1", runtime=runtime)

    assert "不存在或当前会话未启用" in result


@pytest.mark.asyncio
async def test_download_kb_file_rejects_readonly_knowledge_base(monkeypatch) -> None:
    """dify 等只读源不支持下载原文件，manager.get_file_download 内部应在校验阶段
    抛 ValueError，使底层下载方法不被调用，工具层转换为清晰提示。"""
    monkeypatch.setattr(tools, "_resolve_visible_knowledge_bases_for_query", _fake_visible_kbs)

    not_called = {"flag": False}

    async def _must_not_download(*args, **kwargs):
        """记录调用并断言只读知识库不应触达底层下载方法。"""
        not_called["flag"] = True
        raise AssertionError("只读知识库不应调用 get_file_download")

    _patch_download_manager(monkeypatch, kb_type="dify", file_download=_must_not_download)

    runtime = SimpleNamespace(context=SimpleNamespace(thread_id="thread-1", uid="user-1"))
    result = await _run_download_kb_file(kb_id="db-1", file_id="file-1", runtime=runtime)

    assert not_called["flag"] is False
    assert "只支持检索" in result


@pytest.mark.asyncio
async def test_download_kb_file_requires_kb_and_file_id(monkeypatch) -> None:
    """kb_id 或 file_id 为空时分别返回参数缺失提示。"""
    monkeypatch.setattr(tools, "_resolve_visible_knowledge_bases_for_query", _fake_visible_kbs)
    runtime = SimpleNamespace(context=SimpleNamespace())

    assert "请提供 kb_id" in await _run_download_kb_file(kb_id="", file_id="file-1", runtime=runtime)
    assert "请提供 file_id" in await _run_download_kb_file(kb_id="db-1", file_id="", runtime=runtime)


@pytest.mark.asyncio
async def test_download_kb_file_missing_sandbox_context_returns_error(monkeypatch, tmp_path) -> None:
    """runtime 缺少沙盒 scope 字段时返回沙盒上下文错误。"""
    monkeypatch.setattr(tools, "_resolve_visible_knowledge_bases_for_query", _fake_visible_kbs)
    _patch_download_manager(
        monkeypatch,
        file_download=_async_get_file_download(b"bytes", "report.pdf"),
    )

    runtime = SimpleNamespace(context=SimpleNamespace())
    result = await _run_download_kb_file(kb_id="db-1", file_id="file-1", runtime=runtime)

    assert "沙盒上下文" in result


def test_resolve_download_output_path_strips_directory_and_avoids_traversal() -> None:
    """save_as 含目录或路径穿越时，必须被剥离成纯文件名并落在 outputs 下。"""
    data = {"filename": "report.pdf"}
    backend = SimpleNamespace(regular_file_exists=lambda _path: False)
    path = tools._resolve_download_output_path(
        backend,
        "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111",
        data,
        "file-1",
        "../../../etc/passwd",
    )

    assert path == "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/outputs/passwd"


def test_resolve_download_output_path_appends_suffix_on_conflict() -> None:
    """目标文件名已存在时，追加 _1 / _2 后缀直到不冲突。"""
    data = {"filename": "report.pdf"}
    existing = {
        "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/outputs/report.pdf",
        "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/outputs/report_1.pdf",
    }
    backend = SimpleNamespace(regular_file_exists=lambda path: path in existing)
    path = tools._resolve_download_output_path(
        backend,
        "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111",
        data,
        "file-1",
        None,
    )

    assert path == "/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111/outputs/report_2.pdf"


def _async_get_file_download(content: bytes, filename: str):
    """构造返回固定文件内容与文件名的异步下载方法替身。"""
    async def _impl(kb_id: str, file_id: str, variant: str = "original"):
        """忽略标识参数并返回固定下载结果字典。"""
        del kb_id, file_id, variant
        return {
            "filename": filename,
            "content": content,
            "media_type": "application/octet-stream",
        }

    return _impl
