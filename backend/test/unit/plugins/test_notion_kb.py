"""NotionKB 单元测试：覆盖连接参数配置与校验、页面检索映射、页面 Markdown 打开/查找及错误降级。"""
from __future__ import annotations

import pytest

from copiaclaw.knowledge.implementations.notion import NOTION_DEFAULT_VERSION, NotionAPIError, NotionKB
from copiaclaw.knowledge.read_models import KnowledgeBaseConfig


PAGE_ID = "page-1"
DATA_SOURCE_ID = "ds-1"


PAGE = {
    "object": "page",
    "id": PAGE_ID,
    "url": "https://www.notion.so/page-1",
    "created_time": "2026-01-01T00:00:00.000Z",
    "last_edited_time": "2026-01-02T00:00:00.000Z",
    "parent": {"type": "data_source_id", "data_source_id": DATA_SOURCE_ID},
    "properties": {
        "Name": {"type": "title", "title": [{"plain_text": "Reasoning Paper"}]},
        "Abstract": {"type": "rich_text", "rich_text": [{"plain_text": "Chain of thought reasoning"}]},
    },
}


BLOCKS = {
    PAGE_ID: [
        {
            "object": "block",
            "id": "block-1",
            "type": "paragraph",
            "has_children": False,
            "paragraph": {"rich_text": [{"plain_text": "This page discusses reasoning models."}]},
        },
        {
            "object": "block",
            "id": "block-2",
            "type": "heading_2",
            "has_children": False,
            "heading_2": {"rich_text": [{"plain_text": "Evaluation"}]},
        },
    ]
}


class _FakeNotionClient:
    """按固定页面与块数据模拟 NotionClient 的上下文管理与 API 读取。"""
    def __init__(self, token: str, notion_version: str) -> None:
        """保存 token 与 API 版本，供断言连接配置。"""
        self.token = token
        self.notion_version = notion_version

    async def __aenter__(self):
        """返回自身以模拟异步上下文管理器。"""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """不吞异常，返回 False。"""
        return False

    async def search_pages(self, query_text: str, limit: int) -> list[dict]:
        """忽略查询与上限并返回固定 PAGE 候选。"""
        del query_text, limit
        return [PAGE]

    async def query_data_source(self, data_source_id: str, limit: int) -> list[dict]:
        """断言 Data Source ID 匹配并返回固定 PAGE。"""
        del limit
        assert data_source_id == DATA_SOURCE_ID
        return [PAGE]

    async def retrieve_page(self, page_id: str) -> dict:
        """断言请求的页面 ID 并返回固定 PAGE。"""
        assert page_id == PAGE_ID
        return PAGE

    async def retrieve_block_children(self, block_id: str, limit: int) -> list[dict]:
        """按块 ID 返回预置 BLOCKS，缺失时返回空列表。"""
        del limit
        return BLOCKS.get(block_id, [])


class _FailingNotionClient(_FakeNotionClient):
    """在搜索页面时抛出 NotionAPIError 的失败客户端替身。"""
    async def search_pages(self, query_text: str, limit: int) -> list[dict]:
        """抛出 NotionAPIError 以验证查询降级为空。"""
        del query_text, limit
        raise NotionAPIError("boom")


class _UnknownParentNotionClient(_FakeNotionClient):
    """将页面 parent 改为其他页面 ID 以验证 Data Source 归属校验。"""
    async def retrieve_page(self, page_id: str) -> dict:
        """返回 parent 指向无关页面的 PAGE 变体。"""
        page = await super().retrieve_page(page_id)
        return {**page, "parent": {"type": "page_id", "page_id": "other-page"}}


@pytest.fixture
def notion_kb(tmp_path):
    """构造基于临时目录的 NotionKB 与启用固定 Data Source 的配置对象。"""
    kb = NotionKB(str(tmp_path))
    additional_params = {
        "notion_token": "token",
        "notion_data_source_id": DATA_SOURCE_ID,
        "notion_version": NOTION_DEFAULT_VERSION,
    }
    config = KnowledgeBaseConfig(
        kb_id="kb_notion",
        kb_type="notion",
        query_params={"options": {}},
        additional_params=additional_params,
    )
    return kb, config


def test_notion_create_params_config_and_validation(monkeypatch):
    """验证创建参数字段顺序，规范化会裁剪空白、应用默认版本且不混入 chunk 预设字段。"""
    monkeypatch.delenv("NOTION_TOKEN", raising=False)
    monkeypatch.delenv("NOTION_API_KEY", raising=False)

    config = NotionKB.get_create_params_config()
    keys = [option["key"] for option in config["options"]]
    assert keys == ["notion_token", "notion_data_source_id", "notion_version"]

    params = NotionKB.normalize_additional_params(
        {
            "notion_token": " token ",
            "notion_data_source_id": " ds-1 ",
            "notion_version": " 2026-03-11 ",
        }
    )
    assert params == {
        "notion_token": "token",
        "notion_data_source_id": DATA_SOURCE_ID,
        "notion_version": NOTION_DEFAULT_VERSION,
    }
    assert "chunk_preset_id" not in params


def test_notion_validation_accepts_env_token(monkeypatch):
    """验证未提供 notion_token 时接受环境变量 token，并将参数中的 token 规范化为空串。"""
    monkeypatch.setenv("NOTION_TOKEN", "env-token")
    params = NotionKB.normalize_additional_params({"notion_data_source_id": DATA_SOURCE_ID})
    assert params["notion_token"] == ""
    assert params["notion_data_source_id"] == DATA_SOURCE_ID


def test_notion_validation_rejects_missing_params(monkeypatch):
    """验证缺少 data_source_id 或可用 token 时抛出包含字段名的 ValueError。"""
    monkeypatch.delenv("NOTION_TOKEN", raising=False)
    monkeypatch.delenv("NOTION_API_KEY", raising=False)

    with pytest.raises(ValueError, match="notion_data_source_id"):
        NotionKB.normalize_additional_params({"notion_token": "token"})

    with pytest.raises(ValueError, match="notion_token"):
        NotionKB.normalize_additional_params({"notion_data_source_id": DATA_SOURCE_ID})


@pytest.mark.asyncio
async def test_notion_kb_aquery_maps_pages(monkeypatch, notion_kb):
    """验证 aquery 命中页面并返回包含来源、页面 ID、chunk 定位与 Notion URL 的片段。"""
    kb, config = notion_kb
    monkeypatch.setattr("copiaclaw.knowledge.implementations.notion._NotionClient", _FakeNotionClient)

    result = await kb.aquery(
        "reasoning",
        "kb_notion",
        config=config,
    )

    assert len(result) == 1
    assert "reasoning" in result[0]["content"].lower()
    assert result[0]["score"] > 0
    assert result[0]["metadata"]["source"] == "Reasoning Paper"
    assert result[0]["metadata"]["file_id"] == PAGE_ID
    assert result[0]["metadata"]["chunk_id"].startswith(f"{PAGE_ID}:")
    assert result[0]["metadata"]["notion_url"] == "https://www.notion.so/page-1"


@pytest.mark.asyncio
async def test_notion_open_file_content_uses_page_markdown(monkeypatch, notion_kb):
    """验证打开文件时按 offset/limit 返回页面 Markdown 窗口及分页标记。"""
    kb, config = notion_kb
    monkeypatch.setattr("copiaclaw.knowledge.implementations.notion._NotionClient", _FakeNotionClient)

    result = await kb.open_file_content(
        "kb_notion",
        PAGE_ID,
        offset=0,
        limit=3,
        additional_params=config.additional_params,
    )

    assert result["start_line"] == 1
    assert result["end_line"] == 3
    assert result["has_more_after"] is True
    assert "Reasoning Paper" in result["content"]


@pytest.mark.asyncio
async def test_notion_find_file_content_uses_page_markdown(monkeypatch, notion_kb):
    """验证页内查找返回关键词模式、匹配计数与命中窗口。"""
    kb, config = notion_kb
    monkeypatch.setattr("copiaclaw.knowledge.implementations.notion._NotionClient", _FakeNotionClient)

    result = await kb.find_file_content(
        "kb_notion",
        PAGE_ID,
        ["models"],
        window_size=4,
        additional_params=config.additional_params,
    )

    assert result["match_mode"] == "keyword"
    assert result["total_matches"] == 1
    assert result["windows"]
    assert "reasoning models" in result["windows"][0]["content"]


@pytest.mark.asyncio
async def test_notion_open_file_content_rejects_unknown_parent(monkeypatch, notion_kb):
    """验证页面不属于当前 Data Source 时拒绝打开。"""
    kb, config = notion_kb
    monkeypatch.setattr("copiaclaw.knowledge.implementations.notion._NotionClient", _UnknownParentNotionClient)

    with pytest.raises(ValueError, match="不属于当前 Data Source"):
        await kb.open_file_content("kb_notion", PAGE_ID, additional_params=config.additional_params)


@pytest.mark.asyncio
async def test_notion_kb_aquery_error_returns_empty(monkeypatch, notion_kb):
    """验证 Notion API 异常被记录并降级为空结果而非向上抛出。"""
    kb, config = notion_kb
    monkeypatch.setattr("copiaclaw.knowledge.implementations.notion._NotionClient", _FailingNotionClient)

    result = await kb.aquery(
        "reasoning",
        "kb_notion",
        config=config,
    )

    assert result == []
