"""测试分块 token 上限保护：general parser 对超长 chunk 的硬切分。

nlp.py / general.py 只依赖 re 和标准库，用 sys.modules 占位绕过 copiaclaw 包的
重依赖链（langchain / pydantic / .env 配置等），实现纯单元测试。
跑完后清理 sys.modules，避免污染其他测试。
"""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

_PKG = Path(__file__).resolve().parents[2] / "package"

_STUB_NAMES = [
    "copiaclaw",
    "copiaclaw.knowledge",
    "copiaclaw.knowledge.chunking",
    "copiaclaw.knowledge.chunking.ragflow_like",
    "copiaclaw.knowledge.chunking.ragflow_like.parsers",
    "copiaclaw.knowledge.chunking.ragflow_like.nlp",
    "copiaclaw.knowledge.chunking.ragflow_like.parsers.general",
]

# 由 _isolated_modules fixture 在运行时注入
nlp = None  # type: ignore[assignment]
general = None  # type: ignore[assignment]


@pytest.fixture(autouse=True, scope="module")
def _isolated_modules():
    """在模块级加载 nlp/general，跑完后清理 sys.modules 避免污染其他测试。"""
    saved = {name: sys.modules.get(name) for name in _STUB_NAMES}

    for name in _STUB_NAMES[:5]:
        sys.modules.setdefault(name, types.ModuleType(name))

    def _load(name: str, rel: str):
        """按文件路径加载指定模块并注册到 sys.modules 后执行。"""
        spec = importlib.util.spec_from_file_location(name, _PKG / rel)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
        return mod

    _nlp = _load(
        "copiaclaw.knowledge.chunking.ragflow_like.nlp",
        "copiaclaw/knowledge/chunking/ragflow_like/nlp.py",
    )
    sys.modules["copiaclaw.knowledge.chunking.ragflow_like"].nlp = _nlp  # type: ignore[attr-defined]

    _general = _load(
        "copiaclaw.knowledge.chunking.ragflow_like.parsers.general",
        "copiaclaw/knowledge/chunking/ragflow_like/parsers/general.py",
    )

    # 注入模块级变量供测试用例访问
    global nlp, general  # noqa: PLW0603
    nlp = _nlp
    general = _general

    yield

    # 清理：恢复原始状态
    for name in _STUB_NAMES:
        if saved[name] is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = saved[name]


# ── nlp.hard_split_by_token_limit ──────────────────────────────────


class TestHardSplitByTokenLimit:
    """覆盖 nlp.hard_split_by_token_limit 的超限硬切分契约：短文本与空输入、中英文长文本切分、可选硬上限合并尾块与零上限兜底。"""
    @pytest.mark.parametrize("text", ["这是一段短文本", "，。！？"])
    def test_short_text_unchanged(self, text):
        """验证未超限短文本（含纯标点）原样返回单 chunk。"""
        result = nlp.hard_split_by_token_limit(text, 512)
        assert result == [text]

    def test_splits_long_chinese_text(self):
        """验证超长中文文本切分后每块 token 数不超过上限。"""
        text = "测试内容" * 300  # 约 600 个 CJK token
        result = nlp.hard_split_by_token_limit(text, 512)
        assert len(result) > 1
        for chunk in result:
            assert nlp.count_tokens(chunk) <= 512

    def test_optional_hard_limit_keeps_slightly_oversized_text(self):
        """验证配置 hard_limit_token_num 后略超基础上限但低于硬上限的文本不被切分。"""
        text = "内容" * 300  # 600 个 CJK token
        result = nlp.hard_split_by_token_limit(text, 512, hard_limit_token_num=768)
        assert result == [text]

    def test_optional_hard_limit_merges_short_tail(self):
        """验证硬上限允许将短尾块并入前一块，得到 512+758 两段。"""
        text = "内容" * 635  # 1270 个 CJK token -> 512 + 512 + 246
        result = nlp.hard_split_by_token_limit(text, 512, hard_limit_token_num=768)
        assert len(result) == 2
        assert [nlp.count_tokens(chunk) for chunk in result] == [512, 758]

    def test_splits_long_english_text(self):
        """验证超长英文文本切分后每块 token 数不超过上限。"""
        text = "hello world " * 1000  # 约 2000 个单词 token
        result = nlp.hard_split_by_token_limit(text, 512)
        assert len(result) > 1
        for chunk in result:
            assert nlp.count_tokens(chunk) <= 512

    def test_empty_text_returns_empty(self):
        """验证空字符串返回空列表。"""
        assert nlp.hard_split_by_token_limit("", 512) == []

    def test_whitespace_only_returns_empty(self):
        """验证纯空白文本返回空列表。"""
        assert nlp.hard_split_by_token_limit("   \n\t  ", 512) == []

    def test_zero_limit_floors_to_one(self):
        """验证 token 上限为 0 时按 1 处理，每个单词独立成块。"""
        text = "a b c"  # 3 个独立 token（单词）
        result = nlp.hard_split_by_token_limit(text, 0)
        # max_tokens = max(0, 1) = 1, 每个 token 单独一个 chunk
        assert result == ["a", "b", "c"]


# ── general._ensure_chunk_token_limit ──────────────────────────────


class TestEnsureChunkTokenLimit:
    """覆盖 general._ensure_chunk_token_limit：合法块透传、超限块切分与尾块合并、空块过滤及零上限去空白。"""
    @pytest.mark.parametrize(
        "chunks",
        [
            ["短文本一", "短文本二", "短文本三"],
            ["短文本", "内容" * 300, "短文本二"],
        ],
    )
    def test_chunks_within_limit_pass_through(self, chunks):
        """验证未超限 chunk 列表原样返回。"""
        result = general._ensure_chunk_token_limit(chunks, 512)
        assert result == chunks

    def test_oversized_chunk_gets_split_with_merged_tail(self):
        """验证中间超限块被切分并保留首尾相邻块顺序，尾块按硬上限合并。"""
        long_text = "内容" * 635  # 1270 个 CJK token -> 512 + 758
        chunks = ["短文本", long_text, "短文本二"]
        result = general._ensure_chunk_token_limit(chunks, 512)
        assert result[0] == "短文本"
        assert result[-1] == "短文本二"
        middle_chunks = result[1:-1]
        assert len(middle_chunks) == 2
        assert [nlp.count_tokens(chunk) for chunk in middle_chunks] == [512, 758]

    def test_empty_chunks_filtered(self):
        """验证空字符串与纯空白 chunk 被过滤。"""
        chunks = ["有效文本", "", "   ", "另一段"]
        result = general._ensure_chunk_token_limit(chunks, 512)
        assert result == ["有效文本", "另一段"]

    def test_zero_limit_returns_stripped(self):
        """验证上限为 0 时仍去除各块首尾空白。"""
        chunks = ["  文本一  ", "文本二"]
        result = general._ensure_chunk_token_limit(chunks, 0)
        assert result == ["文本一", "文本二"]


# ── general.chunk_markdown 集成 ────────────────────────────────────


class TestGeneralChunkMarkdown:
    """覆盖 general.chunk_markdown 端到端分块契约：正常文档、超长单行切分、空文档，以及默认配置沿用 512 token 上限。"""
    def test_normal_document_chunks_within_limit(self):
        """验证普通 Markdown 文档分块均不超过配置 token 上限。"""
        doc = "# 标题\n\n第一段内容\n\n第二段内容\n\n第三段内容"
        chunks = general.chunk_markdown(doc, {"chunk_token_num": 512})
        assert len(chunks) > 0
        for chunk in chunks:
            assert nlp.count_tokens(chunk) <= 512

    def test_oversized_single_line_gets_split(self):
        """验证超长单行被切分为多块且每块不超过硬上限 768。"""
        long_line = "运维知识" * 800  # 约 3200 个 CJK token
        doc = f"# 运维知识库\n\n{long_line}"
        chunks = general.chunk_markdown(doc, {"chunk_token_num": 512})
        assert len(chunks) > 1
        for chunk in chunks:
            assert nlp.count_tokens(chunk) <= 768

    def test_empty_document_returns_empty(self):
        """验证空文档返回空分块列表。"""
        assert general.chunk_markdown("", {"chunk_token_num": 512}) == []

    def test_default_config_uses_512(self):
        """验证未传 chunk_token_num 时默认按 512 切分并产生预期块 token 计数。"""
        doc = "测试\n" * 400  # 约 800 token；默认值错误放宽到 1024 时不会切分
        chunks = general.chunk_markdown(doc)
        token_counts = [nlp.count_tokens(chunk) for chunk in chunks]
        assert token_counts == [514, 286]
