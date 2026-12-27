"""Langfuse Agent 评估命令的单元测试。

用假 Langfuse dataset 与假 CopiaClaw 客户端验证 query 提取、remote 凭据复用、超时传递、结果格式化与部分失败判定。"""
from __future__ import annotations

import io
from types import SimpleNamespace

import pytest
from rich.console import Console

from copiaclaw_cli.agent_eval import (
    AgentEvalError,
    AgentEvalOptions,
    build_langfuse_client,
    extract_query,
    run_langfuse_agent_experiment,
)
from copiaclaw_cli.config import ConfigStore, Remote


class FakeResult:
    """模拟 Langfuse experiment item 结果对象。"""
    def __init__(self, outputs: list[str]):
        """保存逐项输出，并把首个输出作为最终 output（列表为空时为空字符串）。"""
        self.item_results = outputs
        self.output = outputs[0] if outputs else ""

    @classmethod
    def single(cls, output: str):
        """用单个输出构造结果对象。"""
        return cls([output])

    def format(self, *, include_item_results: bool) -> str:
        """返回带前缀的格式化输出，并断言调用方要求包含逐项结果。"""
        assert include_item_results is True
        return f"formatted: {self.output}"


class FakeDataset:
    """模拟只含单个 item 且同步执行 experiment task 的 Langfuse dataset。"""
    def __init__(self, item, *, result: FakeResult | None = None):
        """保存 item、items 列表与可选结果对象，并初始化 run_kwargs 记录。"""
        self.item = item
        self.items = [item]
        self.result = result
        self.run_kwargs = None

    def run_experiment(self, **kwargs):
        """记录 run_experiment 参数，执行 task 并返回指定结果或包装其输出。"""
        self.run_kwargs = kwargs
        output = kwargs["task"](item=self.item)
        return self.result or FakeResult.single(output)


class FakePartialDataset:
    """模拟只执行部分 item 却返回整体结果的 dataset，用于触发部分结果检测。"""
    def __init__(self):
        """构造两个 item 并初始化 run_kwargs 记录。"""
        self.items = [
            SimpleNamespace(id="item-1", input="hello"),
            SimpleNamespace(id="item-2", input="world"),
        ]
        self.run_kwargs = None

    def run_experiment(self, **kwargs):
        """仅对第一个 item 执行 task 并返回成功结果，遗漏第二个 item。"""
        self.run_kwargs = kwargs
        kwargs["task"](item=self.items[0])
        return FakeResult.single("final answer")


class FakeLangfuse:
    """模拟只提供 get_dataset 与 flush 的 Langfuse 客户端。"""
    def __init__(self, dataset):
        """保存预设 dataset 并初始化 flush 计数。"""
        self.dataset = dataset
        self.flushed = 0

    def get_dataset(self, name: str):
        """断言请求的 dataset 名称为 agent-eval-smoke 并返回预设 dataset。"""
        assert name == "agent-eval-smoke"
        return self.dataset

    def flush(self):
        """记录一次 flush 调用。"""
        self.flushed += 1


class FakeCopiaClawClient:
    """记录 run_agent_eval 调用参数并返回固定成功结果的假客户端。"""
    calls = []

    def __init__(self, remote: Remote, timeout: float = 30.0):
        """保存 remote 与 timeout，保持与真实客户端一致的构造签名。"""
        self.remote = remote
        self.timeout = timeout

    def __enter__(self):
        """返回自身以支持 with 语句。"""
        return self

    def __exit__(self, *_exc):
        """退出上下文时不执行额外清理。"""
        return None

    def run_agent_eval(self, **kwargs):
        """记录 remote、客户端超时与 kwargs，并返回固定 completed 响应。"""
        self.calls.append({"remote": self.remote, "client_timeout": self.timeout, "kwargs": kwargs})
        return {"status": "completed", "output": "final answer"}


def _console():
    """创建写入内存缓冲区且非终端模式的 Console。"""
    return Console(file=io.StringIO(), force_terminal=False)


def test_build_langfuse_client_requires_credentials(monkeypatch):
    """验证缺少 Langfuse 凭据环境变量时在构造客户端前抛出明确错误。"""
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)

    with pytest.raises(AgentEvalError, match="LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY"):
        build_langfuse_client()


def test_extract_query_supports_string_and_common_fields():
    """验证 extract_query 支持纯字符串以及 query/question/prompt 字段。"""
    assert extract_query("hello") == "hello"
    assert extract_query({"query": "hello"}) == "hello"
    assert extract_query({"question": "hello"}) == "hello"
    assert extract_query({"prompt": "hello"}) == "hello"


def test_extract_query_rejects_unrecognized_input():
    """验证无法识别的 input 字段会抛出 AgentEvalError。"""
    with pytest.raises(AgentEvalError, match="无法从 Langfuse dataset item input 中提取 query"):
        extract_query({"text": "hello"})


def test_run_langfuse_agent_experiment_uses_remote_api_key(tmp_path):
    """验证实验复用 remote API Key、传递选项与超时、生成 eval 请求元数据并在格式化输出后 flush。"""
    store = ConfigStore(tmp_path / "config.toml")
    config = store.load()
    remote = config.get_remote("local")
    remote.api_key = "yxkey_local"
    store.save(config)
    dataset = FakeDataset(SimpleNamespace(id="item-1", input={"query": "2+2=?"}))
    langfuse = FakeLangfuse(dataset)
    console = _console()
    FakeCopiaClawClient.calls = []

    run_langfuse_agent_experiment(
        store,
        None,
        AgentEvalOptions(
            dataset_name="agent-eval-smoke",
            agent_slug="default-chatbot",
            experiment_name="exp-1",
            max_concurrency=2,
            timeout_seconds=123,
        ),
        console,
        langfuse_factory=lambda: langfuse,
        client_factory=FakeCopiaClawClient,
    )

    assert dataset.run_kwargs["name"] == "exp-1"
    assert dataset.run_kwargs["max_concurrency"] == 2
    assert dataset.run_kwargs["metadata"] == {
        "source": "agent_evaluation",
        "agent_slug": "default-chatbot",
        "dataset_name": "agent-eval-smoke",
        "remote": "local",
    }
    call = FakeCopiaClawClient.calls[0]
    assert call["remote"].name == "local"
    assert call["client_timeout"] == 123
    assert call["kwargs"]["query"] == "2+2=?"
    assert call["kwargs"]["agent_slug"] == "default-chatbot"
    assert "api_key" not in call["kwargs"]
    assert call["kwargs"]["timeout_seconds"] == 123
    assert call["kwargs"]["evaluation"] == {
        "dataset_name": "agent-eval-smoke",
        "dataset_item_id": "item-1",
        "experiment_name": "exp-1",
    }
    assert call["kwargs"]["meta"]["request_id"].startswith("eval-")
    assert "formatted: final answer" in console.file.getvalue()
    assert langfuse.flushed == 1


def test_run_langfuse_agent_experiment_requires_login(tmp_path):
    """验证未登录 remote 在创建 Langfuse 实验前抛出登录错误。"""
    store = ConfigStore(tmp_path / "config.toml")

    with pytest.raises(AgentEvalError, match="remote 尚未登录"):
        run_langfuse_agent_experiment(
            store,
            None,
            AgentEvalOptions(dataset_name="agent-eval-smoke", agent_slug="default-chatbot"),
            _console(),
            langfuse_factory=lambda: FakeLangfuse(FakeDataset(SimpleNamespace(id="1", input="hello"))),
            client_factory=FakeCopiaClawClient,
        )


def test_run_langfuse_agent_experiment_rejects_partial_langfuse_results(tmp_path):
    """验证 Langfuse item 数量与成功写入数不一致时抛出部分结果错误。"""
    store = ConfigStore(tmp_path / "config.toml")
    config = store.load()
    config.get_remote("local").api_key = "yxkey_local"
    store.save(config)
    langfuse = FakeLangfuse(FakePartialDataset())
    FakeCopiaClawClient.calls = []

    with pytest.raises(AgentEvalError, match="1/2 个 item 成功写入"):
        run_langfuse_agent_experiment(
            store,
            None,
            AgentEvalOptions(
                dataset_name="agent-eval-smoke",
                agent_slug="default-chatbot",
                experiment_name="exp-1",
            ),
            _console(),
            langfuse_factory=lambda: langfuse,
            client_factory=FakeCopiaClawClient,
        )
