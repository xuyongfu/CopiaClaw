"""PaddleOCR API 解析器测试：覆盖 VL/PP-OCRv6 请求载荷、URL 输入、轮询、失败与 token 健康检查及 Markdown 图片上传。"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

import copiaclaw.knowledge.parser.paddleocr_api as paddleocr_api
from copiaclaw.knowledge.parser.base import DocumentParserException
from copiaclaw.knowledge.parser.paddleocr_api import PaddleOCRPPOCRv6Parser, PaddleOCRVLParser


@dataclass
class FakeResponse:
    """模拟 requests 响应的轻量数据类。"""
    status_code: int
    json_body: dict[str, Any] | None = None
    text: str = ""
    content: bytes = b""
    headers: dict[str, str] | None = None

    def json(self) -> dict[str, Any]:
        """断言存在 JSON 主体并返回解析结果。"""
        assert self.json_body is not None
        return self.json_body


def _build_file(tmp_path: Path, suffix: str = ".png") -> Path:
    """在临时目录创建指定后缀的假图片文件并返回路径。"""
    file_path = tmp_path / f"sample{suffix}"
    file_path.write_bytes(b"fake image")
    return file_path


def test_paddleocr_vl_submits_model_specific_payload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """PaddleOCRVLParser 提交 VL 模型专属载荷，只保留允许的 optional_payload 开关，并返回 Markdown 文本。"""
    file_path = _build_file(tmp_path)
    submitted: dict[str, Any] = {}

    def fake_post(url, headers=None, data=None, files=None, json=None, timeout=None):  # noqa: A002
        """记录提交 URL/表单/文件并返回带 jobId 的创建响应。"""
        submitted["url"] = url
        submitted["data"] = data
        submitted["json"] = json
        submitted["files"] = files
        return FakeResponse(200, {"code": 0, "data": {"jobId": "job-vl"}})

    def fake_get(url, headers=None, timeout=None):
        """轮询任务返回 done，并返回含 layoutParsingResults 的结果 JSON。"""
        if url.endswith("/job-vl"):
            return FakeResponse(200, {"data": {"state": "done", "resultUrl": {"jsonUrl": "https://result.test/vl"}}})
        row = {
            "result": {
                "layoutParsingResults": [
                    {"markdown": {"text": "VL markdown", "images": {}}, "outputImages": {"debug": "ignored"}}
                ]
            }
        }
        return FakeResponse(200, text=json.dumps(row))

    monkeypatch.setattr(paddleocr_api.requests, "post", fake_post)
    monkeypatch.setattr(paddleocr_api.requests, "get", fake_get)

    parser = PaddleOCRVLParser(api_token="token")
    result = parser.process_file(
        str(file_path),
        params={
            "optional_payload": {
                "useChartRecognition": True,
                "useTextlineOrientation": True,
                "ignored": True,
            }
        },
    )

    assert result == "VL markdown"
    assert submitted["data"]["model"] == "PaddleOCR-VL-1.6"
    optional_payload = json.loads(submitted["data"]["optionalPayload"])
    assert optional_payload == {
        "useDocOrientationClassify": False,
        "useDocUnwarping": False,
        "useChartRecognition": True,
    }


def test_paddleocr_pp_ocrv6_submits_model_specific_payload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """PaddleOCRPPOCRv6Parser 提交 PP-OCRv6 载荷、过滤不支持的 optional_payload 开关，并拼接非空识别文本。"""
    file_path = _build_file(tmp_path)
    submitted: dict[str, Any] = {}

    def fake_post(url, headers=None, data=None, files=None, json=None, timeout=None):  # noqa: A002
        """记录提交表单数据并返回带 jobId 的响应。"""
        submitted["data"] = data
        return FakeResponse(200, {"data": {"jobId": "job-ocr"}})

    def fake_get(url, headers=None, timeout=None):
        """轮询返回 done 及带 ocrResults 的结果 JSON。"""
        if url.endswith("/job-ocr"):
            return FakeResponse(200, {"data": {"state": "done", "resultUrl": {"jsonUrl": "https://result.test/ocr"}}})
        row = {
            "result": {
                "ocrResults": [
                    {"prunedResult": {"rec_texts": ["PaddleOCR API Test", "", "Invoice total: 123.45"]}}
                ]
            }
        }
        return FakeResponse(200, text=json.dumps(row))

    monkeypatch.setattr(paddleocr_api.requests, "post", fake_post)
    monkeypatch.setattr(paddleocr_api.requests, "get", fake_get)

    parser = PaddleOCRPPOCRv6Parser(api_token="token")
    result = parser.process_file(
        str(file_path),
        params={
            "optional_payload": {
                "useTextlineOrientation": True,
                "useChartRecognition": True,
                "ignored": True,
            }
        },
    )

    assert result == "PaddleOCR API Test\nInvoice total: 123.45"
    assert submitted["data"]["model"] == "PP-OCRv6"
    optional_payload = json.loads(submitted["data"]["optionalPayload"])
    assert optional_payload == {
        "useDocOrientationClassify": False,
        "useDocUnwarping": False,
        "useTextlineOrientation": True,
    }


def test_paddleocr_url_input_uses_json_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    """URL 输入改用 application/json 的 fileUrl 载荷提交，不携带 multipart 数据与文件。"""
    submitted: dict[str, Any] = {}

    def fake_post(url, headers=None, data=None, files=None, json=None, timeout=None):  # noqa: A002
        """记录请求头及载荷字段并返回带 jobId 的响应。"""
        submitted["headers"] = headers
        submitted["data"] = data
        submitted["files"] = files
        submitted["json"] = json
        return FakeResponse(200, {"data": {"jobId": "job-url"}})

    def fake_get(url, headers=None, timeout=None):
        """返回 URL 输入任务结果 JSON。"""
        if url.endswith("/job-url"):
            return FakeResponse(200, {"data": {"state": "done", "resultUrl": {"jsonUrl": "https://result.test/url"}}})
        row = {"result": {"ocrResults": [{"prunedResult": {"rec_texts": ["url text"]}}]}}
        return FakeResponse(200, text=json.dumps(row))

    monkeypatch.setattr(paddleocr_api.requests, "post", fake_post)
    monkeypatch.setattr(paddleocr_api.requests, "get", fake_get)

    parser = PaddleOCRPPOCRv6Parser(api_token="token")
    result = parser.process_file("https://example.test/file.png?signature=abc")

    assert result == "url text"
    assert submitted["headers"]["Content-Type"] == "application/json"
    assert submitted["data"] is None
    assert submitted["files"] is None
    assert submitted["json"]["fileUrl"] == "https://example.test/file.png?signature=abc"
    assert submitted["json"]["model"] == "PP-OCRv6"


def test_paddleocr_poll_handles_pending_running_and_done(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """轮询状态依次为 pending、running、done 时按 poll_interval_seconds 休眠并最终返回识别文本。"""
    file_path = _build_file(tmp_path)
    states = iter(["pending", "running", "done"])
    sleep_calls: list[float] = []

    monkeypatch.setattr(
        paddleocr_api.requests,
        "post",
        lambda *args, **kwargs: FakeResponse(200, {"data": {"jobId": "job-poll"}}),
    )

    def fake_get(url, headers=None, timeout=None):
        """按状态序列返回任务状态，done 时提供结果地址并最终返回结果 JSON。"""
        if url.endswith("/job-poll"):
            state = next(states)
            data: dict[str, Any] = {"state": state}
            if state == "done":
                data["resultUrl"] = {"jsonUrl": "https://result.test/poll"}
            return FakeResponse(200, {"data": data})
        row = {"result": {"ocrResults": [{"prunedResult": {"rec_texts": ["done text"]}}]}}
        return FakeResponse(200, text=json.dumps(row))

    monkeypatch.setattr(paddleocr_api.requests, "get", fake_get)
    monkeypatch.setattr(paddleocr_api.time, "sleep", lambda seconds: sleep_calls.append(seconds))

    parser = PaddleOCRPPOCRv6Parser(api_token="token")
    result = parser.process_file(str(file_path), params={"poll_interval_seconds": 0.25})

    assert result == "done text"
    assert sleep_calls == [0.25, 0.25]


def test_paddleocr_failed_job_raises_parser_exception(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """任务状态为 failed 时抛出包含 errorMsg 的 DocumentParserException。"""
    file_path = _build_file(tmp_path)

    monkeypatch.setattr(
        paddleocr_api.requests,
        "post",
        lambda *args, **kwargs: FakeResponse(200, {"data": {"jobId": "job-failed"}}),
    )
    monkeypatch.setattr(
        paddleocr_api.requests,
        "get",
        lambda *args, **kwargs: FakeResponse(
            200,
            {"data": {"state": "failed", "errorMsg": "quota exceeded"}},
        ),
    )

    parser = PaddleOCRVLParser(api_token="token")
    with pytest.raises(DocumentParserException, match="quota exceeded"):
        parser.process_file(str(file_path))


def test_paddleocr_missing_token_health_and_parse_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """缺少 PADDLEOCR_API_TOKEN 时健康检查为 unavailable，解析显式报错。"""
    file_path = _build_file(tmp_path)
    monkeypatch.delenv("PADDLEOCR_API_TOKEN", raising=False)
    parser = PaddleOCRVLParser()

    health = parser.check_health()

    assert health["status"] == "unavailable"
    assert "PADDLEOCR_API_TOKEN" in health["message"]
    with pytest.raises(DocumentParserException, match="PADDLEOCR_API_TOKEN"):
        parser.process_file(str(file_path))


def test_paddleocr_configured_token_health_does_not_submit_job() -> None:
    """已配置 token 时健康检查仅报告 configured 与模型信息，不提交解析任务。"""
    parser = PaddleOCRVLParser(api_token="token")

    health = parser.check_health()

    assert health["status"] == "configured"
    assert "解析时验证" in health["message"]
    assert health["details"]["model"] == "PaddleOCR-VL-1.6"


def test_paddleocr_vl_uploads_markdown_images(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """VL 结果中的 Markdown 图片下载后上传至 MinIO，并改写为知识库图片代理 URL。"""
    file_path = _build_file(tmp_path)
    uploaded: dict[str, Any] = {}

    monkeypatch.setattr(
        paddleocr_api.requests,
        "post",
        lambda *args, **kwargs: FakeResponse(200, {"data": {"jobId": "job-images"}}),
    )

    def fake_get(url, headers=None, timeout=None):
        """按任务查询、图片下载、结果 JSON 三种 URL 返回对应响应。"""
        if url.endswith("/job-images"):
            return FakeResponse(
                200,
                {"data": {"state": "done", "resultUrl": {"jsonUrl": "https://result.test/images"}}},
            )
        if url == "https://image.test/table.png":
            return FakeResponse(200, content=b"image-bytes", headers={"Content-Type": "image/png"})
        row = {
            "result": {
                "layoutParsingResults": [
                    {
                        "markdown": {
                            "text": "before ![](images/table.png) after",
                            "images": {"images/table.png": "https://image.test/table.png"},
                        }
                    }
                ]
            }
        }
        return FakeResponse(200, text=json.dumps(row))

    class FakeMinioClient:
        """记录桶检查与上传调用的 MinIO 桩。"""
        def ensure_bucket_exists(self, bucket_name):
            """记录目标桶名。"""
            uploaded["bucket_name"] = bucket_name

        def upload_file(self, bucket_name, object_name, data):
            """记录对象名与字节数据并返回带 URL 的上传结果。"""
            uploaded["object_name"] = object_name
            uploaded["data"] = data
            return type("UploadResult", (), {"url": "minio://public/kb/table.png"})()

    monkeypatch.setattr(paddleocr_api.requests, "get", fake_get)
    monkeypatch.setattr(paddleocr_api, "get_minio_client", lambda: FakeMinioClient())
    monkeypatch.setattr(paddleocr_api.time, "time", lambda: 1.0)

    parser = PaddleOCRVLParser(api_token="token")
    result = parser.process_file(
        str(file_path),
        params={"image_bucket": "kb-images", "image_prefix": "kb/kb-images"},
    )

    assert result == "before ![](/api/knowledge/databases/kb/images/kb-images/1000000_table.png) after"
    assert uploaded == {
        "bucket_name": "kb-images",
        "object_name": "kb/kb-images/1000000_table.png",
        "data": b"image-bytes",
    }
