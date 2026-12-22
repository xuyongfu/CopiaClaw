"""
DeepSeek OCR 解析器

通过 SiliconFlow API 调用 DeepSeek-OCR 进行文档解析与 OCR。
"""

import base64
import io
import os
import re
import time
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium
import requests

from copiaclaw.knowledge.parser.base import BaseDocumentProcessor, DocumentParserException
from copiaclaw.knowledge.parser.capabilities import get_parser_capability
from copiaclaw.utils import logger

_CAPABILITY = get_parser_capability("deepseek_ocr")


class DeepSeekOCRParser(BaseDocumentProcessor):
    """基于 SiliconFlow API 的 DeepSeek OCR 解析器。"""

    service_name = _CAPABILITY.service_name
    display_name = _CAPABILITY.display_name
    supported_extensions = list(_CAPABILITY.supported_extensions)

    # 支持格式的 MIME 类型映射
    MIME_TYPE_MAP = {
        ".pdf": "application/pdf",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".bmp": "image/bmp",
        ".webp": "image/webp",
    }

    def __init__(self, api_key: str | None = None, api_url: str | None = None):
        """使用配置中心传入的 SiliconFlow 凭证和固定服务端点初始化解析器。"""

        self.api_key = api_key or os.getenv("SILICONFLOW_API_KEY")
        if not self.api_key:
            raise DocumentParserException(
                "SILICONFLOW_API_KEY environment variable not set", "deepseek_ocr", "missing_api_key"
            )

        self.api_url = api_url or "https://api.siliconflow.cn/v1/chat/completions"
        self.model = "deepseek-ai/DeepSeek-OCR"

        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

    def check_health(self) -> dict[str, Any]:
        """检查 API 可用性与密钥有效性。"""
        try:
            # 无法低成本地直接 "ping"，但可以检查模型列表是否可访问
            models_url = self.api_url.rsplit("/chat/completions", 1)[0] + "/models"
            response = requests.get(models_url, headers=self.headers, timeout=10)

            if response.status_code == 200:
                return {
                    "status": "healthy",
                    "message": "DeepSeek OCR (SiliconFlow) is available",
                    "details": {"api_url": self.api_url},
                }
            elif response.status_code == 401:
                return {"status": "unhealthy", "message": "Invalid API Key", "details": {"error_code": "401"}}
            else:
                return {
                    "status": "unhealthy",
                    "message": f"API Error: {response.status_code}",
                    "details": {"status_code": response.status_code},
                }
        except Exception as e:
            return {"status": "unavailable", "message": f"Connection failed: {str(e)}", "details": {"error": str(e)}}

    def process_file(self, file_path: str, params: dict[str, Any] | None = None) -> str:
        """
        通过 SiliconFlow 使用 DeepSeek OCR 处理文件。
        """
        if not os.path.exists(file_path):
            raise DocumentParserException(f"File not found: {file_path}", self.get_service_name(), "file_not_found")

        file_ext = Path(file_path).suffix.lower()
        if not self.supports_file_type(file_ext):
            raise DocumentParserException(
                f"Unsupported file type: {file_ext}", self.get_service_name(), "unsupported_file_type"
            )

        try:
            start_time = time.time()
            logger.info(f"DeepSeek OCR starting: {os.path.basename(file_path)}")

            params = params or {}
            if file_ext == ".pdf":
                content = self._process_pdf(file_path, params)
            else:
                content = self._process_image(file_path, params)

            processing_time = time.time() - start_time
            logger.info(
                f"DeepSeek OCR finished: {os.path.basename(file_path)} - {len(content)} chars ({processing_time:.2f}s)"
            )

            return content

        except Exception as e:
            if isinstance(e, DocumentParserException):
                raise
            error_msg = f"DeepSeek OCR failed: {str(e)}"
            logger.error(error_msg)
            raise DocumentParserException(error_msg, self.get_service_name(), "processing_failed")

    def _process_pdf(self, file_path: str, params: dict[str, Any]) -> str:
        """将 PDF 页面转换为图片后进行处理。"""
        pdf = pdfium.PdfDocument(file_path)
        try:
            full_text = []

            total_pages = len(pdf)
            logger.info(f"Processing PDF with {total_pages} pages")

            # pypdfium2 的 scale 是 72dpi 的倍数，200dpi 对应 scale=200/72
            scale = int(params.get("pdf_dpi", 200)) / 72

            for i in range(total_pages):
                logger.debug(f"Processing page {i + 1}/{total_pages}")
                bitmap = pdf[i].render(scale=scale).to_pil()
                buf = io.BytesIO()
                bitmap.save(buf, format="PNG")
                img_bytes = buf.getvalue()

                page_text = self._call_api(img_bytes, "image/png", params)
                full_text.append(page_text)

            return "\n\n".join(full_text)
        finally:
            pdf.close()

    def _process_image(self, file_path: str, params: dict[str, Any]) -> str:
        """处理单个图片文件。"""
        mime_type = self._get_mime_type(file_path)
        with open(file_path, "rb") as f:
            file_content = f.read()
        return self._call_api(file_content, mime_type, params)

    def _call_api(self, data_bytes: bytes, mime_type: str, params: dict[str, Any]) -> str:
        """调用 SiliconFlow API。"""
        encoded_string = base64.b64encode(data_bytes).decode("utf-8")
        data_url = f"data:{mime_type};base64,{encoded_string}"

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": "<image>\n<|grounding|>Convert the document to markdown. "},
                ],
            }
        ]

        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": int(params.get("max_tokens", 4096)),
            "temperature": float(params.get("temperature", 0.1)),
        }

        response = requests.post(
            self.api_url,
            headers=self.headers,
            json=payload,
            timeout=int(params.get("timeout_seconds", 120)),
        )

        if response.status_code != 200:
            error_msg = f"API Error {response.status_code}: {response.text}"
            logger.error(error_msg)
            raise DocumentParserException(error_msg, self.get_service_name(), f"http_{response.status_code}")

        result = response.json()
        content = result["choices"][0]["message"]["content"]

        # 清理 <|ref|>...<|/ref|> 与 <|det|>...<|/det|> 等特殊标签
        content = re.sub(r"<\|ref\|>.*?<\|/ref\|>", "", content)
        content = re.sub(r"<\|det\|>.*?<\|/det\|>", "", content)
        # content = re.sub(r"<\|.*?\|>", "", content)

        return content.strip()

    def _get_mime_type(self, file_path: str) -> str:
        """按扩展名返回对应 MIME 类型，未知扩展名回退为 image/jpeg。"""
        file_ext = Path(file_path).suffix.lower()
        return self.MIME_TYPE_MAP.get(file_ext, "image/jpeg")  # 默认回退值
