"""覆盖 MinIO 公共图片 URL 契约与下载资源释放：同源代理 URL、旧直连 URL 规范化、同步/异步下载异常时仍关闭响应，以及缺失桶前缀删除幂等。"""
import json
from io import BytesIO

import pytest
from minio.error import S3Error
from urllib3 import HTTPResponse

from copiaclaw.storage.minio.client import MinIOClient, normalize_public_minio_url


class FakeMinio:
    """最小同步 MinIO 客户端桩，记录桶策略并模拟创建桶与上传。"""
    def __init__(self):
        """初始化记录的桶策略。"""
        self.policy = None

    def bucket_exists(self, bucket_name: str) -> bool:
        """始终报告桶不存在以触发创建流程。"""
        return False

    def make_bucket(self, bucket_name: str) -> None:
        """创建桶空操作。"""
        return None

    def set_bucket_policy(self, bucket_name: str, policy: str) -> None:
        """解析并记录传入的 JSON 桶策略。"""
        self.policy = json.loads(policy)

    def put_object(self, **kwargs):
        """模拟上传并返回占位对象。"""
        return object()


def test_public_image_uses_same_origin_url_without_bucket_listing(monkeypatch):
    """验证公共图片上传使用同源代理 URL、对象名路径编码，且桶策略仅授予 GetObject。"""
    monkeypatch.setenv("MINIO_PUBLIC_URL", "/minio")
    client = MinIOClient()
    fake_minio = FakeMinio()
    client._client = fake_minio

    result = client.upload_file("public", "images/user 1/avatar.png", b"image", "image/png")

    assert result.url == "/minio/public/images/user%201/avatar.png"
    assert fake_minio.policy is not None
    actions = [action for statement in fake_minio.policy["Statement"] for action in statement["Action"]]
    assert actions == ["s3:GetObject"]


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (
            "http://example.test:9000/public/avatar/user.png",
            "/minio/public/avatar/user.png",
        ),
        ("https://cdn.example.test/public/user.png", "https://cdn.example.test/public/user.png"),
        (
            "http://example.test:9000/public/avatar/user.png?v=123#preview",
            "/minio/public/avatar/user.png?v=123#preview",
        ),
    ],
)
def test_legacy_public_minio_url_is_normalized(monkeypatch, url, expected):
    """验证旧 9000 端口 /public 直连 URL 改写为 MINIO_PUBLIC_URL 前缀并保留查询/片段，其他 URL 不变。"""
    monkeypatch.setenv("MINIO_PUBLIC_URL", "/minio")

    assert normalize_public_minio_url(url) == expected


@pytest.mark.parametrize("read_error", [False, True])
def test_download_file_always_releases_response(read_error):
    """验证同步下载成功或读取失败时均关闭并释放底层响应。"""
    class Response:
        """模拟可关闭与释放的 urllib3 响应并按参数决定读取是否失败。"""
        closed = False
        released = False

        def read(self):
            """按 read_error 抛错或返回固定内容。"""
            if read_error:
                raise RuntimeError("read failed")
            return b"content"

        def close(self):
            """标记响应已关闭。"""
            self.closed = True

        def release_conn(self):
            """标记连接已释放。"""
            self.released = True

    response = Response()
    client = MinIOClient()
    client._client = type("FakeClient", (), {"get_object": lambda _self, **_kwargs: response})()

    if read_error:
        with pytest.raises(RuntimeError, match="read failed"):
            client.download_file("bucket", "object")
    else:
        assert client.download_file("bucket", "object") == b"content"

    assert response.closed is True
    assert response.released is True


@pytest.mark.asyncio
@pytest.mark.parametrize("read_error", [False, True])
async def test_async_download_file_always_releases_response(read_error):
    """验证异步下载成功或读取失败时均关闭并释放底层响应。"""
    class Response:
        """异步下载测试用的最小可关闭响应桩。"""
        closed = False
        released = False

        def read(self):
            """按 read_error 抛错或返回固定内容。"""
            if read_error:
                raise RuntimeError("read failed")
            return b"content"

        def close(self):
            """标记响应已关闭。"""
            self.closed = True

        def release_conn(self):
            """标记连接已释放。"""
            self.released = True

    response = Response()
    client = MinIOClient()
    client._client = type("FakeClient", (), {"get_object": lambda _self, **_kwargs: response})()

    if read_error:
        with pytest.raises(RuntimeError, match="read failed"):
            await client.adownload_file("bucket", "object")
    else:
        assert await client.adownload_file("bucket", "object") == b"content"

    assert response.closed is True
    assert response.released is True


@pytest.mark.asyncio
async def test_delete_prefix_is_idempotent_when_bucket_does_not_exist():
    """验证按前缀删除遇到 NoSuchBucket 时幂等返回 0。"""
    client = MinIOClient()

    class MissingBucketClient:
        """模拟 list_objects 抛出 NoSuchBucket 的 MinIO 客户端。"""
        def list_objects(self, *_args, **_kwargs):
            """抛出 NoSuchBucket S3Error。"""
            response = HTTPResponse(BytesIO(b""), status=404)
            raise S3Error(response, "NoSuchBucket", "Not found", "kb-images", "request_id", "host_id")

    client._client = MissingBucketClient()

    assert await client.adelete_objects_by_prefix("kb-images", "kb-1/") == 0
