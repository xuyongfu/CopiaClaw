"""知识库工具函数测试：覆盖图片代理 URL 构造、对象名校验与 prepare_item_metadata 元数据归一化。"""
import pytest

from copiaclaw.knowledge.utils.kb_utils import build_kb_image_proxy_url, prepare_item_metadata


def test_build_kb_image_proxy_url_uses_private_bucket_proxy_path():
    """知识库图片对象名应映射到私有桶代理路径 /api/knowledge/databases/<db>/images/<object>。"""
    url = build_kb_image_proxy_url("db_1/kb-images/1710000000000_diagram.png")

    assert url == "/api/knowledge/databases/db_1/images/kb-images/1710000000000_diagram.png"


def test_build_kb_image_proxy_url_encodes_special_chars_but_keeps_slashes():
    """图片对象名中的空格等特殊字符应被 URL 编码，同时保留路径分隔符 /。"""
    url = build_kb_image_proxy_url("db_1/kb-images/1710000000000_user 1.png")

    assert url == "/api/knowledge/databases/db_1/images/kb-images/1710000000000_user%201.png"


@pytest.mark.parametrize("object_name", ["db_1/images/a.png", "/kb-images/a.png", "db_1"])
def test_build_kb_image_proxy_url_rejects_invalid_object_name(object_name):
    """缺少 kb-images 前缀、以斜杠开头或缺少对象路径的对象名应被拒绝。"""
    with pytest.raises(ValueError, match="知识库图片对象名"):
        build_kb_image_proxy_url(object_name)


async def test_prepare_item_metadata_preserves_uploaded_file_size():
    """已上传文件大小应写入 metadata['size']，且不泄漏 file_sizes 到 processing_params。"""
    item = "minio://knowledgebases/db/upload/demo.txt"
    params = {
        "content_hashes": {item: "hash"},
        "file_sizes": {item: 1234},
    }

    metadata = await prepare_item_metadata(item, "file", "db", params=params)

    assert metadata["size"] == 1234
    assert "file_sizes" not in (metadata.get("processing_params") or {})


async def test_prepare_item_metadata_uses_source_path_as_display_filename():
    """提供 source_path 时以原始路径作为展示文件名，并据此推导 file_type。"""
    item = "minio://knowledgebases/db/upload/intro_1710000000000.md"
    params = {
        "content_hashes": {item: "hash"},
        "source_path": "guides/setup/Intro.MD",
    }

    metadata = await prepare_item_metadata(item, "file", "db", params=params)

    assert metadata["filename"] == "guides/setup/Intro.MD"
    assert metadata["file_type"] == "md"
    assert metadata["path"] == item


async def test_prepare_item_metadata_preserves_preprocessed_file_size():
    """预处理映射中的 file_size 应转为 metadata['size']，且不泄漏 _preprocessed_map 到 processing_params。"""
    item = "minio://knowledgebases/db/upload/page.html"
    params = {
        "_preprocessed_map": {
            item: {
                "path": item,
                "content_hash": "hash",
                "filename": "https://example.com",
                "file_size": 5678,
            }
        }
    }

    metadata = await prepare_item_metadata(item, "file", "db", params=params)

    assert metadata["size"] == 5678
    assert "_preprocessed_map" not in (metadata.get("processing_params") or {})


async def test_prepare_item_metadata_rejects_direct_url_content_type():
    """prepare_item_metadata 直接拒绝 url content_type，避免绕过上传/预处理链路。"""
    with pytest.raises(ValueError, match="Unsupported content_type"):
        await prepare_item_metadata("https://example.com", "url", "db")
