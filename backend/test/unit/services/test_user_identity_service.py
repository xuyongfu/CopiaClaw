"""用户身份 UID 生成稳定性与冲突规避单元测试。"""

from copiaclaw.services.user_identity_service import generate_uid, generate_unique_uid


def test_generate_uid_uses_stable_hash_for_short_names():
    """拼音过短的用户名回退到跨进程稳定的摘要后缀，且长度保持 2-20。"""
    first = generate_uid("a")
    second = generate_uid("a")

    assert first == second
    assert 2 <= len(first) <= 20
    assert first.isascii() and first.isalnum() or "_" in first


def test_generate_unique_uid_avoids_exhausted_prefix_collision_within_length_limit():
    """递增后缀耗尽后仍会选择未碰撞且不超过 20 位的 UID。"""
    username = "ab"
    base = generate_uid(username)
    existing = [base, *[f"{base}{index}" for index in range(1, 10_000)]]

    candidate = generate_unique_uid(username, existing)

    assert candidate not in existing
    assert 2 <= len(candidate) <= 20
