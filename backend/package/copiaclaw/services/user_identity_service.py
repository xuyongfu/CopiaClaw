"""用户身份辅助函数：用户名/手机号校验与基于拼音的 UID 生成。"""

import hashlib
import re
import time

from pypinyin import Style, lazy_pinyin


def to_pinyin(text: str) -> str:
    """将文本转为基础拼音（不含声调）。"""
    return "".join(lazy_pinyin(text, style=Style.NORMAL))


def validate_username(username: str) -> tuple[bool, str]:
    """校验用户名长度（2-20）与允许字符集，返回 (是否合法, 错误消息)。"""
    if not username:
        return False, "用户名不能为空"
    if len(username) < 2:
        return False, "用户名长度不能少于2个字符"
    if len(username) > 20:
        return False, "用户名长度不能超过20个字符"
    if not re.match(r"^[一-龥a-zA-Z0-9_]+$", username):
        return False, "用户名只能包含中文、英文、数字和下划线"
    return True, ""


def _stable_uid_suffix(username: str) -> str:
    """为拼音过短的用户名生成跨进程稳定的 4 位数字后缀。"""
    digest = hashlib.sha256(username.encode("utf-8")).hexdigest()
    return f"{int(digest[:8], 16) % 10000:04d}"


def _uid_candidate(base_uid: str, suffix: str) -> str:
    """在保持 UID 不超过 20 位的前提下拼接后缀，过长的基名会被截断。"""
    return f"{base_uid[: max(1, 20 - len(suffix))]}{suffix}"[:20].lower()


def generate_uid(username: str) -> str:
    """按用户名拼音生成 2-20 位小写字母数字 UID，过短时回退为稳定哈希后缀。"""
    uid = re.sub(r"[^a-zA-Z0-9_]", "", to_pinyin(username.strip()))
    if uid and uid[0].isdigit():
        uid = f"u{uid}"
    if len(uid) < 2:
        uid = f"user{_stable_uid_suffix(username)}"
    return uid[:20].lower()


def generate_unique_uid(username: str, existing_uids: list[str]) -> str:
    """在已有 UID 集合上追加递增后缀生成唯一 UID；序号耗尽后使用哈希与时间盐重试，确保不碰撞且长度受限。"""
    existing = set(existing_uids)
    base_uid = generate_uid(username)
    if base_uid not in existing:
        return base_uid

    counter = 1
    while counter <= 9999:
        candidate = _uid_candidate(base_uid, str(counter))
        if candidate not in existing:
            return candidate
        counter += 1

    # 极端碰撞场景下用时间纳秒与摘要迭代生成候选，直到真正避开已有 UID。
    seed = f"{username}:{time.time_ns()}"
    for attempt in range(10000):
        digest = hashlib.sha256(f"{seed}:{attempt}".encode()).hexdigest()
        suffix = str(int(digest[:10], 16) % 10_000_000_000)
        candidate = _uid_candidate(base_uid, suffix)
        if candidate not in existing:
            return candidate
    raise RuntimeError("无法生成唯一 UID")


def is_valid_phone_number(phone: str) -> bool:
    """校验去除空白与符号后的中国大陆 11 位手机号。"""
    if not phone:
        return False
    return bool(re.match(r"^1[3-9]\d{9}$", re.sub(r"[\s\-\(\)]", "", phone)))
