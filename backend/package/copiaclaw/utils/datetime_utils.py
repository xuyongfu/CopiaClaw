"""
用于保持时区处理一致性的日期时间辅助工具。

后端以 UTC 存储时间戳，并对外提供带显式时区标识的 ISO 8601 字符串。
面向用户的展示通常转换为 Asia/Shanghai。
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable
from zoneinfo import ZoneInfo

UTC = dt.UTC
SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
_ISO_Z_SUFFIX = "+00:00"


def utc_now() -> dt.datetime:
    """将当前 UTC 时间以 aware datetime 返回。"""
    return dt.datetime.now(UTC)


def utc_now_naive() -> dt.datetime:
    """将当前 UTC 时间以 naive datetime 返回（用于无时区的数据库字段）。"""
    return dt.datetime.now(UTC).replace(tzinfo=None)


def shanghai_now() -> dt.datetime:
    """将当前 Asia/Shanghai 时间以 aware datetime 返回。"""
    return utc_now().astimezone(SHANGHAI_TZ)


def ensure_utc(value: dt.datetime) -> dt.datetime:
    """
    将 datetime 转换为 UTC。

    无时区值默认视为 Asia/Shanghai 时间。
    """
    if value.tzinfo is None:
        value = value.replace(tzinfo=SHANGHAI_TZ)
    return value.astimezone(UTC)


def ensure_shanghai(value: dt.datetime) -> dt.datetime:
    """
    将 datetime 转换为 Asia/Shanghai 时间。

    无时区值默认视为 Asia/Shanghai 时间。
    """
    if value.tzinfo is None:
        value = value.replace(tzinfo=SHANGHAI_TZ)
    return value.astimezone(SHANGHAI_TZ)


def utc_isoformat(value: dt.datetime | None = None) -> str:
    """返回带尾随 Z 后缀的 UTC ISO 8601 字符串。"""
    value = ensure_utc(value or utc_now())
    iso_string = value.isoformat()
    if iso_string.endswith(_ISO_Z_SUFFIX):
        return iso_string.replace(_ISO_Z_SUFFIX, "Z")
    return iso_string


def shanghai_isoformat(value: dt.datetime | None = None) -> str:
    """返回 Asia/Shanghai 时区的 ISO 8601 字符串。"""
    value = ensure_shanghai(value or shanghai_now())
    return value.isoformat()


def coerce_datetime(value: dt.datetime | None) -> dt.datetime | None:
    """将持久化的 datetime 规范化为 UTC，并优雅处理空值。"""
    if value is None:
        return None
    return ensure_utc(value)


def coerce_any_to_utc_datetime(value: dt.datetime | int | float | str | None) -> dt.datetime | None:
    """
    将异构时间戳表示转换为带时区的 UTC datetime。

    支持：
      * 带时区或无时区的 datetime 对象
      * int/float 类型的 Unix 时间戳（秒）
      * ISO 8601 字符串
    """
    if value is None:
        return None

    if isinstance(value, dt.datetime):
        return ensure_utc(value)

    if isinstance(value, (int, float)):
        return dt.datetime.fromtimestamp(value, tz=UTC)

    if isinstance(value, str):
        # 尝试解析 ISO 8601 字符串。
        try:
            parsed = dt.datetime.fromisoformat(value.replace("Z", _ISO_Z_SUFFIX))
            return ensure_utc(parsed)
        except ValueError:
            # 尝试回退到数字字符串
            try:
                as_number = float(value)
                return dt.datetime.fromtimestamp(as_number, tz=UTC)
            except ValueError:
                raise ValueError(f"Unsupported datetime string format: {value!r}") from None

    raise TypeError(f"Unsupported datetime value: {value!r}")


def normalize_iterable_to_utc(values: Iterable[dt.datetime | None]) -> list[dt.datetime | None]:
    """将可迭代对象中的每个 datetime 规范化为 UTC。"""
    return [coerce_datetime(item) if isinstance(item, dt.datetime) else None for item in values]


def format_utc_datetime(value: dt.datetime | None) -> str | None:
    """
    将 datetime 格式化为 UTC ISO 8601 字符串，并处理无时区 datetime。

    输入为 None 时返回 None。
    无时区的 datetime 默认视为 UTC。
    """
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return utc_isoformat(value)


def duration_ms(start: dt.datetime | None, end: dt.datetime | None) -> int | None:
    """把有效时间区间转换为非负毫秒。"""
    if start is None or end is None or end < start:
        return None
    return round((end - start).total_seconds() * 1000)


def utc_isoformat_from_timestamp(timestamp: float | int | None) -> str | None:
    """将 Unix 时间戳格式化为 ISO 8601 UTC 日期时间字符串。"""
    if timestamp is None:
        return None
    return dt.datetime.fromtimestamp(timestamp, tz=UTC).isoformat()


__all__ = [
    "UTC",
    "SHANGHAI_TZ",
    "utc_now",
    "utc_now_naive",
    "shanghai_now",
    "ensure_utc",
    "ensure_shanghai",
    "utc_isoformat",
    "shanghai_isoformat",
    "coerce_datetime",
    "coerce_any_to_utc_datetime",
    "normalize_iterable_to_utc",
    "format_utc_datetime",
    "duration_ms",
    "utc_isoformat_from_timestamp",
]
