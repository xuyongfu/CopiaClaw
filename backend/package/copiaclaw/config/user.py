"""用户级配置模块。"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from copiaclaw.storage.postgres.models_business import UserConfig as UserConfigRecord
from copiaclaw.utils.datetime_utils import format_utc_datetime, utc_now_naive


class UserConfigSchema(BaseModel):
    """用户专属配置 schema。"""

    enable_memory: bool = Field(default=False, description="是否启用 Memory")

    model_config = ConfigDict(extra="forbid")


class UserConfig:
    """用户级配置访问器。每次加载都从 PostgreSQL 查询，不做进程缓存。"""

    def __init__(self, uid: str, schema: UserConfigSchema | None = None, updated_at: datetime | None = None):
        """绑定用户 ID、配置 schema 与最近更新时间；未提供 schema 时使用默认值。"""
        self.uid = uid
        self.schema = schema or UserConfigSchema()
        self.updated_at = updated_at

    @classmethod
    async def load(cls, db: AsyncSession, uid: str) -> UserConfig:
        """从 PostgreSQL 读取用户配置；记录不存在时返回默认配置。"""
        result = await db.execute(select(UserConfigRecord).filter(UserConfigRecord.uid == uid))
        record = result.scalar_one_or_none()
        if record is None:
            return cls(uid=uid)
        return cls(
            uid=uid,
            schema=UserConfigSchema(enable_memory=bool(record.enable_memory)),
            updated_at=record.updated_at,
        )

    async def save(self, db: AsyncSession) -> UserConfig:
        """更新或插入当前用户配置并提交事务，返回带新更新时间的副本。

        插入遇到唯一键竞争时回滚并重试更新，仍不存在则重新抛出异常。
        """
        now = utc_now_naive()
        result = await db.execute(
            update(UserConfigRecord)
            .where(UserConfigRecord.uid == self.uid)
            .values(enable_memory=self.schema.enable_memory, updated_at=now)
        )
        if result.rowcount == 0:
            db.add(
                UserConfigRecord(
                    uid=self.uid,
                    enable_memory=self.schema.enable_memory,
                    created_at=now,
                    updated_at=now,
                )
            )
        try:
            await db.commit()
        except IntegrityError:
            await db.rollback()
            now = utc_now_naive()
            retry_result = await db.execute(
                update(UserConfigRecord)
                .where(UserConfigRecord.uid == self.uid)
                .values(enable_memory=self.schema.enable_memory, updated_at=now)
            )
            if retry_result.rowcount == 0:
                raise
            await db.commit()
        return type(self)(uid=self.uid, schema=self.schema, updated_at=now)

    def dump_config(self) -> dict[str, str | bool | None]:
        """序列化用户配置为可展示字典，时间按 UTC 格式化。"""
        return {
            "uid": self.uid,
            "enable_memory": self.schema.enable_memory,
            "updated_at": format_utc_datetime(self.updated_at),
        }
