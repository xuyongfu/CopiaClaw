"""首次初始化脚本：创建演示部门、超级管理员、部门管理员与普通用户。"""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import TypedDict

from dotenv import load_dotenv
from sqlalchemy import func, select


APP_ROOT = Path(__file__).resolve().parents[1]
for import_path in (APP_ROOT, APP_ROOT / "package"):
    import_path_str = str(import_path)
    if import_path_str not in sys.path:
        sys.path.insert(0, import_path_str)

SUPERADMIN_UID = "jerry"
SUPERADMIN_NAME = "余央木"
SUPERADMIN_PHONE_NUMBER = "15154572922"
SUPERADMIN_PASSWORD_ENV = "COPIACLAW_SUPER_ADMIN_PASSWORD"
DEFAULT_USER_PASSWORD_ENV = "COPIACLAW_SEED_DEFAULT_PASSWORD"
MIN_SEED_PASSWORD_LENGTH = 8


class DepartmentSeed(TypedDict):
    """单个演示部门的种子配置，包含名称、描述、UID 前缀与普通用户数量。"""
    name: str
    description: str
    prefix: str
    normal_count: int


DEPARTMENTS: list[DepartmentSeed] = [
    {"name": "研发部", "description": "负责产品研发与技术平台建设", "prefix": "dev", "normal_count": 5},
    {"name": "产品部", "description": "负责产品规划、需求分析与项目推进", "prefix": "prod", "normal_count": 5},
    {"name": "运营部", "description": "负责业务运营、用户支持与内容维护", "prefix": "ops", "normal_count": 4},
]


class SeedError(Exception):
    """种子初始化遇到不可继续的业务前置条件时抛出的错误。"""
    pass


def _read_seed_password(env_name: str, label: str) -> str:
    """读取并校验种子账户密码环境变量，缺失或过短时抛出 SeedError 且不回显敏感值。"""
    password = os.getenv(env_name, "")
    if len(password) < MIN_SEED_PASSWORD_LENGTH:
        raise SeedError(f"请设置环境变量 {env_name}（{label}密码，至少 {MIN_SEED_PASSWORD_LENGTH} 位）")
    return password


def load_project_env() -> None:
    """按 backend、仓库根与当前目录的顺序加载 .env，不覆盖已有环境变量。"""
    load_dotenv(APP_ROOT / ".env", override=False)
    load_dotenv(APP_ROOT.parent / ".env", override=False)
    load_dotenv(Path.cwd() / ".env", override=False)


async def ensure_uninitialized(session) -> None:
    """确认数据库尚无用户或超级管理员，否则抛出 SeedError 阻止重复初始化。"""
    from copiaclaw.storage.postgres.models_business import User

    user_count = await session.scalar(select(func.count(User.id)))
    if user_count:
        raise SeedError(f"系统已初始化：users 表已有 {user_count} 个用户，脚本已退出。")

    superadmin_count = await session.scalar(select(func.count(User.id)).where(User.role == "superadmin"))
    if superadmin_count:
        raise SeedError("系统已初始化：已存在超级管理员，脚本已退出。")


async def seed_initial_users() -> None:
    """初始化数据库会话并写入种子部门与用户，最后关闭连接池。"""
    from copiaclaw.utils.auth_utils import AuthUtils
    from copiaclaw.storage.postgres.manager import pg_manager
    from copiaclaw.storage.postgres.models_business import Department, User
    from copiaclaw.utils.datetime_utils import utc_now_naive

    superadmin_password = _read_seed_password(SUPERADMIN_PASSWORD_ENV, "超级管理员")
    default_user_password = _read_seed_password(DEFAULT_USER_PASSWORD_ENV, "部门管理员和普通用户")
    try:
        pg_manager.initialize()
        await pg_manager.create_business_tables()
        await pg_manager.ensure_business_schema()

        async with pg_manager.get_async_session_context() as session:
            await ensure_uninitialized(session)

            departments: dict[str, Department] = {}
            for department_seed in DEPARTMENTS:
                department = Department(
                    name=department_seed["name"],
                    description=department_seed["description"],
                )
                session.add(department)
                departments[department_seed["prefix"]] = department

            await session.flush()

            users = [
                User(
                    username=SUPERADMIN_NAME,
                    uid=SUPERADMIN_UID,
                    phone_number=SUPERADMIN_PHONE_NUMBER,
                    password_hash=AuthUtils.hash_password(superadmin_password),
                    role="superadmin",
                    department_id=departments["dev"].id,
                    last_login=utc_now_naive(),
                )
            ]

            for department_seed in DEPARTMENTS:
                department = departments[department_seed["prefix"]]
                for index in range(1, 3):
                    users.append(
                        User(
                            username=f"{department_seed['name']}管理员{index}",
                            uid=f"{department_seed['prefix']}_admin_{index}",
                            password_hash=AuthUtils.hash_password(default_user_password),
                            role="admin",
                            department_id=department.id,
                        )
                    )
                for index in range(1, department_seed["normal_count"] + 1):
                    users.append(
                        User(
                            username=f"{department_seed['name']}用户{index}",
                            uid=f"{department_seed['prefix']}_user_{index:02d}",
                            password_hash=AuthUtils.hash_password(default_user_password),
                            role="user",
                            department_id=department.id,
                        )
                    )

            session.add_all(users)
    finally:
        await pg_manager.close()


def main() -> int:
    """脚本入口：加载环境并运行种子初始化，返回进程退出码。"""
    load_project_env()
    try:
        asyncio.run(seed_initial_users())
    except SeedError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"初始化种子用户失败：{exc}", file=sys.stderr)
        return 1

    print(
        f"初始化完成：已创建超级管理员 {SUPERADMIN_NAME}（{SUPERADMIN_UID}）、"
        "3 个部门、6 个部门管理员和 14 个普通用户。"
    )
    print("初始密码由环境变量提供，请登录后尽快修改。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
