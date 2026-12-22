"""认证路由用户更新校验与部门名称补齐的单元测试。"""

import pytest
from fastapi import HTTPException

from copiaclaw.storage.postgres.models_business import User
from server.routers import auth_router
from server.routers.auth_router import UserProfileUpdate, UserUpdate


class _FakeSession:
    """提供异步 commit 的空会话替身。"""

    async def commit(self) -> None:
        """模拟事务提交成功。"""


class _FakeRequest:
    """提供日志操作所需最小属性的请求替身。"""


@pytest.mark.asyncio
async def test_update_user_validates_format_and_returns_department_name(monkeypatch):
    """管理员更新用户时校验用户名/手机号格式，并在响应中补齐部门名称。"""
    target = User(id=2, username="old_name", uid="old", password_hash="x", role="user", department_id=1)
    admin = User(id=1, username="admin", uid="admin", password_hash="x", role="superadmin", department_id=1)
    saved: list[User] = []

    class FakeUserRepository:
        """提供按 id 查询、唯一性查询与保存的内存仓储替身。"""

        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def get_active_by_id(self, _user_id: int):
            """返回目标用户。"""
            return target

        async def get_by_username(self, _username: str, exclude_user_id: int | None = None):
            """验证排除了当前用户且返回无冲突。"""
            assert exclude_user_id == 2
            return None

        async def get_by_phone_excluding(self, _phone: str, exclude_user_id: int):
            """验证排除了当前用户且返回无冲突。"""
            assert exclude_user_id == 2
            return None

        async def save(self, user: User) -> None:
            """记录保存的用户。"""
            saved.append(user)

    class FakeDepartmentRepository:
        """按部门 id 返回固定名称的仓储替身。"""

        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def get_name_by_id(self, department_id: int):
            """返回固定部门名称。"""
            assert department_id == 1
            return "研发部"

    async def fake_log_operation(*_args, **_kwargs) -> None:
        """跳过操作日志持久化。"""

    monkeypatch.setattr(auth_router, "UserRepository", FakeUserRepository)
    monkeypatch.setattr(auth_router, "DepartmentRepository", FakeDepartmentRepository)
    monkeypatch.setattr(auth_router, "log_operation", fake_log_operation)

    with pytest.raises(HTTPException) as exc_info:
        await auth_router.update_user(2, UserUpdate(username="a"), _FakeRequest(), current_user=admin, db=_FakeSession())
    assert exc_info.value.status_code == 400

    with pytest.raises(HTTPException) as exc_info:
        await auth_router.update_user(2, UserUpdate(phone_number="123"), _FakeRequest(), current_user=admin, db=_FakeSession())
    assert exc_info.value.status_code == 400

    result = await auth_router.update_user(
        2,
        UserUpdate(username="valid_name", phone_number="13800138000"),
        _FakeRequest(),
        current_user=admin,
        db=_FakeSession(),
    )

    assert saved == [target]
    assert result["username"] == "valid_name"
    assert result["phone_number"] == "13800138000"
    assert result["department_name"] == "研发部"


@pytest.mark.asyncio
async def test_update_profile_returns_department_name(monkeypatch):
    """个人资料更新响应同样补齐当前用户部门名称。"""
    current_user = User(id=2, username="old_name", uid="old", password_hash="x", role="user", department_id=1)

    class FakeUserRepository:
        """提供用户名冲突查询与保存的仓库替身。"""

        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def get_by_username(self, _username: str, exclude_user_id: int | None = None):
            """返回无用户名冲突。"""
            assert exclude_user_id == 2
            return None

        async def save(self, _user: User) -> None:
            """模拟保存成功。"""

    class FakeDepartmentRepository:
        """按部门 id 返回固定名称的仓储替身。"""

        def __init__(self, _db):
            """忽略数据库会话参数。"""
            pass

        async def get_name_by_id(self, department_id: int):
            """返回固定部门名称。"""
            assert department_id == 1
            return "研发部"

    async def fake_log_operation(*_args, **_kwargs) -> None:
        """跳过操作日志持久化。"""

    monkeypatch.setattr(auth_router, "UserRepository", FakeUserRepository)
    monkeypatch.setattr(auth_router, "DepartmentRepository", FakeDepartmentRepository)
    monkeypatch.setattr(auth_router, "log_operation", fake_log_operation)

    result = await auth_router.update_profile(
        UserProfileUpdate(username="new_name"),
        _FakeRequest(),
        current_user=current_user,
        db=_FakeSession(),
    )

    assert result["username"] == "new_name"
    assert result["department_name"] == "研发部"
