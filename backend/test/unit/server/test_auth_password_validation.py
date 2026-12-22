"""覆盖管理员与用户密码模型的长度校验约束及密码可选语义。"""
import pytest
from pydantic import ValidationError

from server.routers.auth_dept_router import DepartmentCreate
from server.routers.auth_router import InitializeAdmin, UserCreate, UserUpdate


@pytest.mark.parametrize(
    ("model", "payload"),
    [
        (InitializeAdmin, {"uid": "admin", "password": "short"}),
        (UserCreate, {"username": "user", "password": "short"}),
        (UserUpdate, {"password": "short"}),
        (
            DepartmentCreate,
            {
                "name": "department",
                "admin_uid": "admin",
                "admin_password": "short",
            },
        ),
    ],
)
def test_admin_password_models_reject_passwords_shorter_than_eight_characters(model, payload):
    """验证初始化管理员、创建与更新用户及创建部门管理员模型拒绝不足 8 位密码并报告 string_too_short。"""
    with pytest.raises(ValidationError) as exc_info:
        model.model_validate(payload)

    assert exc_info.value.errors()[0]["type"] == "string_too_short"


@pytest.mark.parametrize(
    ("model", "payload"),
    [
        (InitializeAdmin, {"uid": "admin", "password": "12345678"}),
        (UserCreate, {"username": "user", "password": "12345678"}),
        (UserUpdate, {"password": "12345678"}),
        (
            DepartmentCreate,
            {
                "name": "department",
                "admin_uid": "admin",
                "admin_password": "12345678",
            },
        ),
    ],
)
def test_admin_password_models_accept_eight_character_passwords(model, payload):
    """验证上述模型接受恰好 8 位密码。"""
    assert model.model_validate(payload)


def test_user_update_allows_password_to_be_omitted():
    """验证 UserUpdate 可省略 password 且值为 None。"""
    assert UserUpdate().password is None
