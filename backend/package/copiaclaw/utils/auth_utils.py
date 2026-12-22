"""认证工具：API Key 生成与派生、Argon2 密码哈希以及 JWT 签发校验。

安全密钥全部来自环境变量；生产环境缺失、过弱或复用密钥时显式失败，开发环境才允许生成进程级临时随机值。
"""

import hashlib
import hmac
import os
import secrets
from datetime import timedelta
from typing import Any

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHash, VerificationError, VerifyMismatchError

from copiaclaw.utils.datetime_utils import utc_now

JWT_ALGORITHM = "HS256"
JWT_EXPIRATION = 7 * 24 * 60 * 60
JWT_AUDIENCE = "copiaclaw-know-api"
PUBLIC_DEFAULT_JWT_SECRET_KEY = "copiaclaw_know_secure_key"
PASSWORD_HASHER = PasswordHasher()
SECURITY_SECRET_NAMES = (
    "JWT_SECRET_KEY",
    "API_KEY_DERIVATION_SECRET",
    "SANDBOX_PROVISIONER_TOKEN",
)


def _is_production_env() -> bool:
    """判断 COPIACLAW_ENV 是否指向生产环境（prod/production）。"""
    return os.environ.get("COPIACLAW_ENV", "development").strip().lower() in {"prod", "production"}


def _get_or_create_dev_env(name: str, value_factory) -> str:
    """读取环境变量；非生产环境缺失时调用 value_factory 生成临时值并写回环境变量。"""
    value = os.environ.get(name, "").strip()
    if value:
        return value
    if _is_production_env():
        raise ValueError(f"{name} 未配置，请在生产环境的 .env.prod 中设置持久化随机值")

    value = value_factory()
    os.environ[name] = value
    print(f"{name} 未配置，开发环境已自动生成临时随机值，服务重启后会重新生成。")
    return value


def _validate_configured_security_secrets(*, required_names: tuple[str, ...]) -> dict[str, str]:
    """校验进程实际收到的安全密钥，而不是 dotenv 原始文本。"""

    values = {name: os.environ.get(name, "") for name in SECURITY_SECRET_NAMES}
    for name in required_names:
        if not values[name]:
            raise ValueError(f"{name} 未配置")
    for name, value in values.items():
        if not value:
            continue
        if value != value.strip():
            raise ValueError(f"{name} 不能包含首尾空白")
        if len(value) < 32:
            raise ValueError(f"{name} 必须配置为至少 32 个字符的持久随机值")

    populated = [(name, value) for name, value in values.items() if value]
    for index, (name, value) in enumerate(populated):
        for other_name, other_value in populated[index + 1 :]:
            if hmac.compare_digest(value, other_value):
                raise ValueError(f"安全密钥必须相互独立: {name} 与 {other_name} 不得复用")
    return values


def _get_jwt_secret_key() -> str:
    """读取 JWT_SECRET_KEY，开发环境缺失时生成随机值，并校验生产禁用默认值及密钥强度。"""
    secret_key = os.environ.get("JWT_SECRET_KEY", "")
    if not secret_key:
        if _is_production_env():
            raise ValueError("JWT_SECRET_KEY 未配置，请在生产环境的 .env.prod 中设置持久化随机值")
        secret_key = secrets.token_hex(32)
        os.environ["JWT_SECRET_KEY"] = secret_key
        print("JWT_SECRET_KEY 未配置，开发环境已自动生成临时随机值，服务重启后会重新生成。")
    if _is_production_env() and secret_key == PUBLIC_DEFAULT_JWT_SECRET_KEY:
        raise ValueError("JWT_SECRET_KEY 不能使用公开默认密钥，请重新生成随机强密钥")
    _validate_configured_security_secrets(required_names=("JWT_SECRET_KEY",))
    return secret_key


def _get_api_key_derivation_secret() -> str:
    """读取并校验 API Key 派生主密钥 API_KEY_DERIVATION_SECRET。"""
    return _validate_configured_security_secrets(required_names=("API_KEY_DERIVATION_SECRET",))[
        "API_KEY_DERIVATION_SECRET"
    ]


def _get_jwt_issuer() -> str:
    """由 COPIACLAW_INSTANCE_ID 组装 JWT issuer；开发环境缺失时自动创建实例 ID。"""
    instance_id = _get_or_create_dev_env("COPIACLAW_INSTANCE_ID", lambda: f"instance-{secrets.token_hex(8)}")
    return f"copiaclaw-know:{instance_id}"


class AuthUtils:
    """认证相关静态方法集合，本身不保存实例状态。"""

    @staticmethod
    def generate_api_key() -> tuple[str, str, str]:
        """生成随机 API Key，返回 (完整 Key, SHA-256 哈希, 12 位前缀)。"""
        random_part = secrets.token_hex(24)
        full_key = f"yxkey_{random_part}"
        key_hash = hashlib.sha256(full_key.encode()).hexdigest()
        key_prefix = full_key[:12]
        return full_key, key_hash, key_prefix

    @staticmethod
    def derive_api_key(idempotency_scope: str, subject_id: int | str) -> tuple[str, str, str]:
        """由稳定幂等域确定性派生可重放的 API Key，数据库仍只保存 hash。"""

        scope = str(idempotency_scope).strip()
        if not scope:
            raise ValueError("API Key 幂等域不能为空")
        payload = f"copiaclaw-api-key-v1:{subject_id}:{scope}".encode()
        digest = hmac.new(_get_api_key_derivation_secret().encode(), payload, hashlib.sha256).hexdigest()
        full_key = f"yxkey_{digest[:48]}"
        return full_key, hashlib.sha256(full_key.encode()).hexdigest(), full_key[:12]

    @staticmethod
    def require_api_key_derivation_secret() -> None:
        """在服务发布前验证独立、持久的 API Key 派生主密钥。"""

        _get_api_key_derivation_secret()

    @staticmethod
    def require_security_secrets() -> None:
        """在任何外部服务启动前校验三项真实运行时安全密钥。"""

        _get_jwt_secret_key()
        _validate_configured_security_secrets(required_names=SECURITY_SECRET_NAMES)

    @staticmethod
    def hash_password(password: str) -> str:
        """使用 Argon2 生成密码哈希。"""
        return PASSWORD_HASHER.hash(password)

    @staticmethod
    def verify_password(stored_password: str, provided_password: str) -> bool:
        """校验明文密码与已存 Argon2 哈希；非 Argon2 哈希或校验异常返回 False。"""
        if not stored_password.startswith("$argon2"):
            return False
        try:
            return PASSWORD_HASHER.verify(stored_password, provided_password)
        except (InvalidHash, VerifyMismatchError, VerificationError):
            return False

    @staticmethod
    def create_access_token(data: dict[str, Any], expires_delta: timedelta | None = None) -> str:
        """签发 HS256 JWT，写入 exp/iss/aud；sub 等声明由调用方传入 data。"""
        to_encode = data.copy()
        expire = utc_now() + (expires_delta or timedelta(seconds=JWT_EXPIRATION))
        to_encode.update({"exp": expire, "iss": _get_jwt_issuer(), "aud": JWT_AUDIENCE})
        return jwt.encode(to_encode, _get_jwt_secret_key(), algorithm=JWT_ALGORITHM)

    @staticmethod
    def decode_token(token: str) -> dict[str, Any] | None:
        """校验签名、issuer、audience 与必需声明并解码 JWT；失败返回 None。"""
        try:
            return jwt.decode(
                token,
                _get_jwt_secret_key(),
                algorithms=[JWT_ALGORITHM],
                issuer=_get_jwt_issuer(),
                audience=JWT_AUDIENCE,
                options={"require": ["exp", "sub", "iss", "aud"]},
            )
        except (jwt.PyJWTError, ValueError):
            return None

    @staticmethod
    def verify_access_token(token: str) -> dict[str, Any]:
        """校验并解码 JWT；过期或无效令牌转为 ValueError。"""
        try:
            return jwt.decode(
                token,
                _get_jwt_secret_key(),
                algorithms=[JWT_ALGORITHM],
                issuer=_get_jwt_issuer(),
                audience=JWT_AUDIENCE,
                options={"require": ["exp", "sub", "iss", "aud"]},
            )
        except jwt.ExpiredSignatureError:
            raise ValueError("令牌已过期")
        except jwt.InvalidTokenError:
            raise ValueError("无效的令牌")
