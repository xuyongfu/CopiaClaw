"""CLI 配置读写与 URL 归一化的单元测试。

覆盖默认 local remote、凭据持久化、URL 变更清理凭据、特殊字符转义与配置文件权限。"""
from copiaclaw_cli.config import ConfigStore, normalize_remote_url


def test_normalize_remote_url_adds_scheme_and_removes_api_suffix():
    """验证 normalize_remote_url 补齐 http scheme 并剥离末尾 /api 后缀。"""
    assert normalize_remote_url("localhost:5173") == "http://localhost:5173"
    assert normalize_remote_url("https://example.com/api") == "https://example.com"
    assert normalize_remote_url("https://example.com/copiaclaw/api") == "https://example.com/copiaclaw"


def test_config_store_uses_implicit_local_default(tmp_path):
    """验证不存在的配置文件加载为 local 默认 remote。"""
    store = ConfigStore(tmp_path / "config.toml")
    config = store.load()

    assert config.current == "local"
    assert config.remotes["local"].url == "http://localhost:5173"


def test_config_store_persists_remote_credentials(tmp_path):
    """验证 remote URL、当前选择与 API 凭据可持久化并重新加载。"""
    store = ConfigStore(tmp_path / "config.toml")
    config = store.load()
    remote = config.set_remote("prod", "https://example.com/api")
    remote.api_key = "yxkey_test"
    remote.api_key_id = "12"
    config.use_remote("prod")
    store.save(config)

    loaded = store.load()
    assert loaded.current == "prod"
    assert loaded.remotes["prod"].url == "https://example.com"
    assert loaded.remotes["prod"].api_key == "yxkey_test"
    assert loaded.remotes["prod"].api_key_id == "12"


def test_remote_url_change_clears_credentials(tmp_path):
    """验证同一 remote 的 URL 变更时清除旧 API Key 凭据。"""
    store = ConfigStore(tmp_path / "config.toml")
    config = store.load()
    remote = config.set_remote("prod", "https://one.example.com")
    remote.api_key = "yxkey_old"
    remote.api_key_id = "12"

    config.set_remote("prod", "https://two.example.com")

    assert config.remotes["prod"].api_key == ""
    assert config.remotes["prod"].api_key_id == ""


def test_config_escapes_special_chars_in_remote_name(tmp_path):
    """验证包含引号与反斜杠的 remote 名称可转义写入并往返解析。"""
    store = ConfigStore(tmp_path / "config.toml")
    config = store.load()
    # remote 名称由用户输入，可能包含引号/反斜杠，需转义后仍能往返解析。
    name = 'pr"o\\d'
    config.set_remote(name, "https://example.com")
    config.use_remote(name)
    store.save(config)

    loaded = store.load()
    assert loaded.current == name
    assert loaded.remotes[name].url == "https://example.com"


def test_config_file_is_created_with_owner_only_permissions(tmp_path):
    """验证保存配置文件后权限为仅属主可读写的 0600。"""
    import stat as stat_module

    path = tmp_path / "config.toml"
    store = ConfigStore(path)
    store.save(store.load())

    mode = stat_module.S_IMODE(path.stat().st_mode)
    assert mode == 0o600

def test_config_escapes_control_characters_roundtrip(tmp_path):
    """验证换行、制表符及其他控制字符转义后仍可被 TOML 解析器完整还原。"""
    store = ConfigStore(tmp_path / "config.toml")
    config = store.load()
    name = "line1\nline2\t\x01"
    config.set_remote(name, "https://example.com")
    value = config.remotes[name]
    value.api_key = "a\nb\x7f"

    store.save(config)
    loaded = store.load()

    assert loaded.remotes[name].api_key == "a\nb\x7f"
    raw = (tmp_path / "config.toml").read_text(encoding="utf-8")
    assert "line1\\nline2\\t\\u0001" in raw
    assert "a\\nb\\u007F" in raw
