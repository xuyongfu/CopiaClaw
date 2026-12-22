"""Preview Owner 的静态依赖方向。"""

from __future__ import annotations

import ast
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[3] / "package" / "copiaclaw"


def _imports(relative_path: str) -> set[str]:
    """解析包内模块的静态 import 语句，返回导入的模块名集合。"""
    tree = ast.parse((PACKAGE_ROOT / relative_path).read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


def test_common_filepreview_does_not_import_domain_storage_or_http() -> None:
    """公共文件预览工具不得依赖 workspace/knowledge/storage 或 HTTP 框架。"""
    imports = _imports("utils/filepreview.py")

    assert not any(
        module.startswith(("copiaclaw.workspace", "copiaclaw.knowledge", "copiaclaw.storage", "fastapi", "starlette"))
        for module in imports
    )


def test_knowledge_and_artifact_do_not_import_workspace_preview() -> None:
    """知识库与 artifact 服务不得反向导入 workspace 预览模块。"""
    for relative_path in ("knowledge/base.py", "knowledge/preview.py", "services/artifact_service.py"):
        assert "copiaclaw.workspace.preview" not in _imports(relative_path)
