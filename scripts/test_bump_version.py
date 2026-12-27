"""bump-version 脚本的回归测试。

在临时仓库中复制脚本与版本入口 fixture，验证正式/开发版本升级范围、changelog 保护与非法版本写入前拒绝。"""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


class BumpVersionScriptTests(unittest.TestCase):
    """验证版本脚本同步活动引用且保留历史记录。"""

    def _create_fixture(self, root: Path) -> Path:
        """创建包含重复版本入口和历史记录的最小仓库。"""
        script = root / "scripts/bump-version.sh"
        script.parent.mkdir(parents=True)
        shutil.copy2(Path(__file__).with_name("bump-version.sh"), script)

        fixtures = {
            "backend/package/pyproject.toml": 'version = "1.0.0.beta1"\n',
            "backend/pyproject.toml": 'version = "1.0.0.beta1"\n',
            "backend/uv.lock": (
                'name = "copiaclaw"\nversion = "1.0.0b1"\n\n'
                'name = "copiaclaw-workspace"\nversion = "1.0.0b1"\n'
            ),
            "packages/copiaclaw-cli/pyproject.toml": 'version = "1.0.0.beta1"\n',
            "packages/copiaclaw-cli/src/copiaclaw_cli/__init__.py": '__version__ = "1.0.0.beta1"\n',
            "packages/copiaclaw-cli/uv.lock": 'name = "copiaclaw-cli"\nversion = "1.0.0b1"\n',
            "web/package.json": '{\n  "version": "1.0.0.beta1"\n}\n',
            "docker-compose.yml": "\n".join(
                f"image: ${{COMPOSE_PROJECT_NAME:-copiaclaw}}-{name}:${{COPIACLAW_VERSION:-1.0.0.beta1}}"
                for name in (
                    "api",
                    "api",
                    "api",
                    "sandbox-provisioner",
                    "web",
                )
            )
            + "\n",
            "docker-compose.prod.yml": "\n".join(
                f"image: {name}:${{COPIACLAW_VERSION:-1.0.0.beta1}}"
                for name in ("copiaclaw-api", "copiaclaw-api", "copiaclaw-api", "copiaclaw-web")
            )
            + "\n",
            "README.md": (
                "当前仓库默认配置对应 `v1.0.0.beta1`。\n"
                "git clone --branch v1.0.0.beta1 --depth 1 https://github.com/jerry1993-tech/CopiaClaw.git\n"
            ),
            "README.en.md": (
                "git clone --branch v1.0.0.beta1 --depth 1 https://github.com/jerry1993-tech/CopiaClaw.git\n"
            ),
            "docs/intro/quick-start.md": (
                "仓库当前默认配置对应 `v1.0.0.beta1`。\n"
                "git clone --branch v1.0.0.beta1 --depth 1 https://github.com/jerry1993-tech/CopiaClaw.git\n"
            ),
            "docs/advanced/deployment.md": (
                "从 v1.0.0 升级到当前 `v1.0.0.beta1`。\n"
                "git checkout v1.0.0.beta1\n"
            ),
            "docs/.vitepress/theme/components/CopiaClawHome.vue": (
                "git clone --branch v1.0.0.beta1 --depth 1 https://github.com/jerry1993-tech/CopiaClaw.git\n"
            ),
            "docs/develop-guides/changelog.md": "## v1.0.0.beta1 (历史记录)\n",
        }
        for relative_path, content in fixtures.items():
            path = root / relative_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        return script

    def test_release_bump_updates_current_references_only(self) -> None:
        """正式版本升级应覆盖重复入口但不改 changelog。"""
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            script = self._create_fixture(root)
            subprocess.run(
                ["bash", str(script), "1.0.0.beta2"],
                input="y\n",
                text=True,
                check=True,
                capture_output=True,
            )

            current_paths = [
                "backend/package/pyproject.toml",
                "backend/pyproject.toml",
                "backend/uv.lock",
                "packages/copiaclaw-cli/pyproject.toml",
                "packages/copiaclaw-cli/src/copiaclaw_cli/__init__.py",
                "packages/copiaclaw-cli/uv.lock",
                "web/package.json",
                "docker-compose.yml",
                "docker-compose.prod.yml",
                "README.md",
                "README.en.md",
                "docs/intro/quick-start.md",
                "docs/advanced/deployment.md",
                "docs/.vitepress/theme/components/CopiaClawHome.vue",
            ]
            for relative_path in current_paths:
                content = (root / relative_path).read_text()
                self.assertIn("1.0.0.beta2", content, relative_path)
                self.assertNotIn("1.0.0.beta1", content, relative_path)
                self.assertNotIn("1.0.0b1", content, relative_path)

            self.assertEqual(
                (root / "docker-compose.yml").read_text().count("1.0.0.beta2"), 5
            )
            self.assertEqual(
                (root / "docker-compose.prod.yml").read_text().count("1.0.0.beta2"), 4
            )
            changelog = (root / "docs/develop-guides/changelog.md").read_text()
            self.assertIn("v1.0.0.beta1", changelog)
            self.assertNotIn("v1.0.0.beta2", changelog)

    def test_dev_bump_keeps_release_document_references(self) -> None:
        """开发版本升级不得移动公开发布文档的稳定目标。"""
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            script = self._create_fixture(root)
            subprocess.run(
                ["bash", str(script), "--dev", "1.0.0.dev2"],
                input="y\n",
                text=True,
                check=True,
                capture_output=True,
            )

            self.assertIn(
                'version = "1.0.0.dev2"',
                (root / "backend/package/pyproject.toml").read_text(),
            )
            for relative_path in (
                "packages/copiaclaw-cli/pyproject.toml",
                "packages/copiaclaw-cli/src/copiaclaw_cli/__init__.py",
                "packages/copiaclaw-cli/uv.lock",
            ):
                content = (root / relative_path).read_text()
                self.assertIn("1.0.0.dev2", content, relative_path)
                self.assertNotIn("1.0.0.beta1", content, relative_path)
                self.assertNotIn("1.0.0b1", content, relative_path)
            for relative_path in (
                "README.md",
                "README.en.md",
                "docs/intro/quick-start.md",
                "docs/advanced/deployment.md",
                "docs/.vitepress/theme/components/CopiaClawHome.vue",
            ):
                self.assertIn("1.0.0.beta1", (root / relative_path).read_text())
                self.assertNotIn("1.0.0.dev2", (root / relative_path).read_text())

    def test_invalid_version_is_rejected_before_writes(self) -> None:
        """非法版本输入必须在读取或改写项目文件前失败。"""
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            script = root / "scripts/bump-version.sh"
            script.parent.mkdir(parents=True)
            shutil.copy2(Path(__file__).with_name("bump-version.sh"), script)

            result = subprocess.run(
                ["bash", str(script), "1.0.0;touch-pwned"],
                text=True,
                capture_output=True,
            )

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("版本号格式无效", result.stdout)
            self.assertFalse((root / "touch-pwned").exists())


if __name__ == "__main__":
    unittest.main()
