"""Owner 派生工程信任 verifier 的负向测试。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.verify_engineering_contracts import AGENTS_FILE_BUDGETS, verify


class EngineeringContractVerifierTest(unittest.TestCase):
    """证明 verifier 会从真实 Owner 检查接线与架构边界。"""

    def setUp(self) -> None:
        """为每个用例构建包含有效 workflow 与 AGENTS 文件的最小临时仓库。"""
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self._write("owner.md", "owner\n")
        self._write(
            "backend/server/routers/valid_router.py",
            "async def route():\n    return None\n",
        )
        self._write(
            "web/src/components/ValidComponent.vue",
            "<template><div>ok</div></template>\n",
        )
        self._write_valid_workflows()
        self._write_valid_agents_files()

    def tearDown(self) -> None:
        """清理临时目录。"""
        self.tempdir.cleanup()

    def _write(self, relative: str, content: str) -> None:
        """在临时仓库根下写入相对路径文件，必要时创建父目录。"""
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def _write_valid_workflows(self) -> None:
        """写入满足 verifier 要求的信任、后端单测、前端、系统与真 provider 探针 workflow。"""
        self._write(
            ".github/workflows/trust.yml",
            """on:
  pull_request:
jobs:
  verify:
    steps:
      - run: python3 scripts/verify_engineering_contracts.py
      - run: python3 -m unittest scripts.test_verify_engineering_contracts
""",
        )
        self._write(
            ".github/workflows/test.yml",
            """on:
  pull_request:
    paths:
      - '.env.template'
      - 'backend/**'
      - 'docker/**'
      - 'scripts/init.sh'
      - 'scripts/init.ps1'
      - 'scripts/test_init_security.ps1'
      - '.github/workflows/test.yml'
jobs:
  unit:
    steps:
      - run: uv run pytest test/unit -m 'not slow' -q
  powershell:
    steps:
      - run: pwsh -NoProfile -File scripts/test_init_security.ps1
""",
        )
        self._write(
            ".github/workflows/web.yml",
            """on:
  pull_request:
    paths:
      - 'web/**'
      - '.github/workflows/web.yml'
jobs:
  web:
    steps:
      - run: pnpm run lint:check && pnpm run test:unit && pnpm run build
""",
        )
        self._write(
            ".github/workflows/system-tests.yml",
            """on:
  pull_request:
    paths:
      - 'backend/package/copiaclaw/**'
      - 'backend/server/**'
      - 'backend/test/integration/**'
      - 'backend/test/e2e/**'
      - 'backend/test/support/**'
      - 'docker/**'
      - '.github/workflows/system-tests.yml'
jobs:
  system:
    steps:
      - run: docker compose exec -T api uv run --no-sync --no-dev pytest test/integration/api/test_system_router_api.py::test_health_endpoint_is_public test/integration/api/test_system_router_api.py::test_readiness_endpoint_proves_core_runtime_dependencies test/integration/api/test_system_router_api.py::test_discovery_and_openapi_declare_full_knowledge_capabilities -q
      - run: docker compose exec -T api uv run --no-sync --no-dev pytest test/integration/services/test_schema_migration_version.py -q
      - run: docker compose exec -T api uv run --no-sync --no-dev pytest test/integration/services/test_agent_request_queue_concurrency.py -q
      - run: docker compose exec -T api uv run --no-sync --no-dev pytest test/integration/services/test_agent_run_lease.py -q
      - run: docker compose exec -T -e TEST_USERNAME="$E2E_USERNAME" -e TEST_PASSWORD="$E2E_PASSWORD" api uv run --no-sync --no-dev pytest test/integration/api/test_agent_run_result_causality.py -q
      - run: |
          set -o pipefail
          timeout 120 docker compose exec -T -e TEST_USERNAME="$E2E_USERNAME" -e TEST_PASSWORD="$E2E_PASSWORD" api uv run --no-sync --no-dev pytest test/integration/api/test_chat_router.py::test_thread_message_audits_return_persisted_facts_without_leaking_into_history -q --setup-show -o faulthandler_timeout=30 2>&1 | tee /tmp/message-audit.log
      - run: docker compose exec -T -e E2E_USERNAME -e E2E_PASSWORD api uv run --no-sync --no-dev pytest test/e2e/test_deterministic_agent_path_e2e.py -q
      - run: docker compose exec -T -e TEST_USERNAME="$E2E_USERNAME" -e TEST_PASSWORD="$E2E_PASSWORD" api uv run --no-sync --no-dev pytest test/integration/services/test_identity_admin_service.py test/integration/services/test_api_key_schema_migration.py test/integration/services/test_api_key_user_lifecycle.py test/integration/api/test_apikey_router.py -q
      - run: |
          docker compose exec -T -e TEST_USERNAME="$E2E_USERNAME" -e TEST_PASSWORD="$E2E_PASSWORD" api uv run --no-sync --no-dev pytest \\
          test/integration/services/test_workdir_user_workspace.py \\
          test/integration/services/test_user_skill_projection.py \\
          test/integration/api/test_skill_artifact_authorization.py -q
      - run: docker compose exec -T api uv run --no-sync --no-dev pytest test/integration/services/test_project_workdir_provisioner.py -q
""",
        )
        self._write(
            ".github/workflows/real-provider-probe.yml",
            """on:
  workflow_dispatch:
jobs:
  probe:
    steps:
      - run: |
          if [ -z "$SILICONFLOW_API_KEY" ]; then
            echo "SILICONFLOW_API_KEY repository secret is required for this manual probe." >&2
            exit 1
          fi
      - run: docker compose exec -T -e E2E_USERNAME -e E2E_PASSWORD api uv run --no-sync --no-dev pytest test/e2e/test_agent_async_e2e.py -q
""",
        )

    def _write_valid_agents_files(self) -> None:
        """写入满足 H1、字符预算与链接约束的根及子树 AGENTS 指令文件。"""
        self._write(
            "AGENTS.md",
            "# 根约定\n\n见 [架构](ARCHITECTURE.md)。\n",
        )
        self._write("ARCHITECTURE.md", "# 架构\n")
        self._write(
            "backend/AGENTS.md", "# Backend 约定\n见 [根约定](../AGENTS.md)。\n"
        )
        self._write("web/AGENTS.md", "# Web 约定\n见 [根约定](../AGENTS.md)。\n")

    def _errors(self) -> list[str]:
        """运行 verifier 并仅返回错误列表。"""
        return verify(self.root)[0]

    def test_valid_repository_passes(self) -> None:
        """验证完整有效的夹具仓库不产生任何错误。"""
        self.assertEqual(self._errors(), [])


    def test_workflow_command_drift_is_rejected(self) -> None:
        """验证信任 workflow 的命令被替换为其他脚本时被拒绝。"""
        path = self.root / ".github/workflows/trust.yml"
        path.write_text(
            path.read_text(encoding="utf-8").replace(
                "python3 scripts/verify_engineering_contracts.py",
                "python3 scripts/other.py",
            ),
            encoding="utf-8",
        )

        self.assertTrue(any("缺少实际 run step" in error for error in self._errors()))

    def test_comment_cannot_impersonate_workflow_run_step(self) -> None:
        """验证注释掉的 run 行不能冒充真实门禁步骤。"""
        path = self.root / ".github/workflows/trust.yml"
        path.write_text(
            path.read_text(encoding="utf-8").replace(
                "- run: python3 scripts/verify_engineering_contracts.py",
                "# run: python3 scripts/verify_engineering_contracts.py",
            ),
            encoding="utf-8",
        )

        self.assertTrue(any("缺少实际 run step" in error for error in self._errors()))

    def test_conditionally_skipped_step_is_rejected(self) -> None:
        """验证带 if 条件的门禁步骤因可能被跳过而被拒绝。"""
        path = self.root / ".github/workflows/trust.yml"
        path.write_text(
            path.read_text(encoding="utf-8").replace(
                "- run: python3 scripts/verify_engineering_contracts.py",
                "- if: ${{ false }}\n        run: python3 scripts/verify_engineering_contracts.py",
            ),
            encoding="utf-8",
        )

        self.assertTrue(any("被跳过或吞错" in error for error in self._errors()))

    def test_continue_on_error_step_is_rejected(self) -> None:
        """验证 continue-on-error 的门禁步骤被拒绝。"""
        path = self.root / ".github/workflows/trust.yml"
        path.write_text(
            path.read_text(encoding="utf-8").replace(
                "- run: python3 scripts/verify_engineering_contracts.py",
                "- continue-on-error: true\n        run: python3 scripts/verify_engineering_contracts.py",
            ),
            encoding="utf-8",
        )

        self.assertTrue(any("被跳过或吞错" in error for error in self._errors()))

    def test_conditionally_skipped_job_is_rejected(self) -> None:
        """验证带 if 条件的门禁 job 被拒绝。"""
        path = self.root / ".github/workflows/trust.yml"
        path.write_text(
            path.read_text(encoding="utf-8").replace(
                "  verify:\n    steps:",
                "  verify:\n    if: github.actor == 'trusted-only'\n    steps:",
            ),
            encoding="utf-8",
        )

        self.assertTrue(any("被跳过或吞错" in error for error in self._errors()))

    def test_gate_command_cannot_swallow_failure(self) -> None:
        """验证门禁命令追加 || true 吞掉失败时被拒绝。"""
        path = self.root / ".github/workflows/trust.yml"
        path.write_text(
            path.read_text(encoding="utf-8").replace(
                "python3 scripts/verify_engineering_contracts.py",
                "python3 scripts/verify_engineering_contracts.py || true",
            ),
            encoding="utf-8",
        )

        self.assertTrue(any("吞掉失败" in error for error in self._errors()))

    def test_trust_workflow_cannot_narrow_pull_request_paths(self) -> None:
        """验证全仓信任 workflow 添加 path filter 时被拒绝。"""
        path = self.root / ".github/workflows/trust.yml"
        path.write_text(
            path.read_text(encoding="utf-8").replace(
                "pull_request:\n", "pull_request:\n    paths: ['scripts/**']\n"
            ),
            encoding="utf-8",
        )

        self.assertTrue(
            any(
                "全仓信任 workflow 不得使用 path filter" in error
                for error in self._errors()
            )
        )

    def test_backend_unit_selector_cannot_drift_to_marker(self) -> None:
        """验证后端单测命令从 test/unit 漂移为 marker 选择时被拒绝。"""
        path = self.root / ".github/workflows/test.yml"
        path.write_text(
            path.read_text(encoding="utf-8").replace(
                "test/unit -m 'not slow'", "test -m unit"
            ),
            encoding="utf-8",
        )

        self.assertTrue(any("缺少实际 run step" in error for error in self._errors()))

    def test_backend_workflow_cannot_ignore_initialization_contract_changes(
        self,
    ) -> None:
        """验证后端 workflow PR paths 缺少初始化契约路径时被拒绝。"""
        path = self.root / ".github/workflows/test.yml"
        path.write_text(
            path.read_text(encoding="utf-8").replace("      - 'scripts/init.sh'\n", ""),
            encoding="utf-8",
        )

        self.assertTrue(
            any(
                "workflow PR paths 缺少 owning scope" in error
                for error in self._errors()
            )
        )

    def test_powershell_security_gate_cannot_be_removed(self) -> None:
        """验证 PowerShell 安全 gate 命令被移除或替换时被拒绝。"""
        path = self.root / ".github/workflows/test.yml"
        path.write_text(
            path.read_text(encoding="utf-8").replace(
                "pwsh -NoProfile -File scripts/test_init_security.ps1",
                "pwsh -NoProfile -File scripts/other.ps1",
            ),
            encoding="utf-8",
        )

        self.assertTrue(any("缺少实际 run step" in error for error in self._errors()))

    def test_system_workflow_cannot_narrow_owning_paths(self) -> None:
        """验证系统测试 workflow 删除任一 owning scope path 时被拒绝。"""
        path = self.root / ".github/workflows/system-tests.yml"
        original = path.read_text(encoding="utf-8")
        for owning_path in (
            "backend/package/copiaclaw/**",
            "backend/test/e2e/**",
            "backend/test/support/**",
            "docker/**",
        ):
            with self.subTest(owning_path=owning_path):
                path.write_text(
                    original.replace(f"      - '{owning_path}'\n", ""),
                    encoding="utf-8",
                )
                self.assertTrue(
                    any(
                        "workflow PR paths 缺少 owning scope" in error
                        and owning_path in error
                        for error in self._errors()
                    )
                )

    def test_system_workflow_required_command_cannot_be_removed(self) -> None:
        """验证系统测试 workflow 必需测试命令被替换时被拒绝。"""
        path = self.root / ".github/workflows/system-tests.yml"
        original = path.read_text(encoding="utf-8")
        for test_path in (
            "test/integration/services/test_project_workdir_provisioner.py",
            "test/e2e/test_deterministic_agent_path_e2e.py",
            'timeout 120 docker compose exec -T -e TEST_USERNAME="$E2E_USERNAME" -e TEST_PASSWORD="$E2E_PASSWORD" api uv run --no-sync --no-dev pytest test/integration/api/test_chat_router.py::test_thread_message_audits_return_persisted_facts_without_leaking_into_history -q --setup-show -o faulthandler_timeout=30 2>&1 | tee /tmp/message-audit.log',
        ):
            with self.subTest(test_path=test_path):
                path.write_text(
                    original.replace(
                        test_path,
                        "test/integration/services/test_removed_contract.py",
                    ),
                    encoding="utf-8",
                )
                self.assertTrue(
                    any("缺少实际 run step" in error for error in self._errors())
                )

    def test_authenticated_system_steps_cannot_drop_credentials(self) -> None:
        """恢复 HTTP 测试缺少账号的接线时 gate 必须拒绝。"""
        path = self.root / ".github/workflows/system-tests.yml"
        original = path.read_text(encoding="utf-8")
        for credential in (
            '-e TEST_USERNAME="$E2E_USERNAME" ',
            '-e TEST_PASSWORD="$E2E_PASSWORD" ',
        ):
            with self.subTest(credential=credential):
                path.write_text(original.replace(credential, ""), encoding="utf-8")
                errors = self._errors()
                for test_file in (
                    "test_agent_run_result_causality.py",
                    "test_apikey_router.py",
                    "test_skill_artifact_authorization.py",
                ):
                    self.assertTrue(
                        any(
                            "缺少实际 run step" in error and test_file in error
                            for error in errors
                        )
                    )

    def test_real_provider_probe_requires_manual_trigger(self) -> None:
        """验证真实 provider 探针 workflow 必须由 workflow_dispatch 手动触发。"""
        path = self.root / ".github/workflows/real-provider-probe.yml"
        path.write_text(
            path.read_text(encoding="utf-8").replace("workflow_dispatch:", "push:"),
            encoding="utf-8",
        )

        self.assertTrue(
            any(
                "workflow 不监听 workflow_dispatch" in error for error in self._errors()
            )
        )

    def test_real_provider_probe_command_cannot_be_removed(self) -> None:
        """验证真实 provider 探针必需 e2e 命令被替换时被拒绝。"""
        path = self.root / ".github/workflows/real-provider-probe.yml"
        path.write_text(
            path.read_text(encoding="utf-8").replace(
                "test/e2e/test_agent_async_e2e.py",
                "test/e2e/test_other_real_provider.py",
            ),
            encoding="utf-8",
        )

        self.assertTrue(any("缺少实际 run step" in error for error in self._errors()))

    def test_real_provider_probe_cannot_drop_credential_preflight(self) -> None:
        """验证真实 provider 探针凭据预检条件被反转时被拒绝。"""
        path = self.root / ".github/workflows/real-provider-probe.yml"
        path.write_text(
            path.read_text(encoding="utf-8").replace(
                'if [ -z "$SILICONFLOW_API_KEY" ]; then',
                'if [ -n "$SILICONFLOW_API_KEY" ]; then',
            ),
            encoding="utf-8",
        )

        self.assertTrue(any("缺少实际 run step" in error for error in self._errors()))

    def test_router_sqlalchemy_query_builder_is_rejected(self) -> None:
        """验证 router 引入 SQLAlchemy query builder 时被拒绝。"""
        self._write(
            "backend/server/routers/invalid_router.py",
            "from sqlalchemy import select\n",
        )

        self.assertTrue(
            any(
                "router 不得拥有 SQLAlchemy query builder" in error
                for error in self._errors()
            )
        )

    def test_router_execute_and_delete_are_rejected(self) -> None:
        """验证 router 直接调用 db.execute 与 db.delete 时被拒绝。"""
        self._write(
            "backend/server/routers/invalid_router.py",
            """async def route(db, user):
    await db.execute('query')
    await db.delete(user)
""",
        )

        errors = self._errors()
        self.assertTrue(any("db.execute" in error for error in errors))
        self.assertTrue(any("db.delete" in error for error in errors))

    def test_web_api_literal_outside_api_owner_is_rejected(self) -> None:
        """验证 web/src/apis 之外出现 /api 路径字面量时被拒绝。"""
        self._write(
            "web/src/components/InvalidComponent.vue",
            "<script>fetch('/api/users')</script>\n",
        )

        self.assertTrue(
            any(
                "web/src/apis 外不得拥有 /api 路径" in error for error in self._errors()
            )
        )

    def test_service_workspace_host_path_bypasses_are_rejected(self) -> None:
        """验证 Service/Repository 通过 import、路径函数或环境变量获取宿主工作目录时被拒绝。"""
        cases = (
            (
                "from copiaclaw.workspace.paths import user_workdir_host_dir\n",
                "普通 Service/Repository 不得取得 UserWorkspace 宿主 Path",
            ),
            (
                "import copiaclaw.workspace.paths as workspace_paths\n",
                "普通 Service/Repository 不得取得 UserWorkspace 宿主 Path",
            ),
            (
                "from copiaclaw.config import get_user_data_dir\n"
                "def scan():\n"
                "    return list((get_user_data_dir() / 'shared').iterdir())\n",
                "普通 Service/Repository 不得取得 UserWorkspace 宿主 Path",
            ),
            (
                "import os\nfrom pathlib import Path\n"
                "def scan():\n"
                "    return list(Path(os.environ['COPIACLAW_USER_DATA_DIR']).iterdir())\n",
                "不得读取 UserWorkspace 宿主根环境变量",
            ),
        )
        path = "backend/package/copiaclaw/services/invalid_service.py"
        for source, expected_error in cases:
            with self.subTest(source=source):
                self._write(path, source)
                self.assertTrue(
                    any(expected_error in error for error in self._errors())
                )

    def test_agents_instruction_file_missing_is_rejected(self) -> None:
        """验证缺少必需的 AGENTS 指令文件时被拒绝。"""
        (self.root / "backend/AGENTS.md").unlink()

        self.assertTrue(
            any("缺少 AGENTS 指令文件" in error for error in self._errors())
        )

    def test_agents_instruction_broken_link_is_rejected(self) -> None:
        """验证 AGENTS 文件中的失效相对链接被拒绝。"""
        path = self.root / "AGENTS.md"
        path.write_text("# 根约定\n\n见 [断链](missing-guide.md)。\n", encoding="utf-8")

        self.assertTrue(any("AGENTS 指令引用失效" in error for error in self._errors()))

    def test_agents_instruction_external_link_is_allowed(self) -> None:
        """验证 AGENTS 文件中的外部链接与锚点链接被允许。"""
        path = self.root / "AGENTS.md"
        path.write_text(
            "# 根约定\n\n参考 [规范](https://example.com/spec) 与 [锚点](#任务)。\n",
            encoding="utf-8",
        )

        self.assertEqual(self._errors(), [])

    def test_agents_instruction_multiple_h1_is_rejected(self) -> None:
        """验证 AGENTS 文件出现多个 H1 标题时被拒绝。"""
        path = self.root / "web/AGENTS.md"
        path.write_text(
            "# Web 约定\n\n# 重复标题\n见 [根约定](../AGENTS.md)。\n",
            encoding="utf-8",
        )

        self.assertTrue(any("必须有且只有一个 H1" in error for error in self._errors()))

    def test_agents_instruction_budget_overflow_is_rejected(self) -> None:
        """验证 AGENTS 文件超出字符预算时按文件路径报告错误。"""
        for relative in AGENTS_FILE_BUDGETS:
            with self.subTest(relative=relative):
                path = self.root / relative
                path.write_text("# 标题\n\n" + "规则" * 3000 + "\n", encoding="utf-8")

                self.assertTrue(
                    any(
                        "超出字符预算" in error and relative in error
                        for error in self._errors()
                    )
                )


    def test_projection_is_derived_from_current_owners(self) -> None:
        """验证 verifier 返回的投影从当前 Owner 派生 workflow 与 AGENTS 清单。"""
        errors, projection = verify(self.root)

        self.assertEqual(errors, [])
        self.assertTrue(projection["derived"])
        self.assertNotIn("decisions", projection)
        self.assertNotIn("postmortems", projection)
        self.assertEqual(
            {workflow["path"] for workflow in projection["workflows"]},
            {
                ".github/workflows/trust.yml",
                ".github/workflows/test.yml",
                ".github/workflows/web.yml",
                ".github/workflows/system-tests.yml",
                ".github/workflows/real-provider-probe.yml",
            },
        )


if __name__ == "__main__":
    unittest.main()
