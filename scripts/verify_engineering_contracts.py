"""仓库根目录运行的工程信任校验脚本，从真实 Owner 派生检查而不维护中央主张清单。"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROUTER_DB_METHODS = frozenset(
    {
        "execute",
        "scalar",
        "scalars",
        "get",
        "add",
        "add_all",
        "delete",
        "flush",
        "merge",
    }
)
ROUTER_DB_RECEIVERS = frozenset({"db", "session", "connection", "database"})
WORKSPACE_HOST_PATH_EXPORTS = frozenset(
    {
        "global_user_data_dir",
        "user_workspace_dir",
        "user_workdir_host_dir",
    }
)
DIRECT_WEB_API_LITERAL = re.compile(r"(?P<quote>['\"`])/api(?:[/ ?]|(?P=quote))")
AGENTS_FILE_BUDGETS = {
    "AGENTS.md": 5000,
    "backend/AGENTS.md": 2400,
    "web/AGENTS.md": 1000,
}
AGENTS_LINK_PATTERN = re.compile(r"\[[^\]]+\]\(([^)\s]+)\)")
EXTERNAL_LINK_PREFIXES = ("http://", "https://", "mailto:")
MARKDOWN_FENCE_OPEN = re.compile(r"^ {0,3}(?P<fence>`{3,}|~{3,})(?P<info>.*)$")
MARKDOWN_BLOCKQUOTE_PREFIX = re.compile(r"^ {0,3}> ?")
MARKDOWN_LIST_ITEM = re.compile(
    r"^(?P<indent> {0,3})(?P<marker>[-+*]|\d{1,9}[.)])(?P<spacing> {1,4})(?P<content>.*)$"
)


@dataclass(frozen=True)
class WorkflowContract:
    """由 workflow 文件自身拥有的最小可执行接线要求。"""

    path: str
    commands: tuple[str, ...]
    trigger: str = "pull_request"
    required_paths: tuple[str, ...] = ()
    unfiltered_pull_request: bool = False


WORKFLOW_CONTRACTS = (
    WorkflowContract(
        path=".github/workflows/trust.yml",
        commands=(
            "python3 scripts/verify_engineering_contracts.py",
            "python3 -m unittest scripts.test_verify_engineering_contracts",
        ),
        unfiltered_pull_request=True,
    ),
    WorkflowContract(
        path=".github/workflows/test.yml",
        commands=(
            "uv run pytest test/unit -m 'not slow' -q",
            "pwsh -NoProfile -File scripts/test_init_security.ps1",
        ),
        required_paths=(
            ".env.template",
            "backend/**",
            "docker/**",
            "scripts/init.sh",
            "scripts/init.ps1",
            "scripts/test_init_security.ps1",
            ".github/workflows/test.yml",
        ),
    ),
    WorkflowContract(
        path=".github/workflows/web.yml",
        commands=("pnpm run lint:check && pnpm run test:unit && pnpm run build",),
        required_paths=("web/**", ".github/workflows/web.yml"),
    ),
    WorkflowContract(
        path=".github/workflows/system-tests.yml",
        commands=(
            "docker compose exec -T api uv run --no-sync --no-dev pytest test/integration/api/test_system_router_api.py::test_health_endpoint_is_public test/integration/api/test_system_router_api.py::test_readiness_endpoint_proves_core_runtime_dependencies test/integration/api/test_system_router_api.py::test_discovery_and_openapi_declare_full_knowledge_capabilities -q",
            "docker compose exec -T api uv run --no-sync --no-dev pytest test/integration/services/test_schema_migration_version.py -q",
            "docker compose exec -T api uv run --no-sync --no-dev pytest test/integration/services/test_agent_request_queue_concurrency.py -q",
            "docker compose exec -T api uv run --no-sync --no-dev pytest test/integration/services/test_agent_run_lease.py -q",
            'docker compose exec -T -e TEST_USERNAME="$E2E_USERNAME" -e TEST_PASSWORD="$E2E_PASSWORD" api uv run --no-sync --no-dev pytest test/integration/api/test_agent_run_result_causality.py -q',
            'set -o pipefail timeout 120 docker compose exec -T -e TEST_USERNAME="$E2E_USERNAME" -e TEST_PASSWORD="$E2E_PASSWORD" api uv run --no-sync --no-dev pytest test/integration/api/test_chat_router.py::test_thread_message_audits_return_persisted_facts_without_leaking_into_history -q --setup-show -o faulthandler_timeout=30 2>&1 | tee /tmp/message-audit.log',
            "docker compose exec -T -e E2E_USERNAME -e E2E_PASSWORD api uv run --no-sync --no-dev pytest test/e2e/test_deterministic_agent_path_e2e.py -q",
            'docker compose exec -T -e TEST_USERNAME="$E2E_USERNAME" -e TEST_PASSWORD="$E2E_PASSWORD" api uv run --no-sync --no-dev pytest test/integration/services/test_identity_admin_service.py test/integration/services/test_api_key_schema_migration.py test/integration/services/test_api_key_user_lifecycle.py test/integration/api/test_apikey_router.py -q',
            'docker compose exec -T -e TEST_USERNAME="$E2E_USERNAME" -e TEST_PASSWORD="$E2E_PASSWORD" api uv run --no-sync --no-dev pytest test/integration/services/test_workdir_user_workspace.py test/integration/services/test_user_skill_projection.py test/integration/api/test_skill_artifact_authorization.py -q',
            "docker compose exec -T api uv run --no-sync --no-dev pytest test/integration/services/test_project_workdir_provisioner.py -q",
        ),
        required_paths=(
            "backend/package/copiaclaw/**",
            "backend/server/**",
            "backend/test/integration/**",
            "backend/test/e2e/**",
            "backend/test/support/**",
            "docker/**",
            ".github/workflows/system-tests.yml",
        ),
    ),
    WorkflowContract(
        path=".github/workflows/real-provider-probe.yml",
        trigger="workflow_dispatch",
        commands=(
            'if [ -z "$SILICONFLOW_API_KEY" ]; then\necho "SILICONFLOW_API_KEY repository secret is required for this manual probe." >&2\nexit 1\nfi',
            "docker compose exec -T -e E2E_USERNAME -e E2E_PASSWORD api uv run --no-sync --no-dev pytest test/e2e/test_agent_async_e2e.py -q",
        ),
    ),
)


def _require_repository_path(
    root: Path,
    raw_path: object,
    label: str,
    errors: list[str],
    *,
    file_only: bool = False,
) -> Path | None:
    """校验仓库相对路径并返回解析后的路径，失败时记录错误并返回 None。

    依次拒绝非字符串或空值、绝对路径、含 ``..``、解析后逃逸仓库的符号链接、不存在的目标；
    ``file_only`` 为真时还要求目标是普通文件。每个失败原因都会追加到 ``errors``。
    """
    if not isinstance(raw_path, str) or not raw_path.strip():
        errors.append(f"{label} 必须是非空仓库相对路径")
        return None
    path = Path(raw_path)
    if path.is_absolute() or ".." in path.parts:
        errors.append(f"{label} 必须位于仓库内：{raw_path}")
        return None
    resolved = root / path
    if not resolved.resolve().is_relative_to(root.resolve()):
        errors.append(f"{label} 不得通过符号链接逃逸仓库：{raw_path}")
        return None
    if not resolved.exists():
        errors.append(f"{label} 引用不存在：{raw_path}")
        return None
    if file_only and not resolved.is_file():
        errors.append(f"{label} 必须引用文件：{raw_path}")
        return None
    return resolved


def _normalized(text: str) -> str:
    """折叠续行反斜杠与空白，生成用于命令比较的规范形式。"""
    return " ".join(text.replace("\\\n", " ").split())


def _yaml_scalar(value: str) -> str:
    """去除 YAML 标量两端空白及成对的单双引号。"""
    return value.strip().strip("'\"").strip()


def _literal_expression(value: str, expected: str) -> bool:
    """比较 YAML 标量与期望值，忽略大小写并展开 ``${{ ... }}`` 表达式外壳。"""
    normalized = _yaml_scalar(value).lower()
    if normalized.startswith("${{") and normalized.endswith("}}"):
        normalized = normalized[3:-2].strip()
    return normalized == expected


def _workflow_run_steps(text: str) -> list[dict[str, str]]:
    """提取真实 ``run`` step，以及 step/job 层的条件和吞错配置。"""

    lines = text.splitlines()
    steps: list[dict[str, str]] = []
    index = 0
    while index < len(lines):
        match = re.match(r"^(\s*)(-\s+)?run:\s*(.*?)\s*$", lines[index])
        if not match:
            index += 1
            continue

        run_index = index
        list_item = match.group(2) is not None
        indentation = len(match.group(1)) + (2 if list_item else 0)
        value = match.group(3)
        if value in {"|", "|-", "|+", ">", ">-", ">+"}:
            index += 1
            block_lines: list[str] = []
            while index < len(lines):
                line = lines[index]
                if line.strip() and len(line) - len(line.lstrip()) <= indentation:
                    break
                block_lines.append(line.strip())
                index += 1
            command = "\n".join(block_lines)
        else:
            command = _yaml_scalar(value) if value else ""
            index += 1

        step_start = run_index
        step_indent: int | None = len(match.group(1)) if list_item else None
        if not list_item:
            for candidate in range(run_index - 1, -1, -1):
                line = lines[candidate]
                if not line.strip():
                    continue
                candidate_indent = len(line) - len(line.lstrip())
                if candidate_indent < indentation and line.lstrip().startswith("- "):
                    step_start = candidate
                    step_indent = candidate_indent
                    break
                if candidate_indent < indentation and line.lstrip().endswith(":"):
                    break

        step_end = index
        if step_indent is not None:
            step_end = len(lines)
            for candidate in range(index, len(lines)):
                line = lines[candidate]
                if not line.strip():
                    continue
                candidate_indent = len(line) - len(line.lstrip())
                if candidate_indent < step_indent or (
                    candidate_indent == step_indent and line.lstrip().startswith("- ")
                ):
                    step_end = candidate
                    break

        options: dict[str, str] = {"command": command}
        for line in lines[step_start:step_end]:
            content = line.lstrip()
            effective_indentation = len(line) - len(content)
            if content.startswith("- "):
                content = content[2:]
                effective_indentation += 2
            option = (
                re.match(r"^(if|continue-on-error):\s*(.*?)\s*$", content)
                if effective_indentation == indentation
                else None
            )
            if option:
                options[option.group(1)] = option.group(2)

        jobs_index: int | None = None
        jobs_indent = 0
        for candidate in range(run_index - 1, -1, -1):
            jobs_match = re.match(r"^(\s*)jobs:\s*$", lines[candidate])
            if jobs_match:
                jobs_index = candidate
                jobs_indent = len(jobs_match.group(1))
                break
        if jobs_index is not None:
            job_indent: int | None = None
            job_start: int | None = None
            for candidate in range(jobs_index + 1, run_index):
                line = lines[candidate]
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                candidate_indent = len(line) - len(line.lstrip())
                if candidate_indent <= jobs_indent:
                    break
                if job_indent is None:
                    job_indent = candidate_indent
                if candidate_indent == job_indent and re.match(
                    r"^\s*[^:#][^:]*:\s*(?:#.*)?$", line
                ):
                    job_start = candidate
            if job_start is not None and job_indent is not None:
                property_indent = job_indent + 2
                for line in lines[job_start + 1 : run_index]:
                    option = re.match(
                        rf"^\s{{{property_indent}}}(if|continue-on-error):\s*(.*?)\s*$",
                        line,
                    )
                    if option:
                        options[f"job-{option.group(1)}"] = option.group(2)
        steps.append(options)
    return steps


def _run_step_is_blocking(step: dict[str, str]) -> bool:
    """判断已提取的 run step 是否会在失败时阻断流程。

    任一 step/job 层存在 ``if`` 条件，或 ``continue-on-error`` 未显式为 ``false`` 时返回 False。
    """
    if step.get("if") or step.get("job-if"):
        return False
    for key in ("continue-on-error", "job-continue-on-error"):
        value = step.get(key)
        if value and not _literal_expression(value, "false"):
            return False
    return True


def _command_swallows_failure(command: str) -> bool:
    """识别命令中的常见吞错写法（``|| true``、``set +e``、``exit 0`` 等）。"""
    normalized = _normalized(command)
    return bool(
        re.search(r"(?:\|\||;)\s*(?:true|:)(?:\s|$)", normalized)
        or re.search(r"(?:^|[;&])\s*set\s+\+e(?:\s|$)", normalized)
        or re.search(r"(?:^|[;&])\s*exit\s+0(?:\s|$)", normalized)
    )


def _inline_yaml_list(value: str) -> list[str] | None:
    """解析 ``[a, b]`` 形式的行内 YAML 列表；非列表形式返回 None。"""
    normalized = value.strip()
    if not (normalized.startswith("[") and normalized.endswith("]")):
        return None
    inner = normalized[1:-1].strip()
    if not inner:
        return []
    return [_yaml_scalar(item) for item in inner.split(",") if _yaml_scalar(item)]


def _workflow_pull_request_filters(
    text: str,
) -> tuple[bool, list[str] | None, list[str]]:
    """返回是否监听 PR，以及 paths / paths-ignore。"""

    lines = text.splitlines()
    on_index: int | None = None
    on_indent = 0
    on_value = ""
    for index, line in enumerate(lines):
        match = re.match(r"^(\s*)on:\s*(.*?)\s*$", line)
        if match:
            on_index = index
            on_indent = len(match.group(1))
            on_value = match.group(2)
            break
    if on_index is None:
        return False, None, []
    if on_value:
        inline_events = _inline_yaml_list(on_value)
        if inline_events is not None:
            return "pull_request" in inline_events, None, []
        return _yaml_scalar(on_value) == "pull_request", None, []

    block_end = len(lines)
    for index in range(on_index + 1, len(lines)):
        line = lines[index]
        if line.strip() and len(line) - len(line.lstrip()) <= on_indent:
            block_end = index
            break

    event_index: int | None = None
    event_indent: int | None = None
    event_value = ""
    for index in range(on_index + 1, block_end):
        match = re.match(r"^(\s*)pull_request:\s*(.*?)\s*$", lines[index])
        if match:
            event_index = index
            event_indent = len(match.group(1))
            event_value = match.group(2)
            break
    if event_index is None or event_indent is None:
        return False, None, []
    if event_value and _yaml_scalar(event_value) not in {"", "{}", "null", "~"}:
        return True, [], []

    event_end = block_end
    for index in range(event_index + 1, block_end):
        line = lines[index]
        if line.strip() and len(line) - len(line.lstrip()) <= event_indent:
            event_end = index
            break

    def read_filter(name: str) -> tuple[bool, list[str]]:
        """读取 ``pull_request`` 下的 ``paths`` 或 ``paths-ignore`` 过滤配置。

        返回 ``(是否出现, 模式列表)``，支持行内列表、单个标量和块列表三种写法。
        """
        for filter_index in range(event_index + 1, event_end):
            match = re.match(
                rf"^(\s*){re.escape(name)}:\s*(.*?)\s*$", lines[filter_index]
            )
            if not match or len(match.group(1)) <= event_indent:
                continue
            value = match.group(2)
            inline = _inline_yaml_list(value)
            if inline is not None:
                return True, inline
            if value:
                return True, [_yaml_scalar(value)]

            filter_indent = len(match.group(1))
            patterns: list[str] = []
            for item_index in range(filter_index + 1, event_end):
                line = lines[item_index]
                if not line.strip():
                    continue
                item_indent = len(line) - len(line.lstrip())
                if item_indent <= filter_indent:
                    break
                item = re.match(r"^\s*-\s*(.*?)\s*$", line)
                if item and _yaml_scalar(item.group(1)):
                    patterns.append(_yaml_scalar(item.group(1)))
            return True, patterns
        return False, []

    has_paths, paths = read_filter("paths")
    _, paths_ignore = read_filter("paths-ignore")
    return True, paths if has_paths else None, paths_ignore


def _workflow_has_trigger(text: str, trigger: str) -> bool:
    """检查 workflow 的 ``on`` 顶层是否声明指定事件。"""

    lines = text.splitlines()
    for index, line in enumerate(lines):
        match = re.match(r"^(\s*)on:\s*(.*?)\s*$", line)
        if not match:
            continue
        indentation = len(match.group(1))
        inline = _inline_yaml_list(match.group(2))
        if inline is not None:
            return trigger in inline
        if match.group(2):
            return _yaml_scalar(match.group(2)) == trigger
        for nested in lines[index + 1 :]:
            if nested.strip() and len(nested) - len(nested.lstrip()) <= indentation:
                break
            event = re.match(r"^\s*([a-zA-Z0-9_-]+):", nested)
            if event and event.group(1) == trigger:
                return True
        return False
    return False


def _validate_workflows(root: Path, errors: list[str]) -> list[dict[str, Any]]:
    """按 ``WORKFLOW_CONTRACTS`` 校验真实 workflow 文件并返回投影。

    校验每个契约命令对应可阻断的 run step 且不吞错，并检查 PR 触发、path filter
    与 required_paths（或自定义 trigger）；缺失的 workflow 只记录错误并跳过。
    """
    projection: list[dict[str, Any]] = []
    for contract in WORKFLOW_CONTRACTS:
        workflow = _require_repository_path(
            root, contract.path, "workflow", errors, file_only=True
        )
        if workflow is None:
            continue
        text = workflow.read_text(encoding="utf-8")
        steps = _workflow_run_steps(text)
        for command in contract.commands:
            if _command_swallows_failure(command):
                errors.append(
                    f"workflow contract 不得登记吞错命令：{contract.path} -> {command}"
                )
            normalized_command = _normalized(command)
            matching = [
                step
                for step in steps
                if _normalized(step["command"]) == normalized_command
            ]
            if not matching:
                swallowing = [
                    step
                    for step in steps
                    if normalized_command in _normalized(step["command"])
                    and _command_swallows_failure(step["command"])
                ]
                if swallowing:
                    errors.append(
                        f"workflow 命令不得吞掉失败：{contract.path} -> {command}"
                    )
                else:
                    errors.append(
                        f"workflow 缺少实际 run step：{contract.path} -> {command}"
                    )
            elif not any(_run_step_is_blocking(step) for step in matching):
                errors.append(
                    f"workflow 命令只存在于被跳过或吞错的 step：{contract.path} -> {command}"
                )
        paths: list[str] | None = None
        if contract.trigger == "pull_request":
            has_pr, paths, paths_ignore = _workflow_pull_request_filters(text)
            if not has_pr:
                errors.append(f"workflow 不监听 pull_request：{contract.path}")
            if contract.unfiltered_pull_request and (paths is not None or paths_ignore):
                errors.append(
                    f"全仓信任 workflow 不得使用 path filter：{contract.path}"
                )
            if paths_ignore:
                errors.append(
                    f"阻断 workflow 不得用 paths-ignore 隐藏变更：{contract.path}"
                )
            if contract.required_paths:
                actual_paths = set(paths or [])
                missing_paths = sorted(set(contract.required_paths) - actual_paths)
                if missing_paths:
                    errors.append(
                        f"workflow PR paths 缺少 owning scope：{contract.path} -> {missing_paths}"
                    )
        elif not _workflow_has_trigger(text, contract.trigger):
            errors.append(f"workflow 不监听 {contract.trigger}：{contract.path}")
        projection.append(
            {
                "path": contract.path,
                "trigger": contract.trigger,
                "pull_request_paths": paths,
                "commands": [step["command"] for step in steps],
            }
        )
    return projection


def _strip_blockquote_prefixes(
    line: str, max_depth: int | None = None
) -> tuple[str, int]:
    """移除 Markdown 引用容器前缀并返回层级。"""

    depth = 0
    while max_depth is None or depth < max_depth:
        match = MARKDOWN_BLOCKQUOTE_PREFIX.match(line)
        if match is None:
            break
        line = line[match.end() :]
        depth += 1
    return line, depth


def _list_item_content_indent(item_match: re.Match[str]) -> int:
    """返回 list item 正文起点相对于原始行的列数。"""

    return (
        len(item_match.group("indent"))
        + len(item_match.group("marker"))
        + len(item_match.group("spacing"))
    )


def _markdown_body_line(
    line: str, active_list_indent: int | None
) -> tuple[str, int, int | None]:
    """解析引用和单层列表容器中的正文起点。"""

    body, quote_depth = _strip_blockquote_prefixes(line)
    if active_list_indent is not None:
        if not body.strip():
            return "", quote_depth, active_list_indent
        leading_spaces = len(body) - len(body.lstrip(" "))
        if leading_spaces >= active_list_indent:
            stripped = body[active_list_indent:]
            nested_item = MARKDOWN_LIST_ITEM.match(stripped)
            if nested_item:
                content_indent = active_list_indent + _list_item_content_indent(
                    nested_item
                )
                return nested_item.group("content"), quote_depth, content_indent
            return stripped, quote_depth, active_list_indent
        active_list_indent = None

    item = MARKDOWN_LIST_ITEM.match(body)
    if item:
        content_indent = _list_item_content_indent(item)
        return item.group("content"), quote_depth, content_indent
    return body, quote_depth, active_list_indent


def _fence_container_line(
    line: str, quote_depth: int, list_indent: int | None
) -> str | None:
    """返回与 opening fence 相同容器中的候选 closing 行。"""

    body, current_quote_depth = _strip_blockquote_prefixes(line, quote_depth)
    if current_quote_depth < quote_depth:
        return None
    if list_indent is None:
        return body
    leading_spaces = len(body) - len(body.lstrip(" "))
    if leading_spaces < list_indent:
        return None
    return body[list_indent:]


def _visible_markdown_numbered_lines(text: str) -> list[tuple[int, str]]:
    """返回 fenced code block 之外的 Markdown 行及原始行号。"""

    visible: list[tuple[int, str]] = []
    fence_char: str | None = None
    fence_length = 0
    fence_quote_depth = 0
    fence_list_indent: int | None = None
    active_list_indent: int | None = None
    for line_number, line in enumerate(text.splitlines(), start=1):
        if fence_char is not None:
            candidate = _fence_container_line(
                line, fence_quote_depth, fence_list_indent
            )
            if candidate is None and line.strip():
                fence_char = None
                fence_length = 0
                fence_quote_depth = 0
                fence_list_indent = None
            else:
                closing = candidate is not None and re.fullmatch(
                    rf" {{0,3}}{re.escape(fence_char)}{{{fence_length},}}[ \t]*",
                    candidate,
                )
                if closing:
                    fence_char = None
                    fence_length = 0
                    fence_quote_depth = 0
                    fence_list_indent = None
                continue

        body, quote_depth, active_list_indent = _markdown_body_line(
            line, active_list_indent
        )
        opening = MARKDOWN_FENCE_OPEN.match(body)
        if opening:
            fence = opening.group("fence")
            info = opening.group("info")
            if fence.startswith("~") or "`" not in info:
                fence_char = fence[0]
                fence_length = len(fence)
                fence_quote_depth = quote_depth
                fence_list_indent = active_list_indent
                continue
        visible.append((line_number, line))
    return visible


def _visible_markdown_lines(text: str) -> list[str]:
    """返回 fenced code block 之外的 Markdown 原始行（不含行号）。"""
    return [line for _, line in _visible_markdown_numbered_lines(text)]


def _attribute_root_name(node: ast.expr) -> str | None:
    """沿属性链向下找到根 ``Name`` 标识符，根不是名称时返回 None。"""
    while isinstance(node, ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _validate_agents_files(root: Path, errors: list[str]) -> list[dict[str, Any]]:
    """检查分层 AGENTS 指令的链接、单一 H1 与字符预算。"""

    projection: list[dict[str, Any]] = []
    docs_root = (root / "docs").resolve()
    for relative, budget in AGENTS_FILE_BUDGETS.items():
        path = root / relative
        if not path.is_file():
            errors.append(f"缺少 AGENTS 指令文件：{relative}")
            continue
        text = path.read_text(encoding="utf-8")
        visible = _visible_markdown_lines(text)
        if sum(1 for line in visible if line.startswith("# ")) != 1:
            errors.append(f"AGENTS 指令必须有且只有一个 H1：{relative}")
        for line in visible:
            for link in AGENTS_LINK_PATTERN.findall(line):
                target = link.split("#", 1)[0]
                if not target or target.startswith(EXTERNAL_LINK_PREFIXES):
                    continue
                resolved_target = (path.parent / target).resolve()
                if resolved_target == docs_root or docs_root in resolved_target.parents:
                    continue
                if not resolved_target.exists():
                    errors.append(f"AGENTS 指令引用失效：{relative} -> {link}")
        if len(text) > budget:
            errors.append(f"AGENTS 指令超出字符预算：{relative} {len(text)} > {budget}")
        projection.append({"path": relative, "chars": len(text), "budget": budget})
    return projection


def _validate_router_boundaries(root: Path, errors: list[str]) -> int:
    """检查 router 不持有 SQLAlchemy query builder 或直接执行持久化操作。

    仅允许从 ``sqlalchemy.ext.asyncio`` 导入 ``AsyncSession``；对
    ``db``/``session``/``connection``/``database`` 接收者的查询或写入方法调用报错。
    返回扫描的 Python 文件数；无法解析的文件记错后跳过。
    """
    routers_root = root / "backend/server/routers"
    checked = 0
    for path in sorted(routers_root.rglob("*.py")):
        checked += 1
        relative = path.relative_to(root)
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(relative))
        except SyntaxError as exc:
            errors.append(f"router 无法解析：{relative}:{exc.lineno} {exc.msg}")
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                modules = (
                    [alias.name for alias in node.names]
                    if isinstance(node, ast.Import)
                    else [node.module or ""]
                )
                if not any(
                    module == "sqlalchemy" or module.startswith("sqlalchemy.")
                    for module in modules
                ):
                    continue
                allowed_async_session = (
                    isinstance(node, ast.ImportFrom)
                    and node.module == "sqlalchemy.ext.asyncio"
                    and {alias.name for alias in node.names} <= {"AsyncSession"}
                )
                if not allowed_async_session:
                    errors.append(
                        f"router 不得拥有 SQLAlchemy query builder：{relative}:{node.lineno}"
                    )
            if not isinstance(node, ast.Call) or not isinstance(
                node.func, ast.Attribute
            ):
                continue
            receiver = _attribute_root_name(node.func.value)
            if receiver in ROUTER_DB_RECEIVERS and node.func.attr in ROUTER_DB_METHODS:
                errors.append(
                    f"router 不得直接执行持久化操作：{relative}:{node.lineno} -> {receiver}.{node.func.attr}"
                )
    return checked


def _validate_web_api_boundary(root: Path, errors: list[str]) -> int:
    """检查 ``web/src/apis`` 之外的 JS/TS/Vue 源码不直接出现 ``/api`` 路径字面量。

    返回实际检查的源文件数。
    """
    source_root = root / "web/src"
    checked = 0
    for path in sorted(source_root.rglob("*")):
        if not path.is_file() or path.suffix not in {".js", ".ts", ".vue"}:
            continue
        if (source_root / "apis") in path.parents:
            continue
        checked += 1
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if DIRECT_WEB_API_LITERAL.search(line):
                errors.append(
                    f"web/src/apis 外不得拥有 /api 路径：{path.relative_to(root)}:{line_number}"
                )
    return checked


def _validate_workspace_host_path_boundary(root: Path, errors: list[str]) -> int:
    """普通 use-case 与 repository 不得取得 UserWorkspace 宿主路径。"""

    checked = 0
    for source_root in (
        root / "backend/package/copiaclaw/services",
        root / "backend/package/copiaclaw/repositories",
    ):
        for path in sorted(source_root.rglob("*.py")):
            checked += 1
            relative = path.relative_to(root)
            source = path.read_text(encoding="utf-8")
            try:
                tree = ast.parse(source, filename=str(relative))
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                forbidden: set[str] = set()
                if (
                    isinstance(node, ast.ImportFrom)
                    and node.module == "copiaclaw.workspace.paths"
                ):
                    forbidden.update(
                        WORKSPACE_HOST_PATH_EXPORTS.intersection(
                            alias.name for alias in node.names
                        )
                    )
                elif isinstance(node, ast.ImportFrom) and node.module == "copiaclaw.config":
                    if any(alias.name == "get_user_data_dir" for alias in node.names):
                        forbidden.add("get_user_data_dir")
                elif (
                    isinstance(node, ast.ImportFrom) and node.module == "copiaclaw.workspace"
                ):
                    if any(alias.name == "paths" for alias in node.names):
                        forbidden.add("paths module")
                elif isinstance(node, ast.Import):
                    imported = {alias.name for alias in node.names}
                    if "copiaclaw.workspace.paths" in imported:
                        forbidden.add("paths module")
                    if "copiaclaw.config" in imported:
                        forbidden.add("config module")
                if forbidden:
                    errors.append(
                        "普通 Service/Repository 不得取得 UserWorkspace 宿主 Path："
                        f"{relative}:{node.lineno} -> {', '.join(sorted(forbidden))}"
                    )
            if "COPIACLAW_USER_DATA_DIR" in source:
                errors.append(
                    "普通 Service/Repository 不得读取 UserWorkspace 宿主根环境变量："
                    f"{relative}"
                )
    return checked


def verify(root: Path) -> tuple[list[str], dict[str, Any]]:
    """验证 Owner-local 契约，并返回按需派生的审计投影。"""

    resolved_root = root.resolve()
    errors: list[str] = []
    workflows = _validate_workflows(resolved_root, errors)
    agents_files = _validate_agents_files(resolved_root, errors)
    router_files = _validate_router_boundaries(resolved_root, errors)
    web_files = _validate_web_api_boundary(resolved_root, errors)
    workspace_boundary_files = _validate_workspace_host_path_boundary(
        resolved_root, errors
    )
    projection = {
        "derived": True,
        "authority": "owner-local code, tests and workflows",
        "workflows": workflows,
        "agents_files": agents_files,
        "boundaries": {
            "router_files_checked": router_files,
            "web_source_files_checked": web_files,
            "workspace_boundary_files_checked": workspace_boundary_files,
        },
    }
    return errors, projection


def main() -> int:
    """命令行入口：运行工程契约校验，按需打印 JSON 审计视图并返回退出码。

    ``--report`` 时输出派生投影；存在错误时输出到 stderr 并返回 1，否则返回 0。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report",
        action="store_true",
        help="打印从当前 Owner 派生的临时 JSON 审计视图",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    errors, projection = verify(root)
    if args.report:
        print(json.dumps(projection, ensure_ascii=False, indent=2))
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        print(f"工程信任检查失败：{len(errors)} 个问题", file=sys.stderr)
        return 1
    if not args.report:
        print(
            "工程信任检查通过："
            f"{len(projection['workflows'])} workflows / "
            f"{len(projection['agents_files'])} agents files / "
            f"{projection['boundaries']['router_files_checked']} routers / "
            f"{projection['boundaries']['web_source_files_checked']} web sources"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
