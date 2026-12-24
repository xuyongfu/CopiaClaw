# Backend 约定

本目录承载 FastAPI 适配层、业务服务、repositories、Agent runtime 与持久化实现。先阅读根 [AGENTS.md](../AGENTS.md) 和 [ARCHITECTURE.md](../ARCHITECTURE.md)。

## 边界与所有权

- HTTP 路由负责协议适配与认证依赖；新增跨 repository 用例归属 `package/copiaclaw/services`，持久化查询归属 `package/copiaclaw/repositories`。当前部分 router 仍直接访问 repository 与提交事务，新增代码不得继续扩大这种实现。
- PostgreSQL 是 Request、Run、Message、权限和业务终态的 Owner；Redis/ARQ 是投递与短期事件平面。
- 写入事实、提交事务、发布队列/事件的顺序必须显式；通知不能早于 owning transaction 的 commit point。
- 跨 repository 用例只有一个事务 Owner；需要经 HTTP 返回的一次性 secret 必须可由幂等请求安全重放，不能先不可逆消费再祈望响应送达。凭据撤销必须保留足以阻止同一幂等请求复活 secret 的 tombstone。
- 不可信输入只在 parser、配置、HTTP、模型/tool JSON、持久化、worker、process、wire 和用户路径等真实信任边界校验；授权与隔离在产生副作用的 executor/repository fail-closed；已由 Python 类型和同进程调用保证的内部值不重复 hostile validation。
- 核心启动依赖失败要阻止 readiness；可选启动组件降级要在 `startup_components` 记录组件名、`required` 与失败类型码，并由 `/api/system/ready` 暴露 `degraded`，不把未就绪伪装为成功。
- AgentRun 的状态转换、lease、输出和终态投影由 repository/service 统一维护，调用方不得直接拼装并行真相。

## 实现

- Python 使用 3.12–3.13 语法（`>=3.12,<3.14`，后端镜像固定 3.13）；保持主流程线性，优先早返回和清晰主路径，避免细碎 helper、静默 fallback、一次性抽象、不必要的嵌套和多层调用链。
- 遵循向下规则：公开、高层方法在上，实现细节逐层下沉；拆函数只用于明确复用、隔离副作用或实质降低认知负担。
- 常量和具名值放在最小合理作用域：跨函数复用、协议标识或配置约束用模块级常量；仅服务单个函数的局部规则留在函数内。
- 命名表达业务意图；新增代码不导入其他模块下划线开头的私有标识，确有共享需求时改为公开命名。
- 删除本次修改产生的未使用 import、变量、函数和分支；不清理修改前已存在的无关死代码，发现坏味道只说明不擅自处理。
- 小型状态、进度或摘要需求直接读取来源并返回最小结果，不重建事件流或调试视图。
- 新增函数/类使用简洁中文 docstring；不同语义的代码段之间留空行保持可读。异常只在当前层能增加稳定语义、执行清理或决定策略时捕获。
- Schema 仅由 Compose 的 `storage-migrator` 在 advisory lock 内初始化当前版本并写入 business/knowledge 域版本，DDL 幂等；API 与 worker 不建表或执行收敛 DDL，并在域版本缺失或不等于当前版本时拒绝启动；初始化与版本门禁须有真实 PostgreSQL 测试，破坏性变更须明确数据影响与重建/新环境方案。

## 验证

```bash
docker compose exec api uv run --no-sync --no-dev pytest test/unit -m "not slow"
docker compose exec api uv run --no-sync --no-dev pytest test/integration
docker compose exec api uv run --no-sync --no-dev pytest test/e2e -m e2e
docker compose exec api uv run ruff check package
docker compose exec api uv run ruff check --select I package
docker compose exec api uv run ruff format package --check
```

integration/e2e 需初始化管理员、设置 `TEST_USERNAME`/`TEST_PASSWORD` 或 `E2E_USERNAME`/`E2E_PASSWORD`，并启动 worker 与 replay server；缺凭据时 skip，缺运行中依赖时失败或超时；CI 按风险精选文件并带 `-e` 凭据执行（见 `system-tests.yml`）。ruff 在 dev 组，CI 用锁定版 `ruff==0.16.4`（见 `ruff.yml`）。并发、事务、锁、lease、schema 与 PostgreSQL 语义须在真实 PostgreSQL 验证；API 行为由真实 HTTP integration 证明；关键 Run/worker/文件副作用由 E2E 证明。
