# 决策记录

## 2026-12-23 移除一次性旧存储迁移

### 问题

项目当前只有唯一发布版本，不存在 v071/v072 旧布局数据，也不需要支持旧版本 Schema 或旧存储布局原位升级。`backend/package/copiaclaw/storage_migrations/` 及其关联的 quiescence proof、`scripts/migrate-storage.sh`、`legacy-saves` 挂载和历史 Schema 修复 SQL 增加了启动链路复杂度、root 迁移面与测试维护成本。

### 当前决定

- 删除 `storage_migrations` 包与旧迁移脚本，入口收敛为 `copiaclaw.storage_bootstrap`。
- `storage-migrator` 服务继续作为唯一数据库 Schema 初始化 Owner：空库创建当前 business/knowledge Schema、LangGraph checkpoint 表与 Schema 版本记录；当前版本重复启动跳过 DDL；旧版本、未知版本或存在应用表但缺少版本表的未版本化库全部 fail-closed。
- 保留 root 运行根目录初始化：只创建/修正 `user-data`、`skill-sources`、`skill-projections` 根目录为 `1000:1000` / `0700`，不递归遍历业务文件、不写迁移 marker；Sandbox K8s 持久挂载同样只初始化目标目录本身，不递归改写已有文件。
- 根目录初始化必须在 Schema 版本校验通过之后、advisory lock 内执行；拒绝旧库时不得产生文件系统副作用。
- 删除旧版本数据清理、历史 Schema 升级分支、quiescence proof、旧契约脚本及相关测试；保留 `copiaclaw_schema_migrations` 版本表和运行时 `require_current_schema()` 门禁，供未来明确版本演进使用。

### 替代项

- 保留通用迁移框架：仅为四个一次性步骤引入更高抽象，不符合当前最小实现约束。
- 仅在测试中 mock 旧迁移：生产依赖和死代码仍存在，无法消除历史存储与保守 DDL 的维护成本。
- 完全删除 `storage-migrator` 服务：会破坏“只有单一进程修改数据库 Schema”的架构不变量与启动顺序门禁。

### 后果

- 旧数据库 Schema 或旧布局数据不再自动升级，相关环境必须重新初始化。
- 全新部署与当前版本重启路径更短；API/worker 仍保持非 root 身份，根目录初始化是唯一 root 写权限入口。
- 未来若需要 Schema 演进，必须显式新增当前版本的初始化/升级路径并更新版本常量，不能再依赖旧数据修复语句。

### 验证

- 真实 PostgreSQL Schema parity：移除旧 DDL 前后 fresh schema 的 41 张表、517 列、201 个索引、119 个约束与 31 个序列完全一致；重复启动幂等。
- 后端 unit、真实 PostgreSQL integration、Compose 边界测试与全新部署 ready/health 检查。
