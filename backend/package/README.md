# copiaclaw

CopiaClaw 核心后端 Python 包。

该目录用于将 `copiaclaw` 作为本地可构建、可安装的 Python package 提供给 `backend` 项目使用。

- 包元数据见 `pyproject.toml`：包名 `copiaclaw`、版本 `1.0.0`、Python `>=3.12,<3.14`，使用 `setuptools>=80` + `wheel` 构建。
- `../pyproject.toml` 通过 `[tool.uv.sources]` 将 `copiaclaw` 以 editable path 指向 `package`；`../uv.lock` 与 `../../docker/api.Dockerfile` 也按该路径解析和安装。
- `MANIFEST.in` 显式声明随包分发的资源：`config/static` 模板、内置 Skill 的 `SKILL.md` 及 `mysql-reporter/scripts/*.py`；配合 `include-package-data = true`，这些资源会进入 sdist 与 wheel。
