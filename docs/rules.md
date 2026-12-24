# treemodel2cpp 项目规则（本地定制）

> 规则唯一来源为全局规则文件；本文件只写项目定制部分。项目根禁止任何形态的 AGENTS.md。
> 项目路径（规范展示值）：`/ai/system-common-library/treemodel2cpp`。

## 项目职责与边界

- 项目角色：**dev+release**（Python 包开发与 PyPI 发布）。发布目标为 PyPI 分发名 `treemodel2cpp`，不写入 `/opt/`。
- 项目级别：`base_lib=true`（Python 基础库，供其他项目调用），其余维度为 false。
- 功能：接手旧项目 `tree-model-deploy`，将 LightGBM / XGBoost / CatBoost 树模型转换为 C/C++ 头文件与独立 `.so`；
  提供 Python API 与命令行工具，发布到 PyPI，并维护 Notion 文档。
- 旧项目路径 `/mnt/beegfs_data/usr/maxx/bdt2cpp/tree-model-deploy/` 只读参考，不修改。
- 兼容包名：发布名 `treemodel2cpp`，主导入包 `bdt2cpp`；同时提供 `treemodel2cpp` 顶层别名包。

## 适用 skill

- `project-setup` / `configure-memory` / `store-memory`：初始化与记忆持久化
- `write-py-code` / `py-code-review`：Python 编码前检查与修改后审查
- `bash-code-review`：Shell 脚本审查
- `log-error-review`：日志级别与轮换审查
- `check-py-dev-project`：Python dev 项目合规检查
- `git-tidy`：git 整理、清理与推送
- `sync-notion` 与 `note-*` 系列：Notion 文档维护与审查
- `no-heuristic-fix` / `xsearch`：禁止启发式兜底与检索入口

## 目录与运行约定

- 运行时目录只允许位于项目根：`issues/`、`plan/`、`log/`、`end_task/`、`tmp-issues/`、`.var/`、`notion-docs/`、`data/`。
- 源码包：`bdt2cpp/`（实现）；`treemodel2cpp/`（别名导出）。命令行入口：`model2so.py`。
- 测试：`pytest tests/`；pytest 临时目录固定为 `tests/.tmp-pytest/`。
- 日志：loguru 输出 `./log/` 一级目录，按小时轮换，文件名含 `YYYYMMDDTHH`。
- git hook 由 pre-commit 框架管理：`scripts/setup-pre-commit.sh`、`scripts/commit-hook.sh`、`scripts/post-merge-hook.sh`。
- Notion 页面配置见 `memory/root.md` 的 `## Notion 文档` 章节。
