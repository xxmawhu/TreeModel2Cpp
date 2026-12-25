#!/usr/bin/env bash
# post-commit-hook.sh — git commit 后构建 sdist+wheel、发布到 /opt/lib/site-packages 并尝试 CLI 上传 PyPI。
#
# 设计背景：本项目为 dev+release，平台共享运行环境通过 /opt/lib/site-packages
#   使用发布包 treemodel2cpp；发布链由 pre-commit 框架的 post-commit stage 触发，
#   仅发布本项目自身产物，不安装任何第三方包，不注册 systemd 服务。
#   PyPI 上传走 scripts/release.py publish（版本已存在跳过；缺凭证记 BLOCKED 跳过）。
# 零参数 / 零环境变量：仓库根由脚本位置推导，命令与发布目录全部写死默认值。
# 日志：./log/post-commit-hook.YYYYMMDD.log，一级日志目录、按天追加；屏幕只输出 ✅/❌ 状态行。
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
cd "$REPO_ROOT" || exit 1

if [[ -n "${HOME:-}" ]]; then
    export PATH="$HOME/.local/bin:/opt/miniconda3/bin:${PATH:-/usr/local/bin:/usr/bin:/bin}"
else
    export PATH="/opt/miniconda3/bin:${PATH:-/usr/local/bin:/usr/bin:/bin}"
fi

PYTHON="/opt/miniconda3/bin/python3"
TARGET_DIR="/opt/lib/site-packages"
DIST_DIR="$REPO_ROOT/.var/dist"
LOG_FILE="$REPO_ROOT/log/post-commit-hook.$(date +%Y%m%d).log"
mkdir -p "$REPO_ROOT/log" "$DIST_DIR"

log() {
    local level="$1" stage="$2" msg="$3"
    printf '[%s] [%s] [stage:%s] %s\n' \
        "$(date '+%Y-%m-%d %H:%M:%S')" "$level" "$stage" "$msg" >>"$LOG_FILE"
}

main() {
    local log_name wheels
    log_name="$(basename "$LOG_FILE")"
    log INFO start "post-commit release started"

    if [[ ! -w "$TARGET_DIR" ]]; then
        log ERROR permission "target directory not writable: $TARGET_DIR"
        echo "❌ post-commit-hook（发布目录不可写，详见 log/$log_name）" >&2
        return 1
    fi

    # 构建 sdist+wheel、校验归档与 twine check（脚本内部清理旧产物与 build/）。
    if ! "$PYTHON" "$REPO_ROOT/scripts/release.py" build >>"$LOG_FILE" 2>&1; then
        log ERROR build "release build/validation failed"
        echo "❌ post-commit-hook（构建失败，详见 log/$log_name）" >&2
        return 1
    fi

    shopt -s nullglob
    wheels=("$DIST_DIR"/treemodel2cpp-*.whl)
    if [[ ${#wheels[@]} -ne 1 ]]; then
        log ERROR build "expected exactly 1 wheel, found ${#wheels[@]}"
        echo "❌ post-commit-hook（wheel 数量异常，详见 log/$log_name）" >&2
        return 1
    fi

    if ! "$PYTHON" -m pip install --no-deps --upgrade --force-reinstall --target="$TARGET_DIR" "${wheels[0]}" >>"$LOG_FILE" 2>&1; then
        log ERROR install "pip install --target=$TARGET_DIR failed"
        echo "❌ post-commit-hook（安装失败，详见 log/$log_name）" >&2
        return 1
    fi

    log INFO install "published ${wheels[0]} -> $TARGET_DIR: ok"

    # CLI 自动上传 PyPI：版本已存在则跳过；缺凭证记 BLOCKED 跳过，不阻断本地发布。
    if ! "$PYTHON" "$REPO_ROOT/scripts/release.py" publish --allow-missing-credentials >>"$LOG_FILE" 2>&1; then
        log ERROR publish "PyPI publish failed"
        echo "❌ post-commit-hook（PyPI 发布失败，详见 log/$log_name）" >&2
        return 1
    fi

    log INFO publish "PyPI publish step completed (or skipped when blocked)"
    echo "✅ post-commit-hook"
    return 0
}

main "$@"
