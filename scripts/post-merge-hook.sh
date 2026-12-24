#!/usr/bin/env bash
# post-merge-hook.sh — git pull/merge 后同步安装本项目（editable）。
#
# 设计背景（全局规则「pre-commit 配置强制规则」）：post-merge 必须通过 pre-commit
#   框架管理（`.pre-commit-config.yaml` stages: [post-merge] + always_run: true）。
#   日志：./log/post-merge-hook.YYYYMMDD.log，一级日志目录、按天追加。
#   零参数 / 零环境变量：项目根由脚本位置推导，命令全部绝对路径。
#   仅安装本项目自身（pip install -e .），禁止安装任何第三方包。
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
cd "$REPO_ROOT" || exit 1

if [[ -n "${HOME:-}" ]]; then
    export PATH="$HOME/.local/bin:/opt/miniconda3/bin:${PATH:-/usr/local/bin:/usr/bin:/bin}"
else
    export PATH="/opt/miniconda3/bin:${PATH:-/usr/local/bin:/usr/bin:/bin}"
fi

PYTHON="/opt/miniconda3/bin/python3"
LOG_FILE="$REPO_ROOT/log/post-merge-hook.$(date +%Y%m%d).log"
mkdir -p "$REPO_ROOT/log"

log() {
    local level="$1" stage="$2" msg="$3"
    printf '[%s] [%s] [stage:%s] %s\n' \
        "$(date '+%Y-%m-%d %H:%M:%S')" "$level" "$stage" "$msg" >>"$LOG_FILE"
}

main() {
    log INFO start "post-merge hook started"
    if "$PYTHON" -m pip install -e . --quiet --no-deps >"$LOG_FILE" 2>&1; then
        log INFO install "pip install -e . --no-deps: ok"
        echo "✅ post-merge-hook"
    else
        log ERROR install "pip install -e . --no-deps failed"
        echo "❌ post-merge-hook（详见 log/$(basename "$LOG_FILE")）" >&2
        return 1
    fi
    return 0
}

main "$@"
