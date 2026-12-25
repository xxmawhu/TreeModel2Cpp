#!/usr/bin/env bash
# commit-hook.sh — 提交前检查（lint + 单元测试），由 pre-commit 的 pre-commit stage 调用。
#
# 设计背景（全局规则「pre-commit 配置强制规则」）：commit 阶段做静态检查与 Python 单测；
#   hook 由 pre-commit 框架管理（禁止手写 .git/hooks/*）。
#   `.pre-commit-config.yaml` 的 local hook `commit-gate` 以 `stages: [pre-commit]` +
#   `pass_filenames: false` + `always_run: true` 调用本脚本，因此不接受文件参数。
#   首行调用 scripts/setup-pre-commit.sh，保证 hook 注册状态与本脚本同源（失败仅记录）。
#
# 两阶段职责：
#   ① lint——ruff check / ruff format --check、mypy、shellcheck / shfmt（scripts/ 全部）。
#   ② 单元测试——pytest tests/，产物落项目内 tests/.tmp-pytest（pytest 配置）。
#   禁止在本 hook 内做安装发布。
#
# 日志：./log/commit-hook.YYYYMMDD.log，格式 `[时间] [LEVEL] [stage:<阶段>] 消息`；
#   屏幕只输出 ✅/❌ 状态行。
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
cd "$REPO_ROOT" || exit 1

if [[ -n "${HOME:-}" ]]; then
    export PATH="$HOME/.local/bin:/opt/miniconda3/bin:${PATH:-/usr/local/bin:/usr/bin:/bin}"
else
    export PATH="/opt/miniconda3/bin:${PATH:-/usr/local/bin:/usr/bin:/bin}"
fi

PYTHON="/opt/miniconda3/bin/python3"
LOG_FILE="$REPO_ROOT/log/commit-hook.$(date +%Y%m%d).log"
mkdir -p "$REPO_ROOT/log"

log() {
    local level="$1" stage="$2" msg="$3"
    printf '[%s] [%s] [stage:%s] %s\n' \
        "$(date '+%Y-%m-%d %H:%M:%S')" "$level" "$stage" "$msg" >>"$LOG_FILE"
}

# hook 注册幂等补齐（非零退出仅记录，不阻断业务检查）
if ! bash "$REPO_ROOT/scripts/setup-pre-commit.sh" >>"$LOG_FILE" 2>&1; then
    # [log-review] warning 降级自 error：
    #   ① 预期内场景：hook 注册状态可能陈旧（首次 clone 或 pre-commit 环境缺失）；
    #   ② 降级理由：本次 lint/单测结论不依赖注册状态，检查照常执行，不构成故障；
    #   ③ 触发条件与影响：仅 setup 返回非零时触发，影响限于后续 commit 可能不触发本 gate。
    log WARN start "setup-pre-commit.sh returned non-zero because hook registration may be stale; lint stage still runs"
fi

lint_stage() {
    local failed=0 file
    local -a sh_files=()

    while IFS= read -r file; do
        sh_files+=("$file")
    done < <(rg --files "$REPO_ROOT/scripts" -g '*.sh' | sort)

    if ! "$PYTHON" -m ruff check . >>"$LOG_FILE" 2>&1; then
        log ERROR lint "ruff check failed"
        failed=1
    fi
    if ! "$PYTHON" -m ruff format . --check >>"$LOG_FILE" 2>&1; then
        log ERROR lint "ruff format --check failed"
        failed=1
    fi
    if ! "$PYTHON" -m mypy --ignore-missing-imports treemodel2cpp >>"$LOG_FILE" 2>&1; then
        log ERROR lint "mypy failed"
        failed=1
    fi
    if ! "$PYTHON" "$REPO_ROOT/scripts/check_release_consistency.py" >>"$LOG_FILE" 2>&1; then
        log ERROR lint "release consistency check failed"
        failed=1
    fi
    if [[ ${#sh_files[@]} -gt 0 ]]; then
        if ! /opt/miniconda3/bin/shellcheck --severity=warning "${sh_files[@]}" >>"$LOG_FILE" 2>&1; then
            log ERROR lint "shellcheck failed: ${sh_files[*]}"
            failed=1
        fi
        if ! /usr/bin/shfmt -i 4 -d "${sh_files[@]}" >>"$LOG_FILE" 2>&1; then
            log ERROR lint "shfmt diff: ${sh_files[*]}"
            failed=1
        fi
    fi

    return "$failed"
}

test_stage() {
    local rc=0
    "$PYTHON" -m pytest tests/ -q >>"$LOG_FILE" 2>&1 || rc=$?
    if [[ "$rc" -eq 0 ]]; then
        log INFO test "pytest tests/ OK"
    else
        log ERROR test "pytest tests/ failed rc=$rc"
    fi
    return "$rc"
}

main() {
    local log_name lint_rc=0 test_rc=0
    log_name="$(basename "$LOG_FILE")"

    if [[ $# -ne 0 ]]; then
        log INFO start "ignored unexpected args because pass_filenames=false: $*"
    fi
    log INFO start "commit gate started"

    lint_stage || lint_rc=$?
    test_stage || test_rc=$?

    if [[ "$lint_rc" -eq 0 && "$test_rc" -eq 0 ]]; then
        echo "✅ commit-hook（lint + 单测通过）"
        return 0
    fi
    echo "❌ commit-hook（lint=$lint_rc test=$test_rc，详见 log/$log_name）" >&2
    return 1
}

main "$@"
