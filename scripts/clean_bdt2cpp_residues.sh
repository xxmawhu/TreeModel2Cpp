#!/usr/bin/env bash
# clean_bdt2cpp_residues.sh — 清理系统中历史 bdt2cpp 导入包、命令入口与公共文档残留。
#
# 设计背景：2026-12-24 用户要求仓库与系统彻底清理 bdt2cpp；发布包与导入包统一为
#   treemodel2cpp。本脚本零参数、幂等执行，不依赖环境变量；删除名称含 bdt2cpp 的
#   安装产物（含隐藏 legacy 目录与 editable 安装辅助文件）及旧公共文档目录，并核验。
# 退出码：0 = 无残留；1 = 存在当前用户无权限删除或复检未通过的残留。
set -euo pipefail

TARGET_ROOTS=("/opt/lib/site-packages")
PUBLIC_DOC_ROOTS=(
    "/data/alpha/share/llm-docs"
    "/data/hf/share/llm-docs"
    "/mnt/beegfs_data/usr/maxx/.local/share/llm-docs"
)
NEEDLE="bdt2cpp"

removed_count=0
failed_count=0

remove_entry() {
    local path="$1"
    [[ -e "$path" || -L "$path" ]] || return 0
    if [[ -d "$path" && ! -L "$path" ]]; then
        rm -rf "$path" 2>/dev/null || true
    else
        rm -f "$path" 2>/dev/null || true
    fi
    if [[ -e "$path" || -L "$path" ]]; then
        printf '❌ 无法删除（权限或只读文件系统）：%s\n' "$path" >&2
        failed_count=$((failed_count + 1))
    else
        printf '✅ 已删除：%s\n' "$path"
        removed_count=$((removed_count + 1))
    fi
}

clean_dist_info() {
    local dist_info="$1"
    local marker
    for marker in top_level.txt entry_points.txt METADATA; do
        if [[ -f "$dist_info/$marker" ]] && rg -qF "$NEEDLE" "$dist_info/$marker"; then
            remove_entry "$dist_info"
            return 0
        fi
    done
}

clean_install_root() {
    local root="$1"
    local entry
    local dist_info
    [[ -d "$root" ]] || return 0

    for entry in "$root"/*"$NEEDLE"* "$root"/bin/*"$NEEDLE"*; do
        remove_entry "$entry"
    done
    for dist_info in "$root"/treemodel2cpp-*.dist-info; do
        [[ -d "$dist_info" ]] || continue
        clean_dist_info "$dist_info"
    done
}

clean_public_docs() {
    local doc_root="$1"
    local hit
    [[ -d "$doc_root" ]] || return 0
    remove_entry "$doc_root/$NEEDLE"
    for hit in "$doc_root/$NEEDLE".*; do
        remove_entry "$hit"
    done
    while IFS= read -r hit; do
        printf '❌ 公共文档仍含旧导入示例：%s\n' "$hit" >&2
        failed_count=$((failed_count + 1))
    done < <(rg -l --no-messages --glob '*.md' --glob '*.py' --glob '*.txt' \
        -e '(^|[[:space:]])(import|from)[[:space:]]+bdt2cpp([[:space:].]|$)' "$doc_root" || true)
}

verify_install_root() {
    local root="$1"
    local leftover
    local dist_info
    [[ -d "$root" ]] || return 0

    for leftover in "$root"/*"$NEEDLE"* "$root"/bin/*"$NEEDLE"*; do
        [[ -e "$leftover" || -L "$leftover" ]] || continue
        printf '❌ 复检发现安装残留：%s\n' "$leftover" >&2
        failed_count=$((failed_count + 1))
    done
    for dist_info in "$root"/treemodel2cpp-*.dist-info; do
        [[ -d "$dist_info" ]] || continue
        if rg -qF "$NEEDLE" \
            "$dist_info/top_level.txt" \
            "$dist_info/entry_points.txt" \
            "$dist_info/METADATA" 2>/dev/null; then
            printf '❌ 复检发现发布元数据残留：%s\n' "$dist_info" >&2
            failed_count=$((failed_count + 1))
        fi
    done
}

main() {
    local root
    local local_root

    shopt -s nullglob globstar dotglob
    for root in "${TARGET_ROOTS[@]}"; do
        clean_install_root "$root"
    done
    for local_root in "$HOME"/.local/lib/python*/site-packages; do
        clean_install_root "$local_root"
    done
    for root in "${PUBLIC_DOC_ROOTS[@]}"; do
        clean_public_docs "$root"
    done
    for root in "${TARGET_ROOTS[@]}"; do
        verify_install_root "$root"
    done
    for local_root in "$HOME"/.local/lib/python*/site-packages; do
        verify_install_root "$local_root"
    done
    shopt -u nullglob globstar dotglob

    printf 'bdt2cpp 残留清理完成：已删除 %d 项，失败 %d 项\n' "$removed_count" "$failed_count"
    if [[ "$failed_count" -gt 0 ]]; then
        exit 1
    fi
}

main "$@"
