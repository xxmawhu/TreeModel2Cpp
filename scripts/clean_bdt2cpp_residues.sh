#!/usr/bin/env bash
# clean_bdt2cpp_residues.sh — 清理系统中历史 bdt2cpp 导入包、命令入口与文档残留。
#
# 设计背景：2026-12-24 用户要求仓库与系统彻底清理 bdt2cpp；发布包与导入包统一为
#   treemodel2cpp。本脚本零参数、幂等执行，不依赖环境变量；只删除明确属于旧导入
#   名的安装产物与公共文档目录，不修改其他项目的业务文档内容。
# 退出码：0 = 无残留；1 = 存在当前用户无权限删除或复检未通过的残留。
set -euo pipefail

TARGET_ROOTS=(
    "/opt/lib/site-packages"
)
PUBLIC_DOC_ROOTS=(
    "/data/alpha/share/llm-docs"
    "/data/hf/share/llm-docs"
    "/mnt/beegfs_data/usr/maxx/.local/share/llm-docs"
)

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
    local needle="bdt2cpp"
    if find "$dist_info" -maxdepth 1 -type f \( -name RECORD -o -name top_level.txt -o -name entry_points.txt -o -name METADATA \) \
        -exec grep -qF "$needle" {} + 2>/dev/null; then
        remove_entry "$dist_info"
    fi
}

shopt -s nullglob globstar
for root in "${TARGET_ROOTS[@]}"; do
    [[ -d "$root" ]] || continue
    remove_entry "$root/bdt2cpp"
    remove_entry "$root/bin/bdt2cpp"
    for dist_info in "$root"/bdt2cpp-*.dist-info; do
        remove_entry "$dist_info"
    done
    for legacy in "$root"/.bdt2cpp.legacy-*; do
        remove_entry "$legacy"
    done
    for dist_info in "$root"/treemodel2cpp-*.dist-info; do
        [[ -d "$dist_info" ]] || continue
        clean_dist_info "$dist_info"
    done
done

for root in "$HOME"/.local/lib/python*/site-packages; do
    [[ -d "$root" ]] || continue
    remove_entry "$root/bdt2cpp"
    for dist_info in "$root"/bdt2cpp-*.dist-info; do
        remove_entry "$dist_info"
    done
done

for doc_root in "${PUBLIC_DOC_ROOTS[@]}"; do
    [[ -d "$doc_root" ]] || continue
    remove_entry "$doc_root/bdt2cpp"
    remove_entry "$doc_root/treemodel2cpp"
    for doc_file in "$doc_root"/**/*.md "$doc_root"/**/*.py "$doc_root"/**/*.txt; do
        [[ -f "$doc_file" ]] || continue
        if grep -Eq '(^|[[:space:]])(import|from)[[:space:]]+bdt2cpp([[:space:].]|$)' "$doc_file"; then
            printf '❌ 公共文档仍含旧导入示例：%s\n' "$doc_file" >&2
            failed_count=$((failed_count + 1))
        fi
    done
done
shopt -u nullglob globstar

for root in "${TARGET_ROOTS[@]}"; do
    [[ -d "$root" ]] || continue
    while IFS= read -r leftover; do
        printf '❌ 复检发现安装残留：%s\n' "$leftover" >&2
        failed_count=$((failed_count + 1))
    done < <(find "$root" -maxdepth 1 -iname '*bdt2cpp*' 2>/dev/null | sort)
done

printf 'bdt2cpp 残留清理完成：已删除 %d 项，失败 %d 项\n' "$removed_count" "$failed_count"
if [[ "$failed_count" -gt 0 ]]; then
    exit 1
fi
