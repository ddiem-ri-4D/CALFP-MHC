#!/bin/bash
# ---------------------------------------------------------------------------
#  Move analysis output, weights and datasets out of the repository tree and
#  into results_local/, which .gitignore excludes.
#
#  Nothing is deleted. Every file keeps its name under results_local/, so a
#  run script that needs one can still be pointed at it, and anything moved by
#  mistake can be moved straight back.
#
#      bash clean_for_github.sh --dry-run    list what would move
#      bash clean_for_github.sh              move it
# ---------------------------------------------------------------------------
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for d in scripts calfp; do
    [ -d "$d" ] || { echo "Not the repository: no $d/ here."; exit 1; }
done

DRY=0
[ "${1:-}" = "--dry-run" ] && DRY=1
OUT="results_local"
moved=0; bytes=0

keep ()  { case "$1" in resources/*|data/*|input/*) return 0 ;; *) return 1 ;; esac; }

take () {   # take <path>
    local p="$1"
    [ -e "$p" ] || return 0
    keep "$p" && return 0
    local sz; sz=$(du -sk "$p" 2>/dev/null | cut -f1); sz=${sz:-0}
    bytes=$(( bytes + sz )); moved=$(( moved + 1 ))
    if [ "$DRY" -eq 1 ]; then
        printf '  %-46s %6s MB\n' "$p" "$(( sz / 1024 ))"
    else
        mkdir -p "$OUT/$(dirname "$p")"
        mv "$p" "$OUT/$p"
    fi
}

echo "=============================================================="
[ "$DRY" -eq 1 ] && echo " dry run: nothing will be moved" || echo " moving output into $OUT/"
echo "=============================================================="

# result tables and figures at the top level only; resources/ and the empty
# placeholder folders are left alone
for f in *.csv *.png *.pdf *.svg fingerprint_rank.txt calibrator.json error.log; do take "$f"; done

# weights, datasets, logs and caches
for d in params_ablation params_ablation_ii params_ablation_old_confounded \
         params_demo data_calfp data_real logs __pycache__; do take "$d"; done
for f in binding_data.txt external_training_set.txt *.parquet *.params; do take "$f"; done

# caches further down
if [ "$DRY" -eq 0 ]; then
    find . -path "./$OUT" -prune -o -name __pycache__ -type d -print0 2>/dev/null \
        | xargs -0 -r rm -rf
fi

echo
echo "$moved item(s), about $(( bytes / 1024 )) MB"
if [ "$DRY" -eq 1 ]; then
    echo "Run without --dry-run to move them."
else
    echo "They are in $OUT/, which .gitignore excludes. Nothing was deleted."
    echo
    echo "Check what git would now publish:"
    echo "  git add -A && git status --short"
fi
