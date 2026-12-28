#!/usr/bin/env bash
# sweep_patterns.sh: run hw_validate.sh across every .ll pattern file
# under /tmp/.../scratchpad/sem* and report a coverage table.
set -u

ROOT="/tmp/claude-1000/s/339805326352/scratchpad"
HWV="$(dirname "$0")/hw_validate.sh"

declare -i PASS=0 MISMATCH=0 TEMPLATE_FAIL=0 PEANO_REJECT=0 SKIP=0 TOTAL=0

printf "%-16s %-30s %-10s %s\n" "FAMILY" "PATTERN" "STATUS" "DETAIL"
printf "%-16s %-30s %-10s %s\n" "------" "-------" "------" "------"

while IFS= read -r LL; do
    TOTAL+=1
    DIR=$(dirname "$LL")
    FAMILY=$(basename "$DIR")
    NAME=$(basename "$LL" .ll)

    OUT=$("$HWV" "$LL" "core" 2>&1 | head -1)
    STATUS=$(echo "$OUT" | awk '{print $1}')
    DETAIL=$(echo "$OUT" | cut -d' ' -f3-)

    printf "%-16s %-30s %-10s %s\n" "$FAMILY" "$NAME" "$STATUS" "$DETAIL"

    case "$STATUS" in
        PASS) PASS+=1 ;;
        MISMATCH) MISMATCH+=1 ;;
        TEMPLATE-FAIL) TEMPLATE_FAIL+=1 ;;
        PEANO-REJECT) PEANO_REJECT+=1 ;;
        SKIP) SKIP+=1 ;;
    esac
done < <(find "$ROOT"/sem* -name '*.ll' 2>/dev/null | sort)

echo
echo "================================"
echo "SUMMARY   total=$TOTAL"
echo "  PASS           $PASS   (aie2p-cg bytes == Peano bytes)"
echo "  MISMATCH       $MISMATCH   (bytes differ — template needs tuning)"
echo "  TEMPLATE-FAIL  $TEMPLATE_FAIL   (aie2p-cg had no template for this .ll)"
echo "  PEANO-REJECT   $PEANO_REJECT   (Peano cannot compile the input)"
echo "  SKIP           $SKIP   (empty .text.core — nothing to compare)"
echo "================================"

# Overall parity score: only count tests where both sides produced code.
COMPARED=$(( PASS + MISMATCH ))
if (( COMPARED > 0 )); then
    PCT=$(( 100 * PASS / COMPARED ))
    echo "Byte-parity among compilable patterns: $PASS / $COMPARED = ${PCT}%"
fi
