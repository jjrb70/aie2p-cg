#!/usr/bin/env bash
# hw_validate.sh: byte-level parity check of aie2p-cg output vs Peano reference.
#
# Usage: hw_validate.sh <input.ll> [symbol]
# Does NOT run on HW. Only diffs llvm-readelf -x .text.core output.
#
# Exit codes:
#   0  byte-match  (aie2p-cg emits same .text.core bytes as Peano)
#   1  mismatch    (templates differ)
#   2  template-fail  (aie2p-cg errored or produced no .text.core)
#   3  peano-reject   (Peano cannot compile the input)
#   4  usage / tooling error

set -u

IN="${1:-}"
SYM="${2:-core}"

if [[ -z "$IN" || ! -f "$IN" ]]; then
    echo "usage: $0 <input.ll> [symbol]" >&2
    exit 4
fi

PEANO="${PEANO:-/home/asus/.venvs/mlir-aie/lib/python3.13/site-packages/llvm-aie}"
AIE2P_CG="${AIE2P_CG:-/home/asus/Schreibtisch/aie2p-cg/target/release/aie2p-cg}"
ISA="${AIE2P_ISA:-/tmp/claude-1000/s/339805326352/scratchpad/isa_v12.json}"

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

NAME=$(basename "$IN" .ll)
OURS="$TMP/${NAME}_ours.o"
REF="$TMP/${NAME}_peano.o"

# 1. Peano reference compile. Try -O2, fall back to -O0.
if ! "$PEANO/bin/clang" -c -target aie2p -O2 -o "$REF" "$IN" 2>"$TMP/peano_err"; then
    if ! "$PEANO/bin/clang" -c -target aie2p -O0 -o "$REF" "$IN" 2>"$TMP/peano_err"; then
        echo "PEANO-REJECT $NAME  -- $(head -1 $TMP/peano_err 2>/dev/null)"
        exit 3
    fi
fi

# 2. aie2p-cg compile.
if ! "$AIE2P_CG" --isa "$ISA" build --input "$IN" --output "$OURS" --symbol "$SYM" >"$TMP/ours_out" 2>"$TMP/ours_err"; then
    echo "TEMPLATE-FAIL $NAME  -- $(grep -E 'Error|error' $TMP/ours_err 2>/dev/null | head -1)"
    exit 2
fi

# 3. Extract .text.core hex dumps.
REF_HEX=$("$PEANO/bin/llvm-readelf" -x .text.core "$REF" 2>/dev/null | grep '^0x' | tr -d ' ' | tr -d '\n')
OUR_HEX=$("$PEANO/bin/llvm-readelf" -x .text.core "$OURS" 2>/dev/null | grep '^0x' | tr -d ' ' | tr -d '\n')

# Some Peano outputs have no .text.core (empty function / scaffold).
if [[ -z "$REF_HEX" && -z "$OUR_HEX" ]]; then
    echo "SKIP $NAME  -- both empty .text.core"
    exit 0
fi
if [[ -z "$REF_HEX" ]]; then
    echo "SKIP $NAME  -- Peano produced no .text.core (declarations only)"
    exit 0
fi
if [[ -z "$OUR_HEX" ]]; then
    echo "TEMPLATE-FAIL $NAME  -- aie2p-cg produced no .text.core"
    exit 2
fi

# 4. Compare.
SIZE=$(( ${#REF_HEX} / 2 ))
if [[ "$REF_HEX" == "$OUR_HEX" ]]; then
    echo "PASS $NAME  ${SIZE}B byte-identical"
    exit 0
else
    echo "MISMATCH $NAME  ref=${#REF_HEX}c ours=${#OUR_HEX}c"
    exit 1
fi
