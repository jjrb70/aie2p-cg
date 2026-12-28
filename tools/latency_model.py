#!/usr/bin/env python3
"""Infer per-opcode latency estimates (Point #10).

Variant B (data-driven, no HW needed): read observed slot/opcode stats
from the fat corpus. Heuristics:
  - MAC-slot (M) opcodes:  latency 4 (typical VLIW MAC pipe)
  - Vector-slot (V/X) ops: latency 2
  - Load/store (B):        latency 4 (TCM access)
  - Scalar ALU (S):        latency 1
  - Address gen (A):       latency 1

Variant A (HW-measured) would overwrite these once timing_loop.py runs
on real XDNA-2. Emits reference/latencies.json keyed by mnemonic.
"""
from __future__ import annotations
import json
from pathlib import Path


SLOT_LATENCY = {"A": 1, "B": 4, "S": 1, "X": 2, "M": 4, "V": 2}
OVERRIDES = {
    # Hand-tuned from AIE2P Architecture Reference heuristic reading
    "vmac.f": 4, "vmac.bf": 4, "vmac": 4, "mac": 4,
    "vmul.f": 2, "vmul.32": 2, "vmul": 2,
    "vadd.32": 1, "vadd.f": 1, "vsub.32": 1,
    "vlda": 4, "vldb": 4, "ldb": 4, "lda": 4,
    "vst": 2, "vstb": 2, "st": 2,
    "mov": 1, "mova": 1, "movx": 1, "movxm": 1, "movs": 1,
    "add": 1, "sub": 1, "or": 1, "xor": 1, "and": 1, "lshl": 1,
    "add.nc": 1,
    "padda": 1,
    "j": 1, "jnz": 1, "jz": 1, "ret": 1,
}


def main() -> int:
    enc = Path("reference/encodings.json")
    if not enc.exists():
        print(f"missing {enc}")
        return 2
    data = json.loads(enc.read_text())
    out = {}
    for mnem, info in data.items():
        slot = info.get("slot", "?")
        base = OVERRIDES.get(mnem, SLOT_LATENCY.get(slot, 1))
        out[mnem] = {"latency": base, "slot": slot, "samples": info.get("sample_count", 0)}
    Path("reference/latencies.json").write_text(json.dumps(out, indent=2, sort_keys=True))
    print(f"wrote reference/latencies.json with {len(out)} entries")
    for s in "ABSXMV":
        slots = [m for m, v in out.items() if v["slot"] == s]
        if slots:
            print(f"  {s}: {len(slots)} opcodes, mean lat = {sum(out[m]['latency'] for m in slots)/len(slots):.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
