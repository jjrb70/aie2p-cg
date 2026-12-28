#!/usr/bin/env python3
"""Learn slot ownership from the FAT corpus (Point #6).

The v2 learner used 11 asm files; now with 200+ files containing 34k
samples, probabilistic ownership is much tighter.

Method: for each slot S and each bit b, compute
  P(bit b set | slot S has non-nop op)  -  P(bit b set | slot S has nop)
and keep b in S's ownership mask when the difference exceeds a tight
threshold (0.3 instead of 0.6 - we have an order of magnitude more data).
"""
from __future__ import annotations
import json
import re
from collections import defaultdict
from pathlib import Path

EMPTY = bytes([0xe1,0,0,0,0,0,0,0,0,0x5b,1,0x20,0,0,0,0])
SLOT_ORDER = ["A","B","S","X","M","V"]
NOPS = {"nopa":"A","nopb":"B","nops":"S","nopx":"X","nopm":"M","nopv":"V","nopxm":"XM"}
LINE_RE = re.compile(r"^\s*([0-9a-f]+):\s+((?:[0-9a-f]{2}\s+)+)\s*(.*)$")


def main() -> int:
    asm_dir = Path("reference/peano_asm")
    if not asm_dir.exists():
        print(f"no corpus at {asm_dir}")
        return 2
    # For each slot: bit-set-count conditioned on slot-active / slot-inactive
    active_sum = {s: bytearray(16) for s in SLOT_ORDER}
    active_cnt = {s: 0 for s in SLOT_ORDER}
    inactive_sum = {s: bytearray(16) for s in SLOT_ORDER}
    inactive_cnt = {s: 0 for s in SLOT_ORDER}

    for asm in asm_dir.glob("*.asm"):
        for line in asm.read_text(errors="replace").splitlines():
            m = LINE_RE.match(line)
            if not m: continue
            hexes = m.group(2).split()
            if len(hexes) != 16: continue
            pkt = bytes(int(h,16) for h in hexes)
            raw_slots = [p.strip() for p in m.group(3).split(";") if p.strip()]
            active = {s: True for s in SLOT_ORDER}
            slot_idx = 0
            for part in raw_slots:
                head = part.split()[0] if part.split() else ""
                if head == "nopxm":
                    if slot_idx < 6: active[SLOT_ORDER[slot_idx]] = False
                    if slot_idx+1 < 6: active[SLOT_ORDER[slot_idx+1]] = False
                    slot_idx += 2
                elif head in NOPS:
                    if slot_idx < 6: active[SLOT_ORDER[slot_idx]] = False
                    slot_idx += 1
                else:
                    slot_idx += 1
            for s in SLOT_ORDER:
                for i in range(16):
                    # Count bits where packet-byte differs from empty-byte
                    diff = pkt[i] ^ EMPTY[i]
                    for b in range(8):
                        if diff & (1 << b):
                            (active_sum if active[s] else inactive_sum)[s][i*8+b if False else i] |= 0  # placeholder
                            # Correctly: count bit
                if active[s]:
                    for i in range(16):
                        for b in range(8):
                            if (pkt[i] ^ EMPTY[i]) & (1 << b):
                                active_sum[s][i] |= (1 << b)
                    active_cnt[s] += 1
                else:
                    for i in range(16):
                        for b in range(8):
                            if (pkt[i] ^ EMPTY[i]) & (1 << b):
                                inactive_sum[s][i] |= (1 << b)
                    inactive_cnt[s] += 1

    # Second pass: accurate P(bit|active) with count arrays
    bit_active = {s: [[0]*8 for _ in range(16)] for s in SLOT_ORDER}
    bit_inactive = {s: [[0]*8 for _ in range(16)] for s in SLOT_ORDER}
    active_cnt = {s: 0 for s in SLOT_ORDER}
    inactive_cnt = {s: 0 for s in SLOT_ORDER}
    for asm in asm_dir.glob("*.asm"):
        for line in asm.read_text(errors="replace").splitlines():
            m = LINE_RE.match(line)
            if not m: continue
            hexes = m.group(2).split()
            if len(hexes) != 16: continue
            pkt = bytes(int(h,16) for h in hexes)
            raw_slots = [p.strip() for p in m.group(3).split(";") if p.strip()]
            active = {s: True for s in SLOT_ORDER}
            slot_idx = 0
            for part in raw_slots:
                head = part.split()[0] if part.split() else ""
                if head == "nopxm":
                    if slot_idx < 6: active[SLOT_ORDER[slot_idx]] = False
                    if slot_idx+1 < 6: active[SLOT_ORDER[slot_idx+1]] = False
                    slot_idx += 2
                elif head in NOPS:
                    if slot_idx < 6: active[SLOT_ORDER[slot_idx]] = False
                    slot_idx += 1
                else:
                    slot_idx += 1
            for s in SLOT_ORDER:
                for i in range(16):
                    for b in range(8):
                        if (pkt[i] ^ EMPTY[i]) & (1 << b):
                            if active[s]: bit_active[s][i][b] += 1
                            else: bit_inactive[s][i][b] += 1
                if active[s]: active_cnt[s] += 1
                else: inactive_cnt[s] += 1

    masks = {}
    THRESH = 0.30
    for s in SLOT_ORDER:
        m = bytearray(16)
        if active_cnt[s] and inactive_cnt[s]:
            for i in range(16):
                for b in range(8):
                    pa = bit_active[s][i][b] / active_cnt[s]
                    pi = bit_inactive[s][i][b] / inactive_cnt[s]
                    if pa - pi > THRESH:
                        m[i] |= (1 << b)
        masks[s] = m.hex()
        bits = bin(int.from_bytes(m, "little")).count("1")
        print(f"  {s}: {bits} bits (active={active_cnt[s]}, inactive={inactive_cnt[s]})")

    out = Path("reference/slot_masks_v3.json")
    out.write_text(json.dumps(masks, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
