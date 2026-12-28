#!/usr/bin/env python3
"""Find the bits in a packet that determine its length (2/4/6/8/10/12/14/16).

For every captured raw packet, group by byte length. Look at the first
1-2 bytes and compute the common prefix pattern per length group. This
exposes the length-indicator bits.
"""
from __future__ import annotations
import re
from collections import defaultdict
from pathlib import Path

LINE_RE = re.compile(r"^\s*([0-9a-f]+):\s+((?:[0-9a-f]{2}\s+)+)\s*\t")


def main() -> int:
    buckets: dict[int, list[bytes]] = defaultdict(list)
    for asm in Path("reference").glob("*.o.asm"):
        for line in asm.read_text(errors="replace").splitlines():
            m = LINE_RE.match(line)
            if not m: continue
            hexes = m.group(2).split()
            if len(hexes) not in (2, 4, 6, 8, 10, 12, 14, 16):
                continue
            buckets[len(hexes)].append(bytes(int(h, 16) for h in hexes))
    for L in sorted(buckets):
        samples = buckets[L]
        print(f"=== length {L:2d}, {len(samples)} samples ===")
        # First-byte histogram
        first_bytes: dict[int, int] = defaultdict(int)
        for s in samples:
            first_bytes[s[0]] += 1
        top = sorted(first_bytes.items(), key=lambda x: -x[1])[:6]
        print(f"  top first-bytes: " + ", ".join(f"{b:02x}×{n}" for b, n in top))
        # Low 4 bits of first byte (hypothesis: length indicator)
        lo4: dict[int, int] = defaultdict(int)
        for s in samples:
            lo4[s[0] & 0xf] += 1
        print(f"  low-4-bits of byte 0: " + ", ".join(f"0x{k:x}×{v}" for k, v in sorted(lo4.items(), key=lambda x: -x[1])[:6]))
        # Low 5 bits
        lo5: dict[int, int] = defaultdict(int)
        for s in samples:
            lo5[s[0] & 0x1f] += 1
        print(f"  low-5-bits of byte 0: " + ", ".join(f"0x{k:02x}×{v}" for k, v in sorted(lo5.items(), key=lambda x: -x[1])[:6]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
