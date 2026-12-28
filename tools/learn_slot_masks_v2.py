#!/usr/bin/env python3
"""Probabilistic per-slot bit ownership, v2.

For each bit position (byte, bit_in_byte), count:
    present_set   : # samples with slot-S opcode present AND bit set
    present_total : # samples with slot-S opcode present
    absent_set    : # samples with slot-S idle AND bit set
    absent_total  : # samples with slot-S idle

A bit belongs to slot S iff
    present_set/present_total  >>  absent_set/absent_total
i.e. the bit is much more often set when that slot is active.

We approximate "slot-S active" by: at least one captured opcode of slot
S appears in that packet. Packets are keyed by (source, offset) — any
sample tuple carries both.
"""
from __future__ import annotations
import json
from pathlib import Path

EMPTY = bytes([
    0xe1, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x5b, 0x01, 0x20, 0x00, 0x00, 0x00, 0x00,
])
SLOTS = ("A", "B", "S", "X", "M", "V")


def main() -> int:
    enc = json.loads(Path("reference/encodings.json").read_text())
    # Build packet index: packet_id -> (bytes, {slot: mnem})
    packets: dict[tuple, dict] = {}
    for mnem, info in enc.items():
        slot = info["slot"]
        for s in info["samples"]:
            key = (s["source"], s["offset"])
            entry = packets.setdefault(key, {"bytes": s["bytes_hex"], "slots": {}})
            entry["slots"][slot] = mnem
    print(f"indexed {len(packets)} unique packets")

    # For each bit position, count present/absent per slot.
    ownership = {s: [[0, 0, 0, 0] for _ in range(128)] for s in SLOTS}
    for pkt in packets.values():
        pb = bytes.fromhex(pkt["bytes"])
        slots = pkt["slots"]
        for bit_pos in range(128):
            byte_i = bit_pos // 8
            bit_k = bit_pos % 8
            val = (pb[byte_i] >> bit_k) & 1
            empty_val = (EMPTY[byte_i] >> bit_k) & 1
            differs = val != empty_val
            for s in SLOTS:
                stats = ownership[s][bit_pos]
                if s in slots:
                    stats[1] += 1
                    if differs: stats[0] += 1
                else:
                    stats[3] += 1
                    if differs: stats[2] += 1

    # Score each bit per slot: P(differs | present) - P(differs | absent)
    masks = {s: bytearray(16) for s in SLOTS}
    THRESHOLD = 0.6
    for s in SLOTS:
        for bit_pos in range(128):
            ps, pt, as_, at = ownership[s][bit_pos]
            p_present = ps / pt if pt else 0
            p_absent = as_ / at if at else 0
            if p_present - p_absent >= THRESHOLD:
                masks[s][bit_pos // 8] |= 1 << (bit_pos % 8)

    out = {
        "empty_packet": EMPTY.hex(),
        "masks": {s: bytes(masks[s]).hex() for s in SLOTS},
        "mask_popcount": {s: sum(bin(b).count("1") for b in masks[s]) for s in SLOTS},
    }
    Path("reference/slot_masks.json").write_text(json.dumps(out, indent=2, sort_keys=True))
    print("per-slot owned bits (threshold {:.1f}):".format(THRESHOLD))
    for s in SLOTS:
        print(f"  {s}: {out['mask_popcount'][s]} bits")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
