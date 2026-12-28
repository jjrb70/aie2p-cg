#!/usr/bin/env python3
"""Learn per-slot bit-ownership masks from the reverse_encodings.py output.

Idea: a bit "belongs" to slot S iff it is ever observed non-empty while
some opcode assigned to S is present, AND is empty in every full-packet
sample where S is explicitly idle (nop). Statistical rather than exact —
imprecise when a slot never shows that bit, but good enough to splice
fixtures into fresh multi-slot packets.

Output: reference/slot_masks.json with
    masks: { "A": "aabbcc…16byteHex", "B": ..., ... }
    opcode_bits: { mnem: { "constant_mask": hex, "constant_bits": hex,
                           "slot": "A" } }

The constant_mask narrows which bits of the opcode's delta are actually
operand-independent (and thus safe to splice unchanged).
"""
from __future__ import annotations
import json
from pathlib import Path

EMPTY = bytes([
    0xe1, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x5b, 0x01, 0x20, 0x00, 0x00, 0x00, 0x00,
])
SLOTS = ("A", "B", "S", "X", "M", "V")


def hx(b: bytes) -> str:
    return b.hex()


def main() -> int:
    enc = json.loads(Path("reference/encodings.json").read_text())
    by_slot: dict[str, list[bytes]] = {s: [] for s in SLOTS}
    for mnem, info in enc.items():
        slot = info["slot"]
        if slot not in by_slot:
            continue
        for s in info["samples"]:
            by_slot[slot].append(bytes.fromhex(s["bytes_hex"]))

    # Per-slot ownership: union of (sample XOR empty) over all samples
    # in that slot. If a bit is ever set-different-from-empty in a slot's
    # presence, assume it belongs to that slot. For the X and M slots the
    # samples are sparse, so the mask is wider in practice than truth.
    masks: dict[str, bytes] = {}
    for slot in SLOTS:
        m = bytearray(16)
        for sample in by_slot[slot]:
            for i in range(16):
                m[i] |= sample[i] ^ EMPTY[i]
        masks[slot] = bytes(m)

    # Narrow by disjointness: when a bit is "owned" by more than one slot,
    # keep it only in the slot that uses it more often (best-effort tie
    # break; slot A wins all ties because mova sets many bytes).
    bit_voter: dict[tuple[int, int], dict[str, int]] = {}
    for slot in SLOTS:
        for sample in by_slot[slot]:
            for i in range(16):
                diff = sample[i] ^ EMPTY[i]
                for k in range(8):
                    if (diff >> k) & 1:
                        bit_voter.setdefault((i, k), {}).setdefault(slot, 0)
                        bit_voter[(i, k)][slot] += 1
    narrowed: dict[str, bytearray] = {s: bytearray(16) for s in SLOTS}
    for (i, k), votes in bit_voter.items():
        winner = max(votes.items(), key=lambda x: (x[1], SLOTS.index(x[0])))[0]
        narrowed[winner][i] |= 1 << k
    masks = {s: bytes(narrowed[s]) for s in SLOTS}

    # Per-opcode: constant_mask over bits that stay fixed across operands.
    opcode_bits = {}
    for mnem, info in enc.items():
        samples = [bytes.fromhex(s["bytes_hex"]) for s in info["samples"]]
        if not samples:
            continue
        const_mask = bytearray(0xff for _ in range(16))
        first = samples[0]
        for s in samples[1:]:
            for i in range(16):
                const_mask[i] &= ~(first[i] ^ s[i]) & 0xff
        const_bits = bytes(first[i] & const_mask[i] for i in range(16))
        opcode_bits[mnem] = {
            "slot": info["slot"],
            "constant_mask": hx(bytes(const_mask)),
            "constant_bits": hx(const_bits),
            "num_samples": len(samples),
        }

    out = {
        "empty_packet": hx(EMPTY),
        "masks": {s: hx(masks[s]) for s in SLOTS},
        "mask_popcount": {s: sum(bin(b).count("1") for b in masks[s]) for s in SLOTS},
        "opcode_bits": opcode_bits,
    }
    Path("reference/slot_masks.json").write_text(json.dumps(out, indent=2, sort_keys=True))
    print(f"wrote reference/slot_masks.json")
    print("per-slot bit popcount:")
    for s in SLOTS:
        print(f"  {s}: {out['mask_popcount'][s]} bits owned")
    print(f"opcode constant-bit coverage:")
    for mnem in sorted(opcode_bits):
        info = opcode_bits[mnem]
        pop = sum(bin(int(c, 16)).count("1") for c in [info["constant_mask"]])
        print(f"  {mnem:22s} slot={info['slot']} samples={info['num_samples']:2d} const-bits={pop}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
