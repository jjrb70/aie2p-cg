#!/usr/bin/env python3
"""Separate per-opcode encoding bits into (opcode, operand) windows.

For every opcode in reference/encodings.json:
  * constant_mask = bits identical across all samples  (opcode bits)
  * operand_mask  = bits that varied across samples    (operand bits)

The encoder can then overlay user-supplied operand bytes into
operand_mask while keeping opcode bits intact.

For opcodes with only 1 sample, operand_mask is empty and we fall back
to pure replay.
"""
from __future__ import annotations
import json
from pathlib import Path

EMPTY = bytes([
    0xe1, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x5b, 0x01, 0x20, 0x00, 0x00, 0x00, 0x00,
])


def main() -> int:
    enc = json.loads(Path("reference/encodings.json").read_text())
    out: dict[str, dict] = {}
    for mnem, info in enc.items():
        samples = [bytes.fromhex(s["bytes_hex"]) for s in info["samples"]]
        if not samples:
            continue
        const_mask = bytearray(0xff for _ in range(16))
        first = samples[0]
        for s in samples[1:]:
            for i in range(16):
                const_mask[i] &= ~(first[i] ^ s[i]) & 0xff
        operand_mask = bytes((~b) & 0xff for b in const_mask)
        # Opcode bits = bits that are opcode-invariant AND differ from empty.
        opcode_bits = bytes(
            (first[i] ^ EMPTY[i]) & const_mask[i] for i in range(16)
        )
        # For each sample, the operand bits (within operand_mask):
        operand_samples = []
        for s in samples:
            op_bits = bytes(s[i] & operand_mask[i] for i in range(16))
            operand_samples.append(op_bits.hex())
        out[mnem] = {
            "slot": info["slot"],
            "num_samples": len(samples),
            "opcode_bits": opcode_bits.hex(),
            "operand_mask": operand_mask.hex(),
            "constant_mask": bytes(const_mask).hex(),
            "operand_popcount": sum(bin(b).count("1") for b in operand_mask),
            "first_operand_sample": operand_samples[0] if operand_samples else "00" * 16,
        }
    Path("reference/operand_masks.json").write_text(
        json.dumps(out, indent=2, sort_keys=True)
    )
    print(f"wrote reference/operand_masks.json with {len(out)} opcodes")
    for mnem in sorted(out):
        o = out[mnem]
        print(f"  {mnem:20s} slot={o['slot']:1s} samples={o['num_samples']:2d} "
              f"operand_bits={o['operand_popcount']:3d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
