#!/usr/bin/env python3
"""Derive opcode/operand bit-masks for the 4-byte solo `vmac.f` packet.

Reads `reference/fixtures_matmul_vmac.json` (produced by
`capture_matmul_vmac.py`), isolates the 4-byte solo `vmac.f` samples,
and splits their bits into

  * const_mask    — bits identical across every sample (the opcode)
  * operand_mask  — bits that vary (the register-operand bits)

For each operand position in the mnemonic text (`dm_a`, `dm_b`, `x1`,
`x2`, `scale_reg`), we correlate its register index with the varying
bits and locate the bit-field.

Output: `reference/operand_masks_vmac_solo.json` — one record per
sample with its decoded operand bits, plus the derived field positions.

Isolated: reads only --fixtures, writes only --out. Invoke with
  python3 -I tools/learn_vmac_solo_mask.py
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

VMAC_RE = re.compile(
    r"vmac\.f\s+dm(?P<a>\d+),\s*dm(?P<b>\d+),\s*x(?P<x1>\d+),\s*x(?P<x2>\d+),\s*r(?P<r>\d+)"
)


def parse_operands(text: str) -> dict[str, int] | None:
    m = VMAC_RE.search(text)
    if not m:
        return None
    return {
        "dm_dst": int(m.group("a")),
        "dm_src": int(m.group("b")),
        "x1": int(m.group("x1")),
        "x2": int(m.group("x2")),
        "r": int(m.group("r")),
    }


def bits_le(data: bytes) -> list[int]:
    """Bit 0 = LSB of byte 0; byte-i bit-j -> index i*8+j."""
    out = []
    for b in data:
        for j in range(8):
            out.append((b >> j) & 1)
    return out


def bitfield_hits(samples: list[tuple[bytes, dict]], field: str) -> list[tuple[int, int]]:
    """For bit-position i, return (i, popcount) if bit i is a simple
    linear bit of the field's value across all samples. We check each
    bit position: for a 3-bit value in field 'dm_dst' (range 0..7), an
    aligned 3-wide window of bits maps bijectively iff for every
    sample, (bit_i, bit_{i+1}, bit_{i+2}) packed = value."""
    n_bits = len(samples[0][0]) * 8
    hits = []
    max_val = max(s[1][field] for s in samples)
    width = max(1, max_val.bit_length())
    for start in range(n_bits - width + 1):
        ok = True
        for data, ops in samples:
            bs = bits_le(data)
            v = 0
            for k in range(width):
                v |= bs[start + k] << k
            if v != ops[field]:
                ok = False
                break
        if ok:
            hits.append((start, width))
    return hits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--fixtures",
        type=Path,
        default=Path("reference/fixtures_matmul_vmac.json"),
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("reference/operand_masks_vmac_solo.json"),
    )
    opts = ap.parse_args()

    data = json.loads(opts.fixtures.read_text())
    solos: list[tuple[bytes, dict]] = []
    for p in data["unique_packets"]:
        if p["len"] != 4 or p["mnems"] != ["vmac.f"]:
            continue
        ops = parse_operands(p["pieces"][0])
        if ops is None:
            continue
        solos.append((bytes.fromhex(p["bytes_hex"]), ops))

    if not solos:
        print("no solo vmac.f samples", end="\n")
        return 2

    width = len(solos[0][0])
    const_mask = bytearray(0xff for _ in range(width))
    first = solos[0][0]
    for s, _ in solos[1:]:
        for i in range(width):
            const_mask[i] &= ~(first[i] ^ s[i]) & 0xff
    operand_mask = bytes((~b) & 0xff for b in const_mask)
    # Opcode value = bits that are invariant
    opcode_bits = bytes(first[i] & const_mask[i] for i in range(width))

    fields = {}
    for name in ("dm_dst", "dm_src", "x1", "x2", "r"):
        fields[name] = bitfield_hits(solos, name)

    out_samples = []
    for data_bytes, ops in solos:
        out_samples.append(
            {
                "bytes_hex": data_bytes.hex(),
                "operands": ops,
            }
        )

    result = {
        "num_samples": len(solos),
        "packet_len": width,
        "const_mask_hex": bytes(const_mask).hex(),
        "operand_mask_hex": operand_mask.hex(),
        "opcode_bits_hex": opcode_bits.hex(),
        "operand_popcount": sum(bin(b).count("1") for b in operand_mask),
        "fields": {
            name: [{"bit_start": s, "bit_width": w} for s, w in hits]
            for name, hits in fields.items()
        },
        "samples": out_samples,
    }
    opts.out.write_text(json.dumps(result, indent=2))
    print(f"wrote {opts.out}")
    print(f"  samples={len(solos)} len={width} operand_bits={result['operand_popcount']}")
    print(f"  opcode_bits = {opcode_bits.hex()}")
    print(f"  operand_mask = {operand_mask.hex()}")
    print("field bit-positions (bit_start, bit_width) — first candidate is usually correct:")
    for name, hits in fields.items():
        if hits:
            s, w = hits[0]
            byte_i, bit_j = s // 8, s % 8
            print(f"  {name:<6s}  bit {s:2d}..{s+w-1:2d}  (byte {byte_i}, bit {bit_j}, width {w})  candidates={len(hits)}")
        else:
            print(f"  {name:<6s}  NO FIT (field not located in a linear bit-window)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
