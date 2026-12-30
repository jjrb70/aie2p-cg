#!/usr/bin/env python3
"""Derive operand bit-fields for the 8-byte paired `vmac.f`
half-packets co-issued with a broadcast.

Peano emits two paired forms:
  * `vextbcst.128  x_dst, x_src, #imm`      co-issued with vmac.f
  * `vextbcstshfl.64 x_dst, x_src, r_sh, r_mode`  co-issued with vmac.f

This script processes each variant separately: parses operands from
the mnemonic text, XORs the samples to split into const_mask (opcode)
and operand_mask (operand bits), then locates each operand field by
a linear bit-window scan (same method as `learn_vmac_solo_mask.py`).

Output: `reference/operand_masks_vmac_paired.json`, one record per
variant with its opcode, operand-mask and field bit-positions.

Isolated: reads only --fixtures, writes only --out. Invoke with
  python3 -I tools/learn_vmac_paired_mask.py
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

VMAC_RE = re.compile(
    r"vmac\.f\s+dm(?P<a>\d+),\s*dm(?P<b>\d+),\s*x(?P<x1>\d+),\s*x(?P<x2>\d+),\s*r(?P<r>\d+)"
)
BCST_128_RE = re.compile(
    r"vextbcst\.128\s+x(?P<dst>\d+),\s*x(?P<src>\d+),\s*#0x(?P<imm>[0-9a-fA-F]+)"
)
BCST_SHFL_RE = re.compile(
    r"vextbcstshfl\.64\s+x(?P<dst>\d+),\s*x(?P<src>\d+),\s*r(?P<sh>\d+),\s*r(?P<mode>\d+)"
)


def parse_pieces(pieces: list[str]) -> tuple[str, dict] | None:
    vmac_m = None
    bcst_text = None
    for p in pieces:
        if p.startswith("vmac.f"):
            vmac_m = VMAC_RE.search(p)
        elif p.startswith("vextbcst"):
            bcst_text = p
    if vmac_m is None or bcst_text is None:
        return None
    ops: dict = {
        "vmac_dm_dst": int(vmac_m.group("a")),
        "vmac_dm_src": int(vmac_m.group("b")),
        "vmac_x1": int(vmac_m.group("x1")),
        "vmac_x2": int(vmac_m.group("x2")),
        "vmac_r": int(vmac_m.group("r")),
    }
    if m := BCST_128_RE.search(bcst_text):
        ops["bcst_dst"] = int(m.group("dst"))
        ops["bcst_src"] = int(m.group("src"))
        ops["bcst_imm"] = int(m.group("imm"), 16)
        return ("vextbcst.128", ops)
    if m := BCST_SHFL_RE.search(bcst_text):
        ops["bcst_dst"] = int(m.group("dst"))
        ops["bcst_src"] = int(m.group("src"))
        ops["bcst_sh"] = int(m.group("sh"))
        ops["bcst_mode"] = int(m.group("mode"))
        return ("vextbcstshfl.64", ops)
    return None


def bits_le(data: bytes) -> list[int]:
    out: list[int] = []
    for b in data:
        for j in range(8):
            out.append((b >> j) & 1)
    return out


def bitfield_hits(samples, field: str) -> list[tuple[int, int]]:
    n_bits = len(samples[0][0]) * 8
    values = [s[1][field] for s in samples]
    max_val = max(values) if values else 0
    width = max(1, max_val.bit_length())
    hits = []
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


def analyse(variant: str, samples) -> dict:
    assert samples, variant
    width = len(samples[0][0])
    const_mask = bytearray(0xff for _ in range(width))
    first = samples[0][0]
    for s, _ in samples[1:]:
        for i in range(width):
            const_mask[i] &= ~(first[i] ^ s[i]) & 0xff
    operand_mask = bytes((~b) & 0xff for b in const_mask)
    opcode_bits = bytes(first[i] & const_mask[i] for i in range(width))

    field_names = sorted({k for _, ops in samples for k in ops})
    fields: dict[str, list[dict]] = {}
    for name in field_names:
        hits = bitfield_hits(samples, name)
        fields[name] = [{"bit_start": s, "bit_width": w} for s, w in hits]

    return {
        "variant": variant,
        "num_samples": len(samples),
        "packet_len": width,
        "const_mask_hex": bytes(const_mask).hex(),
        "operand_mask_hex": operand_mask.hex(),
        "opcode_bits_hex": opcode_bits.hex(),
        "operand_popcount": sum(bin(b).count("1") for b in operand_mask),
        "fields": fields,
        "samples": [
            {"bytes_hex": data.hex(), "operands": ops} for data, ops in samples
        ],
    }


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
        default=Path("reference/operand_masks_vmac_paired.json"),
    )
    opts = ap.parse_args()

    data = json.loads(opts.fixtures.read_text())
    by_variant: dict[str, list[tuple[bytes, dict]]] = {
        "vextbcst.128": [],
        "vextbcstshfl.64": [],
    }
    for p in data["unique_packets"]:
        if p["len"] != 8:
            continue
        if not any(m in ("vextbcst.128", "vextbcstshfl.64") for m in p["mnems"]):
            continue
        parsed = parse_pieces(p["pieces"])
        if parsed is None:
            continue
        variant, ops = parsed
        by_variant[variant].append((bytes.fromhex(p["bytes_hex"]), ops))

    result = {v: analyse(v, s) for v, s in by_variant.items() if s}
    opts.out.write_text(json.dumps(result, indent=2))
    print(f"wrote {opts.out}")
    for v, info in result.items():
        print(f"{v}:")
        print(f"  samples={info['num_samples']} len={info['packet_len']} "
              f"operand_bits={info['operand_popcount']}")
        print(f"  opcode_bits = {info['opcode_bits_hex']}")
        print(f"  operand_mask = {info['operand_mask_hex']}")
        for name, hits in info["fields"].items():
            if hits:
                h = hits[0]
                print(f"    {name:<14s} bit {h['bit_start']:2d}..{h['bit_start']+h['bit_width']-1:2d}  "
                      f"width={h['bit_width']}  candidates={len(hits)}")
            else:
                print(f"    {name:<14s} NO FIT")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
