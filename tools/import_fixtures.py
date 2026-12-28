#!/usr/bin/env python3
"""Fold reverse_encodings.py output into an existing isa.json so the Rust
encoder can use it. Writes isa.fixtures[<mnem>] = 16-byte array.

Chooses one sample per opcode (the first) as the fixture. For opcodes with
more than one sample, prefer the sample whose delta_from_empty has the
most set bits, as that is likely the richest instance.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--isa", type=Path, required=True)
    ap.add_argument("--encodings", type=Path, required=True)
    ap.add_argument("--slot-masks", type=Path, default=None,
                    help="Optional reference/slot_masks.json to fold in")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    isa = json.loads(args.isa.read_text())
    encs = json.loads(args.encodings.read_text())
    isa.setdefault("fixtures", {})
    isa.setdefault("slot_masks", {})
    isa.setdefault("operand_masks", {})

    if args.slot_masks and args.slot_masks.exists():
        sm = json.loads(args.slot_masks.read_text())
        for slot, hexbytes in sm.get("masks", {}).items():
            isa["slot_masks"][slot] = list(bytes.fromhex(hexbytes))

    operand_path = Path("reference/operand_masks.json")
    if operand_path.exists():
        om = json.loads(operand_path.read_text())
        for mnem, info in om.items():
            isa["operand_masks"][mnem] = list(bytes.fromhex(info["operand_mask"]))

    lib_path = Path("reference/operand_library.json")
    if lib_path.exists():
        isa.setdefault("operand_library", {})
        lib = json.loads(lib_path.read_text())
        for mnem, variants in lib.items():
            mbucket = isa["operand_library"].setdefault(mnem, {})
            for args_text, entry in variants.items():
                mbucket[args_text] = list(bytes.fromhex(entry["operand_bits"]))

    # Point #4: prefer slot_masks_v3 when present (tighter ownership from
    # full 71k-sample corpus) over the v2 output.
    v3 = Path("reference/slot_masks_v3.json")
    if v3.exists():
        masks_v3 = json.loads(v3.read_text())
        if "slot_masks" in isa:
            for s, h in masks_v3.items():
                isa["slot_masks"][s] = list(bytes.fromhex(h))

    regenc_path = Path("reference/register_encodings.json")
    if regenc_path.exists():
        isa.setdefault("register_encodings", {})
        regenc = json.loads(regenc_path.read_text())
        for mnem, info in regenc.items():
            positions = []
            for pos in info["positions"]:
                positions.append({
                    "tokens": {t: list(bytes.fromhex(b)) for t, b in pos["tokens"].items()},
                    "bit_mask": list(bytes.fromhex(pos["bit_mask"])),
                })
            isa["register_encodings"][mnem] = positions

    added = 0
    slot_bit = {"A": 0, "B": 1, "S": 2, "X": 3, "M": 4, "V": 5}
    # Store the operand-invariant delta from empty packet. For single-sample
    # opcodes that's the full XOR; for multi-sample ones it's narrowed to
    # bits that stay constant across all observed operand variations.
    empty = bytes([0xe1, 0, 0, 0, 0, 0, 0, 0, 0, 0x5b, 1, 0x20, 0, 0, 0, 0])
    for mnem, info in encs.items():
        delta_hex = info.get("delta_from_empty")
        if not delta_hex:
            continue
        fixture_bytes = list(bytes.fromhex(delta_hex))
        isa["fixtures"][mnem] = fixture_bytes
        # Also register a stub InstrDesc so the scheduler can look up the
        # slot; the encoder prefers the fixture anyway.
        slot = info["slot"]
        if slot not in slot_bit:
            slot = "S"
        if mnem not in isa.get("instrs", {}):
            isa.setdefault("instrs", {})[mnem] = {
                "mnemonic": mnem,
                "slot": slot,
                "latency": 1,
                "operands": [],
                "resource_mask": 1 << slot_bit[slot],
                "encoding": [],
            }
        added += 1

    args.out.write_text(json.dumps(isa, indent=2, sort_keys=True))
    print(f"wrote {args.out} with {added} fixtures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
