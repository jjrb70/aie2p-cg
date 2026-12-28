#!/usr/bin/env python3
"""Index every (mnemonic, args_text) → operand_bits combination we have
seen in reference/encodings.json. Feeds a CLI where the user asks for
`mov s0, r6` and we splice back the exact operand bits that produced
that disassembly originally.

Writes reference/operand_library.json:
    { mnem: { args_normalised_text: operand_bits_hex } }

args are normalised: whitespace squashed, lowercased, trailing commas
dropped. The library caps duplicate (mnem, args) at the first-seen
sample because the bits are provably identical in that case.
"""
from __future__ import annotations
import json
import re
from pathlib import Path


def normalise_args(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = s.replace(" ,", ",").replace(", ", ",")
    s = s.rstrip(";").rstrip(",").strip()
    return s


def main() -> int:
    enc = json.loads(Path("reference/encodings.json").read_text())
    om = json.loads(Path("reference/operand_masks.json").read_text())
    out: dict[str, dict] = {}
    for mnem, info in enc.items():
        mask_hex = om.get(mnem, {}).get("operand_mask", "00" * 16)
        mask = bytes.fromhex(mask_hex)
        bucket = out.setdefault(mnem, {})
        for s in info["samples"]:
            args = normalise_args(s["args"])
            if args in bucket:
                continue
            pkt = bytes.fromhex(s["bytes_hex"])
            ob = bytes(pkt[i] & mask[i] for i in range(16))
            bucket[args] = {
                "operand_bits": ob.hex(),
                "full_packet": pkt.hex(),
                "source": s.get("source"),
                "offset": s.get("offset"),
            }
    Path("reference/operand_library.json").write_text(
        json.dumps(out, indent=2, sort_keys=True)
    )
    total = sum(len(v) for v in out.values())
    print(f"wrote reference/operand_library.json: {len(out)} opcodes, {total} variants")
    print("top opcodes by variant count:")
    for mnem in sorted(out, key=lambda m: -len(out[m]))[:10]:
        print(f"  {mnem:22s} {len(out[mnem]):3d} variants")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
