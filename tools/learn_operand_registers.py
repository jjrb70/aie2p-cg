#!/usr/bin/env python3
"""For each opcode with multiple samples, correlate register names in
the args text with specific bit positions. Builds per-opcode, per-
operand-position register-to-bits maps.

For every opcode, parse each sample's args into a list of tokens
(treating them positionally). For each position p, group samples by
the token at that position. Bits that are CONSTANT within a group but
VARY across groups are the register-encoding bits for that position.

Writes reference/register_encodings.json:
    { mnem: {
        "positions": [
          { "tokens": {"r3": "0001000000...", ...},
            "bit_mask": "hex16"  # bits that distinguish this position
          }, ... ]
      }
    }
"""
from __future__ import annotations
import json
import re
from collections import defaultdict
from pathlib import Path


def tokens(args: str) -> list[str]:
    s = args.strip().lower().rstrip(";")
    # Split on comma, then on whitespace-with-brackets
    parts = [p.strip() for p in s.split(",")]
    return [p for p in parts if p]


def main() -> int:
    enc = json.loads(Path("reference/encodings.json").read_text())
    om = json.loads(Path("reference/operand_masks.json").read_text())
    out: dict[str, dict] = {}
    for mnem, info in enc.items():
        samples = info["samples"]
        if len(samples) < 2:
            continue
        mask = bytes.fromhex(om[mnem]["operand_mask"])

        parsed = []
        for s in samples:
            toks = tokens(s["args"])
            pkt = bytes.fromhex(s["bytes_hex"])
            ob = bytes(pkt[i] & mask[i] for i in range(16))
            parsed.append((toks, ob))
        max_pos = max(len(t[0]) for t in parsed)

        positions = []
        for p in range(max_pos):
            groups: dict[str, list[bytes]] = defaultdict(list)
            for toks, ob in parsed:
                if p < len(toks):
                    groups[toks[p]].append(ob)
            if len(groups) < 2:
                positions.append({"tokens": {}, "bit_mask": "00" * 16})
                continue
            # Bits constant within each group:
            const_within = bytearray(0xff for _ in range(16))
            for toks_list in groups.values():
                if len(toks_list) < 2: continue
                first = toks_list[0]
                for other in toks_list[1:]:
                    for i in range(16):
                        const_within[i] &= ~(first[i] ^ other[i]) & 0xff
            # Bits that differ across groups (take first sample of each):
            group_firsts = [v[0] for v in groups.values()]
            differ_across = bytearray(16)
            for i in range(16):
                vs = set(f[i] for f in group_firsts)
                if len(vs) > 1:
                    all_bits = 0
                    for v in vs: all_bits |= v
                    any_bits = 0xff
                    for v in vs: any_bits &= v
                    differ_across[i] = all_bits ^ any_bits
            bit_mask = bytes(const_within[i] & differ_across[i] for i in range(16))
            token_map = {}
            for tok, bytes_list in groups.items():
                masked = bytes(bytes_list[0][i] & bit_mask[i] for i in range(16))
                token_map[tok] = masked.hex()
            positions.append({"tokens": token_map, "bit_mask": bit_mask.hex()})
        out[mnem] = {"positions": positions, "num_samples": len(samples)}

    Path("reference/register_encodings.json").write_text(
        json.dumps(out, indent=2, sort_keys=True)
    )
    print(f"wrote reference/register_encodings.json: {len(out)} opcodes")
    # Print summary
    for mnem in sorted(out):
        info = out[mnem]
        print(f"  {mnem:20s} samples={info['num_samples']:2d} positions={len(info['positions'])}")
        for i, pos in enumerate(info["positions"]):
            n = len(pos["tokens"])
            pop = sum(bin(b).count("1") for b in bytes.fromhex(pos["bit_mask"]))
            if n:
                sample_toks = list(pos["tokens"])[:5]
                print(f"    pos[{i}] {n:2d} distinct tokens, {pop:2d} bits: {sample_toks}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
