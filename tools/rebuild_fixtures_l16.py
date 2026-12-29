#!/usr/bin/env python3
"""Rebuild per-mnemonic fixtures from L16 single-slot samples.

Fixes the twin-fixture bug from S5: in isa_v12 the fixture for every
mnemonic came from the *first* sample of that mnemonic in
reference/encodings.json. For mnemonics that first co-occurred in the
same multi-slot packet (e.g. mova + movx in an L16 header packet,
or add + movs in an L10 packet), the `delta_from_empty` was
byte-identical across the group. MultiSlotEncoder XORs per-slot
fixtures together, so two identical fixtures cancel and the result
collapses to EMPTY — 51/619 multi-slot L16 corpus packets failed the
per-slot-flip check for this reason.

Rebuild rule: for each mnemonic M, find L16 samples where the packet
at (source, offset, bytes_hex) contains ONLY M as a non-nop slot, so
the sample's bytes_hex actually is "EMPTY + M's bits" and nothing
else. Group by a canonicalized operand form (digits stripped from
register names, hex literals replaced with a placeholder) and pick
the most-common bucket's first sample. The new fixture is
packet_bytes XOR EMPTY_PACKET.

Mnemonics without a single-slot L16 sample keep the fixture that was
in the input ISA — they are mostly instructions that never issue
alone in a long packet (vlda, vldb, vmac.f, ...). That is fine for
the test's slot-presence check: those fixtures still populate the
right slot bits, and the twin groups we can rebuild (mov/mova,
add/movs) stop canceling each other.

Usage:
    python3 tools/rebuild_fixtures_l16.py \\
        --isa  /path/to/isa_v12.json \\
        --encodings reference/encodings.json \\
        --out  /path/to/isa_v13.json
"""
from __future__ import annotations
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

EMPTY_PACKET = bytes([
    0xe1, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x5b, 0x01, 0x20, 0x00, 0x00, 0x00, 0x00,
])

_HEX_IMM = re.compile(r"#-?0x[0-9a-fA-F]+")
_DEC_IMM = re.compile(r"(?<![A-Za-z_0-9])#-?[0-9]+\b")
_REG_IDX = re.compile(r"\b([A-Za-z_]+)([0-9]+)\b")


def canonicalize(args: str) -> str:
    """Collapse concrete operand forms to a canonical shape so we can
    pick the most-common sample bucket. Register indices and immediates
    are replaced with placeholders."""
    s = _HEX_IMM.sub("#imm", args)
    s = _DEC_IMM.sub("#imm", s)
    s = _REG_IDX.sub(lambda m: m.group(1) + "#", s)
    return s


def build_group_map(encs: dict) -> dict:
    """Map (source, offset, bytes_hex) -> set of non-nop mnemonics
    present in that packet. Encodings.json only records non-nop slots,
    so a key with |mnems| == 1 is a truly single-instruction packet."""
    groups: dict[tuple, set[str]] = defaultdict(set)
    for mnem, info in encs.items():
        for s in info.get("samples", []):
            key = (s["source"], s["offset"], s["bytes_hex"])
            groups[key].add(mnem)
    return groups


def pick_single_L16_fixture(mnem: str, info: dict, groups: dict) -> bytes | None:
    """Return the slot-local XOR-delta for `mnem` built from a
    single-slot L16 sample, or None if no such sample exists."""
    singles = []
    for s in info.get("samples", []):
        if s.get("pkt_len") != "L16":
            continue
        key = (s["source"], s["offset"], s["bytes_hex"])
        g = groups[key]
        if len(g) == 1 and mnem in g:
            singles.append(s)
    if not singles:
        return None
    buckets: Counter[str] = Counter(canonicalize(s["args"]) for s in singles)
    best_canon, _ = buckets.most_common(1)[0]
    chosen = next(s for s in singles if canonicalize(s["args"]) == best_canon)
    pkt = bytes.fromhex(chosen["bytes_hex"])
    if len(pkt) != 16:
        return None
    return bytes(pkt[i] ^ EMPTY_PACKET[i] for i in range(16))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--isa", type=Path, required=True,
                    help="Input ISA JSON (e.g. isa_v12.json) whose fixtures to replace.")
    ap.add_argument("--encodings", type=Path, required=True,
                    help="reference/encodings.json produced by reverse_encodings.py.")
    ap.add_argument("--out", type=Path, required=True,
                    help="Output ISA JSON (e.g. isa_v13.json).")
    args = ap.parse_args()

    isa = json.loads(args.isa.read_text())
    encs = json.loads(args.encodings.read_text())
    groups = build_group_map(encs)

    fixtures = isa.setdefault("fixtures", {})
    rebuilt = 0
    kept = 0
    no_sample = 0
    for mnem in list(fixtures.keys()):
        info = encs.get(mnem)
        if info is None:
            kept += 1
            continue
        new_fx = pick_single_L16_fixture(mnem, info, groups)
        if new_fx is None:
            no_sample += 1
            continue
        fixtures[mnem] = list(new_fx)
        rebuilt += 1

    # Diagnostic: how many twin groups remain?
    by_bytes: dict[str, list[str]] = defaultdict(list)
    for m, b in fixtures.items():
        by_bytes[bytes(b).hex()].append(m)
    twins = [v for v in by_bytes.values() if len(v) > 1]

    args.out.write_text(json.dumps(isa, indent=2, sort_keys=True))
    print(f"wrote {args.out}")
    print(f"  rebuilt from single-slot L16: {rebuilt}")
    print(f"  kept old fixture (no single L16 sample): {no_sample}")
    print(f"  kept old fixture (no encodings entry): {kept}")
    print(f"  residual twin-fixture groups: {len(twins)}")
    for group in twins:
        print(f"    {group}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
