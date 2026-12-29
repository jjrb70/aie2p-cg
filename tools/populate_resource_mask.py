#!/usr/bin/env python3
"""Populate `InstrDesc.resource_mask` in isa.json so the scheduler can
reject real hardware-resource hazards, not just slot collisions.

Why this exists
---------------
Before this script, every `resource_mask` in isa.json was either `0` or
`1 << slot_index` — redundant with the slot check the scheduler already
runs. That means two ops in different slots that share hardware (e.g.
`vshuffle` and `vextbcst.128` both consume the permute pipeline; `vmac`
and `vmul` both consume the MAC pipe) packed together without the
scheduler noticing. A populated resource_mask fixes that.

Resource classes (10 bits, u32 field has plenty of room)
--------------------------------------------------------
Chosen to match the AIE2P microarchitecture's shared units — not the
6-slot encoding slots, which are already covered by the slot check.
Each bit is held by every instruction that competes for that physical
unit, regardless of which encoding slot it lands in.

  bit 0  LOAD_PORT_A    `lda*`, `vlda*`         — mem-port A
  bit 1  LOAD_PORT_B    `vldb*`, `ldb*`         — mem-port B
  bit 2  STORE_PORT     `st*`, `vst*`           — store port
  bit 3  PTR_UPDATE     `padd*`                 — pointer-update port
  bit 4  MAC_PIPE       `v?ma[cs]*`, `vmul*`,   — long-latency MAC pipe
                        `mul`, `vaddmac`
  bit 5  SHUFFLE_PIPE   `vshuffle*`, `vbcst*`,  — permute/broadcast HW
                        `vextb*`, `vextract*`,
                        `vinsert*`, `vsel*`
  bit 6  SCALAR_ALU     `add*`, `sub`, `and`,   — scalar integer ALU
                        `or`, `xor`, `lshl`,
                        `ashl`, `eq*`, `ge`,
                        `lt*`, `ne*`, `mov*`,
                        `sel.*`
  bit 7  VEC_ALU        `vadd.*` (not vaddmac), — vector integer/FP ALU
                        `vconv.*`, `vclr`,
                        `vmov*`, `vsrs.*`
  bit 8  CTRL           `j`, `jl`, `jnz`, `jz`, — branch unit
                        `ret`
  bit 9  SYNC           `acq`, `rel`, `event`   — lock/event unit

`nop` carries resource_mask == 0 by design — it holds nothing.

Everything else must land in at least one class; the final histogram
flags gaps.
"""
from __future__ import annotations
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

RESOURCE_BITS = {
    "LOAD_PORT_A":  1 << 0,
    "LOAD_PORT_B":  1 << 1,
    "STORE_PORT":   1 << 2,
    "PTR_UPDATE":   1 << 3,
    "MAC_PIPE":     1 << 4,
    "SHUFFLE_PIPE": 1 << 5,
    "SCALAR_ALU":   1 << 6,
    "VEC_ALU":      1 << 7,
    "CTRL":         1 << 8,
    "SYNC":         1 << 9,
}


def classify(mnem: str, slot: str) -> int:
    """Return the OR of every resource bit the mnemonic holds."""
    m = 0
    # nop takes nothing.
    if mnem == "nop" or mnem.startswith("nop"):
        return 0

    # Loads
    if re.match(r"^vlda(\.|$)", mnem) or re.match(r"^lda(\.|$)", mnem):
        m |= RESOURCE_BITS["LOAD_PORT_A"]
    if re.match(r"^vldb(\.|$)", mnem) or re.match(r"^ldb(\.|$)", mnem) or mnem == "ld":
        m |= RESOURCE_BITS["LOAD_PORT_B"]

    # Stores
    if re.match(r"^v?st(\.|$)", mnem):
        m |= RESOURCE_BITS["STORE_PORT"]

    # Pointer update
    if re.match(r"^padd[absxm]*$", mnem):
        m |= RESOURCE_BITS["PTR_UPDATE"]

    # MAC pipe — long-latency multiplier
    if (re.match(r"^v?mac(\.|$)", mnem)
            or re.match(r"^v?mul(\.|$)", mnem)
            or mnem == "mul"
            or mnem == "vaddmac"):
        m |= RESOURCE_BITS["MAC_PIPE"]

    # Shuffle / broadcast / insert / extract / vsel — permute pipeline
    if (re.match(r"^vshuffle", mnem)
            or re.match(r"^vbcst(\.|$)", mnem)
            or re.match(r"^vextb", mnem)
            or re.match(r"^vextract(\.|$)", mnem)
            or re.match(r"^vinsert(\.|$)", mnem)
            or re.match(r"^vsel(\.|$)", mnem)):
        m |= RESOURCE_BITS["SHUFFLE_PIPE"]

    # Scalar ALU
    scalar_names = {"add", "add.nc", "sub", "and", "or", "xor", "lshl", "ashl",
                    "eq", "eqz", "ge", "lt", "ltu", "ne", "nez",
                    "mov", "mova", "movs", "movx", "movxm",
                    "sel.eqz", "sel.nez"}
    if mnem in scalar_names:
        m |= RESOURCE_BITS["SCALAR_ALU"]

    # Vector ALU (vadd, vconv, vclr, vmov, vsrs). Exclude vaddmac — that's MAC.
    if (re.match(r"^vadd(\.|$)", mnem) and mnem != "vaddmac") \
            or re.match(r"^vconv(\.|$)", mnem) \
            or mnem == "vclr" \
            or re.match(r"^vmov(\.|$)", mnem) \
            or re.match(r"^vsrs(\.|$)", mnem):
        m |= RESOURCE_BITS["VEC_ALU"]

    # Control flow
    if mnem in {"j", "jl", "jnz", "jz", "ret"}:
        m |= RESOURCE_BITS["CTRL"]

    # Sync / locks / events
    if mnem in {"acq", "rel", "event"}:
        m |= RESOURCE_BITS["SYNC"]

    return m


SLOT_INDEX = {"A": 0, "B": 1, "S": 2, "X": 3, "M": 4, "V": 5}


def build_isa_from_latencies(latencies: dict) -> dict:
    """Build a minimal, Rust-deserializable IsaTable from latencies.json."""
    instrs: dict[str, dict] = {}
    for mnem, info in latencies.items():
        slot = info["slot"]
        if slot not in SLOT_INDEX:
            print(f"warn: unknown slot {slot!r} for {mnem}", file=sys.stderr)
            slot = "S"
        instrs[mnem] = {
            "mnemonic": mnem,
            "slot": slot,
            "latency": int(info["latency"]),
            "operands": [],
            "resource_mask": classify(mnem, slot),
            "encoding": [],
        }
    return {"instrs": instrs}


def histogram(instrs: dict) -> tuple[Counter, list[str]]:
    """Return (bits-per-class count, list of mnemonics with mask==0 besides nop)."""
    counts: Counter = Counter()
    zeros: list[str] = []
    for mnem, desc in instrs.items():
        mask = desc["resource_mask"]
        if mask == 0:
            if mnem != "nop":
                zeros.append(mnem)
            continue
        for name, bit in RESOURCE_BITS.items():
            if mask & bit:
                counts[name] += 1
    return counts, zeros


def print_dry_run(instrs: dict) -> None:
    for mnem in sorted(instrs):
        mask = instrs[mnem]["resource_mask"]
        labels = [n for n, b in RESOURCE_BITS.items() if mask & b] or ["(none)"]
        print(f"  {mnem:<28} slot={instrs[mnem]['slot']} mask=0x{mask:04x} = {','.join(labels)}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--latencies", type=Path,
                    default=Path("reference/latencies.json"))
    ap.add_argument("--in-isa", type=Path, default=None,
                    help="Existing isa.json to update; default: build fresh from latencies.")
    ap.add_argument("--out", type=Path, default=Path("isa.json"))
    ap.add_argument("--dry-run", action="store_true",
                    help="Print planned masks and histogram; do not write isa.json")
    args = ap.parse_args()

    latencies = json.loads(args.latencies.read_text())

    if args.in_isa and args.in_isa.exists():
        isa = json.loads(args.in_isa.read_text())
        isa.setdefault("instrs", {})
        # Update existing entries; add missing ones from latencies.json.
        for mnem, info in latencies.items():
            slot = info["slot"] if info["slot"] in SLOT_INDEX else "S"
            entry = isa["instrs"].get(mnem) or {
                "mnemonic": mnem,
                "slot": slot,
                "latency": int(info["latency"]),
                "operands": [],
                "encoding": [],
            }
            entry["resource_mask"] = classify(mnem, slot)
            isa["instrs"][mnem] = entry
    else:
        isa = build_isa_from_latencies(latencies)

    counts, zeros = histogram(isa["instrs"])

    print(f"populated resource_mask for {len(isa['instrs'])} mnemonics")
    print("histogram (how many mnemonics hold each resource):")
    for name in RESOURCE_BITS:
        print(f"  {name:<14} {counts[name]:>3}")
    if zeros:
        print(f"mnemonics with resource_mask == 0 (besides nop): {zeros}")
    else:
        print("mnemonics with resource_mask == 0 (besides nop): none")

    if args.dry_run:
        print("\n--- dry run; planned masks ---")
        print_dry_run(isa["instrs"])
        return 0

    args.out.write_text(json.dumps(isa, indent=2, sort_keys=True))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
