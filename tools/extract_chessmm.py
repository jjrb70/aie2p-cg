#!/usr/bin/env python3
"""Parse aietools .chessmm ISA descriptions into aie2p-isa JSON.

Usage:
    python3 tools/extract_chessmm.py AIETOOLS_DIR [--out isa.json]

Where AIETOOLS_DIR points at e.g.
    <Vitis>/aietools/data/aie2p/arch/
or the equivalent inside a Ryzen AI SW install.

Stage 0: this script knows only the top-level structure of .chessmm (opcode
blocks, slot tag, latency tag). Operand and encoding extraction is stubbed
and marked TODO - fill in once a real .chessmm sample is on disk.
"""
from __future__ import annotations
import argparse
import json
import re
import sys
from pathlib import Path

OP_RE = re.compile(r"^\s*opcode\s+(\w+)\s*\{", re.MULTILINE)
SLOT_RE = re.compile(r"\bslot\s*=\s*(\w+)")
LAT_RE = re.compile(r"\blatency\s*=\s*(\d+)")
RES_RE = re.compile(r"\bresources?\s*=\s*\{([^}]*)\}")
# Encoding patterns (speculative; adjust once real .chessmm is in hand):
#   encoding opcode bits [10..17] = "01010101"
#   field name bits [base..end] = "..."
ENC_RE = re.compile(
    r"\b(?:encoding\s+)?(?P<name>\w+)\s+bits\s*\[\s*(?P<lo>\d+)\s*\.\.\s*(?P<hi>\d+)\s*\]"
    r"(?:\s*=\s*\"(?P<val>[01]+)\")?"
)

SLOT_MAP = {"S": "S", "scalar": "S",
            "B": "B", "branch": "B", "mem": "B",
            "X": "X", "vector": "X",
            "M": "M", "mac": "M", "matrix": "M"}


def parse_resources(text: str) -> int:
    mask = 0
    for m in RES_RE.finditer(text):
        for tok in re.findall(r"\w+", m.group(1)):
            mask |= hash(tok) & 0xffff_ffff
    return mask


def parse_encoding(text: str) -> list[dict]:
    fields = []
    for m in ENC_RE.finditer(text):
        lo = int(m.group("lo"))
        hi = int(m.group("hi"))
        if hi < lo:
            lo, hi = hi, lo
        value = None
        if m.group("val"):
            value = int(m.group("val"), 2)
        fields.append({
            "name": m.group("name"),
            "base_bit": lo,
            "width": hi - lo + 1,
            "value": value,
        })
    return fields


def parse_file(path: Path) -> dict[str, dict]:
    text = path.read_text(errors="replace")
    out: dict[str, dict] = {}
    for m in OP_RE.finditer(text):
        name = m.group(1)
        start = m.end()
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            c = text[i]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            i += 1
        block = text[start:i]
        slot_m = SLOT_RE.search(block)
        lat_m = LAT_RE.search(block)
        slot = SLOT_MAP.get(slot_m.group(1), "S") if slot_m else "S"
        latency = int(lat_m.group(1)) if lat_m else 1
        out[name] = {
            "mnemonic": name,
            "slot": slot,
            "latency": latency,
            "operands": [],
            "resource_mask": parse_resources(block),
            "encoding": parse_encoding(block),
        }
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("aietools_dir", type=Path)
    ap.add_argument("--out", type=Path, default=Path("isa.json"))
    args = ap.parse_args(argv)

    if not args.aietools_dir.is_dir():
        print(f"not a dir: {args.aietools_dir}", file=sys.stderr)
        return 2

    all_instrs: dict[str, dict] = {}
    for f in args.aietools_dir.rglob("*.chessmm"):
        all_instrs.update(parse_file(f))

    args.out.write_text(json.dumps({"instrs": all_instrs}, indent=2))
    print(f"wrote {len(all_instrs)} instructions to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
