#!/usr/bin/env python3
"""Extract real AIE2P builtin names from llvm-aie clang intrinsics headers
and emit an aie2p-isa-compatible isa.json.

Usage:
    python3 tools/extract_intrinsics.py \
        /home/asus/.venvs/mlir-aie/lib/python3.13/site-packages/llvm-aie/lib/clang/23/include/aie2p \
        --out isa.json

Slot assignment is heuristic by containing header, since the real per-opcode
slot is encoded in the (binary) Peano backend. AIE2P has 6 VLIW slots,
confirmed by llvm-objdump nop names (nopa, nopb, nops, nopx, nopm, nopv):
    A  address  - mova; heuristic bucket, not populated from intrinsics
    B  scalar-B - ldst, fifo (streams), upd_ext, addr
    S  scalar-S - locks, scalar, set_mode, undef, enums
    X  vector   - vadd, cnvf2f, nlf*, scl2vec, srs, ups, addlog
    M  MAC      - vmult (mul/mac/msc), aie_api_compat
    V  vmov/misc - (not reliably inferable from headers)

Latency defaults to 1 and resource_mask to (1 << slot). The real timings
sit in the Peano backend; we validate by diffing our encoded packets
against llvm-objdump on reference Peano objects (see reference/).
"""
from __future__ import annotations
import argparse
import json
import re
from collections import Counter
from pathlib import Path

SLOT_BY_HEADER = {
    "aie2p_locks.h":            "S",
    "aie2p_scalar.h":           "S",
    "aie2p_set_mode.h":         "S",
    "aie2p_undef.h":            "S",
    "aie2p_enums.h":            "S",
    "aie2p_ldst.h":             "B",
    "aie2p_streams.h":          "B",
    "aie2p_upd_ext.h":          "B",
    "aie2p_addr.h":             "B",
    "aie2p_vadd.h":             "X",
    "aie2p_cnvf2f.h":           "X",
    "aie2p_nlf.h":              "X",
    "aie2p_nlf_vector.h":       "X",
    "aie2p_scl2vec.h":          "X",
    "aie2p_srs.h":              "X",
    "aie2p_ups.h":              "X",
    "aie2p_addlog.h":           "X",
    "aie2p_vmult.h":            "M",
    "aie2p_aie_api_compat.h":   "M",
}

BUILTIN_RE = re.compile(r"__builtin_aie2p_[A-Za-z0-9_]+")


def extract(dir_path: Path) -> dict:
    instrs: dict[str, dict] = {}
    seen_by_file: Counter[str] = Counter()
    # Scan both the aie2p/ subdirectory and the sibling aie2pintrin.h which
    # holds top-level builtins (event, done, get_cycles, read_tm, ...).
    headers = sorted(dir_path.glob("aie2p_*.h"))
    parent_header = dir_path.parent / "aie2pintrin.h"
    if parent_header.exists():
        headers.append(parent_header)
    for h in headers:
        slot = SLOT_BY_HEADER.get(h.name, "S")
        text = h.read_text(errors="replace")
        for name in BUILTIN_RE.findall(text):
            if name in instrs:
                continue
            mnem = name.removeprefix("__builtin_aie2p_")
            instrs[name] = {
                "mnemonic": name,
                "slot": slot,
                "latency": 1,
                "operands": [],
                "resource_mask": 1 << "ABSXMV".index(slot),
                "encoding": [],
                "short_name": mnem,
            }
            seen_by_file[h.name] += 1
    return {"instrs": instrs, "_source_counts": dict(seen_by_file)}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("header_dir", type=Path)
    ap.add_argument("--out", type=Path, default=Path("isa.json"))
    args = ap.parse_args(argv)
    if not args.header_dir.is_dir():
        print(f"not a dir: {args.header_dir}")
        return 2
    data = extract(args.header_dir)
    args.out.write_text(json.dumps(data, indent=2))
    counts = data.pop("_source_counts")
    slots = Counter(i["slot"] for i in data["instrs"].values())
    print(f"wrote {len(data['instrs'])} intrinsics to {args.out}")
    print(f"slot distribution: {dict(slots)}")
    print(f"headers scanned: {len(counts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(__import__("sys").argv[1:]))
