#!/usr/bin/env python3
"""Capture every vmac.f VLIW packet in reference/peano_asm/ as fixture
for the S12 "matmul-slot pair" template schema.

Every vmac.f in Peano output is a half-packet co-issued with a broadcast
(vextbcst.128 or vextbcstshfl.64). The template class in aie2p-fe
therefore has to match a PAIR (vmac + broadcast) and emit the paired
VLIW. This tool enumerates all such pairs so S12 can design the schema
on real data instead of guesswork.

Output: reference/fixtures_matmul_vmac.json with
  - buckets:         (coissued_mnems, packet_len) -> count
  - unique_packets:  per unique byte-sequence, up to 5 source references

Isolated: reads only reference/peano_asm/, writes only --out. Invoke
with `python3 -I tools/capture_matmul_vmac.py`.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from collections import Counter

LINE_RE = re.compile(
    r"^\s*(?P<off>[0-9a-fA-F]+):\s+"
    r"(?P<hex>(?:[0-9a-fA-F]{2}\s+)+?)"
    r"\s+(?P<text>\S.*)$"
)
TARGET = "vmac.f"


def iter_packets(asm_path: Path):
    for line in asm_path.read_text(errors="replace").splitlines():
        m = LINE_RE.match(line)
        if not m:
            continue
        text = m.group("text").strip()
        if text.startswith("<") or text.startswith("."):
            continue
        hex_tokens = m.group("hex").split()
        try:
            bs = bytes(int(h, 16) for h in hex_tokens)
        except ValueError:
            continue
        pieces = [p.strip() for p in text.split(";") if p.strip()]
        mnems = [p.split()[0] for p in pieces]
        yield {
            "offset": int(m.group("off"), 16),
            "bytes": bs,
            "mnems": mnems,
            "pieces": pieces,
        }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asm-dir", type=Path, default=Path("reference/peano_asm"))
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("reference/fixtures_matmul_vmac.json"),
    )
    opts = ap.parse_args()

    if not opts.asm_dir.is_dir():
        print(f"error: {opts.asm_dir} not found", end="\n")
        return 2

    bucket: Counter = Counter()
    unique: dict[bytes, dict] = {}

    for asm in sorted(opts.asm_dir.glob("*.asm")):
        for p in iter_packets(asm):
            if TARGET not in p["mnems"]:
                continue
            coissued = tuple(m for m in p["mnems"] if m != TARGET)
            key = (coissued, len(p["bytes"]))
            bucket[key] += 1
            b = bytes(p["bytes"])
            info = unique.setdefault(
                b,
                {
                    "bytes_hex": b.hex(),
                    "len": len(b),
                    "mnems": p["mnems"],
                    "pieces": p["pieces"],
                    "sources": [],
                },
            )
            if len(info["sources"]) < 5:
                info["sources"].append(f"{asm.name}@0x{p['offset']:x}")

    out_buckets = [
        {
            "coissued": list(k[0]),
            "packet_len": k[1],
            "count": v,
        }
        for k, v in sorted(bucket.items(), key=lambda x: -x[1])
    ]

    opts.out.write_text(
        json.dumps(
            {
                "total_vmac_packets": sum(bucket.values()),
                "unique_bytes_count": len(unique),
                "buckets": out_buckets,
                "unique_packets": list(unique.values()),
            },
            indent=2,
        )
    )
    total = sum(bucket.values())
    print(f"wrote {opts.out}: {total} vmac packets, {len(unique)} unique byte-sequences")
    print("top buckets (coissued-mnemonic, packet-length, count):")
    for b in out_buckets[:12]:
        co = ",".join(b["coissued"]) or "(solo)"
        print(f"  len={b['packet_len']:>3d}  n={b['count']:>4d}  coissued={co}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
