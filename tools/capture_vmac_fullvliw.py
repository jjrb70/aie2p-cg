#!/usr/bin/env python3
"""Capture every full-VLIW vmac.f packet (packet_len >= 12) in
reference/peano_asm/ as a fixture for the S12 full-VLIW extension.

While `tools/capture_matmul_vmac.py` walks all vmac.f packets and
buckets by (coissued_mnems, packet_len), this tool zooms in on the
12/14/16-byte "full VLIW" forms that layer additional VLIW slots
(vlda, vldb, nopa, nopb, nops, nopx, mova, movs, padda, ...) on top
of the vmac + broadcast half-packet pair that `aie2p-fe` already
encodes.

For every such packet the tool records:
  - the byte sequence (hex + length),
  - the ordered list of VLIW slot pieces (mnemonic + operand text),
  - the file + offset it was read from.

Packets are then grouped by (ordered_slot_mnems, packet_len) so each
"shape" is addressable even when a sample-count of 1 makes XOR-mask
derivation useless.

Output: reference/fixtures_vmac_fullvliw.json

Isolated: reads only reference/peano_asm/, writes only --out. Invoke
with `python3 -I tools/capture_vmac_fullvliw.py`.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

LINE_RE = re.compile(
    r"^\s*(?P<off>[0-9a-fA-F]+):\s+"
    r"(?P<hex>(?:[0-9a-fA-F]{2}\s+)+?)"
    r"\s+(?P<text>\S.*)$"
)
TARGET = "vmac.f"
MIN_LEN = 12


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
        default=Path("reference/fixtures_vmac_fullvliw.json"),
    )
    opts = ap.parse_args()

    if not opts.asm_dir.is_dir():
        print(f"error: {opts.asm_dir} not found")
        return 2

    # key = (tuple(slot_mnems_in_order), packet_len)
    groups: dict[tuple, list[dict]] = defaultdict(list)

    for asm in sorted(opts.asm_dir.glob("*.asm")):
        for p in iter_packets(asm):
            if TARGET not in p["mnems"]:
                continue
            if len(p["bytes"]) < MIN_LEN:
                continue
            key = (tuple(p["mnems"]), len(p["bytes"]))
            groups[key].append(
                {
                    "bytes_hex": p["bytes"].hex(),
                    "slots": p["pieces"],
                    "source": f"{asm.name}@0x{p['offset']:x}",
                }
            )

    variants = []
    for (mnems, plen), samples in sorted(
        groups.items(), key=lambda kv: (kv[0][1], kv[0][0])
    ):
        unique_bytes = sorted({s["bytes_hex"] for s in samples})
        variants.append(
            {
                "slot_mnems": list(mnems),
                "packet_len": plen,
                "sample_count": len(samples),
                "unique_byte_sequences": len(unique_bytes),
                "samples": samples,
            }
        )

    opts.out.write_text(
        json.dumps(
            {
                "total_full_vliw_vmac_packets": sum(
                    v["sample_count"] for v in variants
                ),
                "variant_count": len(variants),
                "variants": variants,
            },
            indent=2,
        )
    )
    print(
        f"wrote {opts.out}: {sum(v['sample_count'] for v in variants)} "
        f"full-VLIW vmac packets across {len(variants)} variants"
    )
    for v in variants:
        print(
            f"  len={v['packet_len']:>2d}  n={v['sample_count']}  "
            f"uniq={v['unique_byte_sequences']}  slots={','.join(v['slot_mnems'])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
