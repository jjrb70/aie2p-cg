#!/usr/bin/env python3
"""Capture per-mnemonic XOR-delta fixtures for BGE-attn-out from a Peano
.asm / .o reference pair.

The .asm files under reference/ are `llvm-objdump -d --triple=aie2` output:
each non-blank body line is

    OFFSET: HEX HEX ...    MNEM1 args; MNEM2 args; ...

which is ONE VLIW packet whose length in bytes equals the number of hex
groups printed. The matching .o holds the exact same bytes in its
`.text.*` section starting at the ELF section file-offset.

For each target mnemonic (vlda, vldb, vmac.f, padda, vst) this tool picks
the cleanest sample it finds in the .asm — strictly a single-mnemonic
(single-slot) packet of minimum length — and emits its `delta_from_empty`
against the Peano baseline empty packet. The resulting
`reference/fixtures_bge.json` can be loaded by `aie2p-cg smoke-s9
--fixtures ...` to populate `IsaTable.fixtures` before
`MultiSlotEncoder::new`.

Running isolated: this script lives at tools/capture_fixtures.py and
reads only files under reference/. It does not import anything from the
project; invoke with `python3 -I tools/capture_fixtures.py ...` when
running against untrusted inputs.
"""
from __future__ import annotations

import argparse
import json
import re
import struct
from pathlib import Path
from typing import Iterable

EMPTY_PACKET = bytes([
    0xe1, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x5b, 0x01, 0x20, 0x00, 0x00, 0x00, 0x00,
])

# Mnemonics that are no-ops in some slot. Peano prints them in otherwise
# empty packets; we treat them as "not real content" when choosing a
# single-slot sample.
NOP_MNEMONICS = {
    "nop", "nopa", "nopb", "nops", "nopx", "nopm", "nopv", "nopxm",
}

# Canonical slot per target mnemonic, taken from reference/encodings.json's
# `slot` field (which Peano itself labels by watching which slot bits move
# when the mnemonic is present).
CANONICAL_SLOT = {
    "vlda": "A",
    "vldb": "B",
    "vmac.f": "V",
    "padda": "A",
    "vst": "A",
}

# Regex for one disassembly body line. Hex groups are captured as one blob;
# the trailing text (after the whitespace gap) is the mnemonic list.
LINE_RE = re.compile(
    r"^\s*(?P<off>[0-9a-fA-F]+):\s+"
    r"(?P<hex>(?:[0-9a-fA-F]{2}\s+)+?)"
    r"\s+(?P<text>\S.*)$"
)


def parse_asm(asm_path: Path) -> list[dict]:
    """Return a list of packet records: {offset, bytes, mnems, text}."""
    packets: list[dict] = []
    for line in asm_path.read_text().splitlines():
        m = LINE_RE.match(line)
        if not m:
            continue
        text = m.group("text").strip()
        # Skip the header "<label>:" lines and section titles. They do
        # contain an offset-like prefix but no hex-bytes gap so LINE_RE
        # mostly rejects them; this is a belt-and-braces check.
        if text.startswith("<") or text.startswith("."):
            continue
        hex_tokens = m.group("hex").split()
        try:
            bs = bytes(int(h, 16) for h in hex_tokens)
        except ValueError:
            continue
        # Each `;`-separated piece is one slot's mnemonic. Strip leading
        # whitespace and take the first token as the opcode name.
        mnems: list[str] = []
        for piece in text.split(";"):
            piece = piece.strip()
            if not piece:
                continue
            tok = piece.split()[0]
            mnems.append(tok)
        packets.append({
            "offset": int(m.group("off"), 16),
            "bytes": bs,
            "mnems": mnems,
            "text": text,
        })
    return packets


def find_text_offset(obj_path: Path) -> int:
    """Locate the `.text.<name>` section's file offset by parsing the
    ELF32 header + section table. Returns 0 if no section is found (the
    caller can then fall back to anchoring on the first packet's bytes).
    """
    data = obj_path.read_bytes()
    if data[:4] != b"\x7fELF":
        return 0
    # ELF32 header: e_shoff(u32)@32, e_shentsize(u16)@46,
    # e_shnum(u16)@48, e_shstrndx(u16)@50.
    e_shoff, = struct.unpack_from("<I", data, 32)
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(
        "<HHH", data, 46
    )
    # Section header entry: sh_name@0, sh_type@4, sh_flags@8, sh_addr@12,
    # sh_offset@16, sh_size@20, ...
    def sh(i: int) -> tuple[int, int, int, int]:
        off = e_shoff + i * e_shentsize
        sh_name, sh_type, _flags, _addr, sh_offset, sh_size = struct.unpack_from(
            "<IIIIII", data, off
        )
        return sh_name, sh_type, sh_offset, sh_size

    strtab_name, strtab_type, strtab_offset, strtab_size = sh(e_shstrndx)
    strtab = data[strtab_offset:strtab_offset + strtab_size]

    def sname(name_off: int) -> str:
        end = strtab.find(b"\x00", name_off)
        return strtab[name_off:end].decode("ascii", "replace")

    for i in range(e_shnum):
        n, _t, off, _sz = sh(i)
        if sname(n).startswith(".text"):
            return off
    return 0


def validate_bytes(packets: list[dict], obj_path: Path) -> bool:
    """Confirm each parsed .asm packet's bytes match the .o at the
    section's file-offset + packet-offset."""
    text_off = find_text_offset(obj_path)
    if text_off == 0:
        return False
    data = obj_path.read_bytes()
    for p in packets[:32]:  # sampling is enough; .asm is objdump of same .o
        start = text_off + p["offset"]
        got = data[start:start + len(p["bytes"])]
        if got != p["bytes"]:
            return False
    return True


def pad_to_16(bs: bytes) -> bytes:
    if len(bs) >= 16:
        return bs[:16]
    return bs + bytes(16 - len(bs))


def xor16(a: bytes, b: bytes) -> bytes:
    return bytes(x ^ y for x, y in zip(a, b))


def pick_sample(packets: Iterable[dict], target: str) -> dict | None:
    """Pick the cleanest packet for `target`: (1) prefer single-mnemonic
    packets (just target + nops); (2) among those prefer the shortest
    (lower chance of unrelated-slot bits leaking in); (3) fall back to
    any packet containing target."""
    def key(p: dict) -> tuple[int, int, int]:
        others = [m for m in p["mnems"] if m != target and m not in NOP_MNEMONICS]
        return (len(others), len(p["bytes"]), p["offset"])

    hits = [p for p in packets if target in p["mnems"]]
    if not hits:
        return None
    hits.sort(key=key)
    return hits[0]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--asm",
        type=Path,
        default=Path("reference/bf16_tune_matmul_bf16_f32_0a377372.asm"),
        help="llvm-objdump .asm reference for the kernel we're mining.",
    )
    ap.add_argument(
        "--obj",
        type=Path,
        default=Path(
            "reference/peano_bulk/bf16_tune_matmul_bf16_f32_0a377372.o"
        ),
        help="Matching .o — bytes are cross-checked against the .asm.",
    )
    ap.add_argument(
        "--extra-asm",
        type=Path,
        nargs="*",
        default=[],
        help="Extra .asm files to widen the sample pool when the primary "
        "reference lacks a clean single-slot sample.",
    )
    ap.add_argument(
        "--mnems",
        nargs="*",
        default=list(CANONICAL_SLOT.keys()),
        help="Mnemonics to capture (default: BGE-attn-out set).",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("reference/fixtures_bge.json"),
    )
    args = ap.parse_args()

    primary = parse_asm(args.asm)
    byte_ok = validate_bytes(primary, args.obj)
    pool: list[dict] = list(primary)
    for extra in args.extra_asm:
        pool.extend(parse_asm(extra))

    fixtures: dict[str, list[int]] = {}
    sources: dict[str, dict] = {}
    for mnem in args.mnems:
        sample = pick_sample(pool, mnem)
        if sample is None:
            continue
        padded = pad_to_16(sample["bytes"])
        delta = xor16(padded, EMPTY_PACKET)
        fixtures[mnem] = list(delta)
        sources[mnem] = {
            "offset": sample["offset"],
            "pkt_len": len(sample["bytes"]),
            "cooccurring": [m for m in sample["mnems"] if m != mnem],
            "asm_text": sample["text"],
            "sample_hex": padded.hex(),
            "slot": CANONICAL_SLOT.get(mnem, "?"),
        }

    doc = {
        "empty_packet": list(EMPTY_PACKET),
        "fixtures": {m: bytes(v).hex() for m, v in fixtures.items()},
        "sources": sources,
        "reference_asm": str(args.asm),
        "reference_obj": str(args.obj),
        "asm_obj_bytes_match": byte_ok,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2, sort_keys=True))
    print(
        f"wrote {args.out} with {len(fixtures)} fixtures "
        f"(asm_obj_match={byte_ok})"
    )
    for mnem, info in sources.items():
        print(
            f"  {mnem:8s} slot={info['slot']} L{info['pkt_len']:<2d} "
            f"off=0x{info['offset']:x} co={info['cooccurring']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
