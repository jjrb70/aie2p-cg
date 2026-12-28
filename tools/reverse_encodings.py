#!/usr/bin/env python3
"""Reverse-engineer AIE2P instruction encodings from Peano-generated
disassemblies.

Reads reference/*.asm (produced by `llvm-objdump -d`), parses each
16-byte VLIW packet, and for every non-nop slot op records the full
packet bytes plus the bit mask of positions that differ from the
golden empty packet. Multiple samples of the same opcode narrow the
operand-independent opcode bits by bit-intersection.

Writes reference/encodings.json keyed by stripped mnemonic prefix
(without operand text), with:
    samples       : list of {bytes_hex, args, source, offset}
    constant_mask : bits identical across all samples (opcode bits)
    constant_bits : values of the constant bits (opcode value)
    slot          : inferred from position in the slot list

Shorter packets (6/10 bytes) are skipped because slot positions are
not yet mapped onto variable-length encodings.
"""
from __future__ import annotations
import json
import re
import sys
from pathlib import Path

EMPTY_PACKET = bytes([
    0xe1, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x5b, 0x01, 0x20, 0x00, 0x00, 0x00, 0x00,
])
assert len(EMPTY_PACKET) == 16, f"wrong length {len(EMPTY_PACKET)}"

# Order of slots in the semicolon-separated mnemonic list that llvm-objdump
# prints for a full 16-byte packet. `xm` is the combined nop for X and M idle.
SLOT_ORDER = ["A", "B", "S", "X", "M", "V"]
NOP_MNEMS = {"nopa": "A", "nopb": "B", "nops": "S", "nopx": "X",
             "nopm": "M", "nopv": "V", "nopxm": "XM"}

LINE_RE = re.compile(r"^\s*([0-9a-f]+):\s+((?:[0-9a-f]{2}\s+)+)\s*(.*)$")


def parse_line(line: str) -> tuple[int, bytes, str] | None:
    m = LINE_RE.match(line)
    if not m:
        return None
    off = int(m.group(1), 16)
    hexes = m.group(2).split()
    # Keep every valid packet length Peano emits (2/4/6/8/12/14/16).
    if len(hexes) not in (2, 4, 6, 8, 10, 12, 14, 16):
        return None
    b = bytes(int(h, 16) for h in hexes)
    asm = m.group(3).strip()
    return off, b, asm


def split_slots(asm: str) -> list[tuple[str, str]]:
    """Return [(mnem_head, rest), ...] in packet order, nops included."""
    out = []
    for raw in asm.split(";"):
        raw = raw.strip()
        if not raw:
            continue
        parts = raw.split(None, 1)
        head = parts[0]
        rest = parts[1] if len(parts) > 1 else ""
        out.append((head, rest))
    return out


def process_file(path: Path, acc: dict) -> int:
    count = 0
    for line in path.read_text(errors="replace").splitlines():
        parsed = parse_line(line)
        if not parsed:
            continue
        off, pkt, asm = parsed
        slots = split_slots(asm)
        if len(pkt) < 16:
            pkt = pkt + EMPTY_PACKET[len(pkt):]
        pkt_len_class = f"L{len(parsed[1])}"
        # nopxm is a single disassembler entry that covers BOTH X and M
        # slots. Expand it so the position index tracks true slot order.
        slot_idx = 0
        for head, rest in slots:
            if head == "nopxm":
                slot_idx += 2
                continue
            if head in NOP_MNEMS:
                slot_idx += 1
                continue
            slot = SLOT_ORDER[slot_idx] if slot_idx < len(SLOT_ORDER) else "?"
            entry = acc.setdefault(head, {"slot": slot, "samples": []})
            entry["samples"].append({
                "bytes_hex": pkt.hex(),
                "args": rest,
                "source": path.name,
                "offset": off,
                "pkt_len": pkt_len_class,
            })
            count += 1
            slot_idx += 1
    return count


def finalize(acc: dict) -> dict:
    for mnem, info in acc.items():
        samples = [bytes.fromhex(s["bytes_hex"]) for s in info["samples"]]
        if not samples:
            continue
        # Full first-sample XOR with empty: this preserves every bit the
        # opcode actually encodes (including operand bits for that sample).
        # The narrower const-bits form is still computed below for analysis
        # but is not what the Rust encoder consumes.
        first = samples[0]
        delta_from_empty = bytes(first[i] ^ EMPTY_PACKET[i] for i in range(16))
        constant_mask = bytearray(0xff for _ in range(16))
        for s in samples[1:]:
            for i in range(16):
                constant_mask[i] &= ~(first[i] ^ s[i]) & 0xff
        constant_bits = bytes(first[i] & constant_mask[i] for i in range(16))
        info["sample_count"] = len(samples)
        info["constant_mask"] = constant_mask.hex()
        info["constant_bits"] = constant_bits.hex()
        info["delta_from_empty"] = delta_from_empty.hex()
    return acc


def main(argv: list[str]) -> int:
    ref_dir = Path(argv[1]) if len(argv) > 1 else Path(__file__).parent.parent / "reference"
    out = ref_dir / "encodings.json"
    acc: dict = {}
    total = 0
    for asm in sorted(ref_dir.glob("*.asm")):
        n = process_file(asm, acc)
        print(f"  {asm.name}: {n} slot samples")
        total += n
    finalize(acc)
    out.write_text(json.dumps(acc, indent=2, sort_keys=True))
    print(f"wrote {out} with {len(acc)} unique opcodes, {total} samples")
    multi = sum(1 for v in acc.values() if v["sample_count"] > 1)
    print(f"  {multi} opcodes have ≥2 samples (bit-intersection meaningful)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
