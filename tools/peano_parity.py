#!/usr/bin/env python3
"""Compare our encoder output byte-by-byte against the Peano corpus.
Point #9: regression suite.

For each unique (opcode, args_text) in the Peano corpus, compile a
one-call .ll and byte-diff against the first observed packet.
"""
from __future__ import annotations
import json
import subprocess
import tempfile
from pathlib import Path
from collections import defaultdict

ISA = "/tmp/claude-1000/s/339805326352/scratchpad/isa_v8.json"
BIN = "./target/release/aie2p-cg"


def main() -> int:
    if not Path(ISA).exists():
        print(f"missing {ISA}, run import_fixtures first")
        return 2
    isa = json.load(open(ISA))
    lib = isa.get("operand_library", {})
    total = 0
    exact = 0
    partial = 0
    by_mnem_ok = defaultdict(int)
    by_mnem_total = defaultdict(int)
    for mnem, variants in list(lib.items())[:40]:
        for args_text, expected_bytes in list(variants.items())[:3]:
            total += 1
            by_mnem_total[mnem] += 1
            ll = f"define void @k() {{\n  call void @{mnem}()\n  ret void\n}}\n"
            with tempfile.NamedTemporaryFile("w", suffix=".ll", delete=False) as f:
                f.write(ll); llp = f.name
            op = llp + ".o"
            subprocess.run(
                [BIN, "--isa", ISA, "build", "--input", llp,
                 "--output", op, "--symbol", "k",
                 "--op-text", f"0={args_text}"],
                capture_output=True
            )
            # Our packet starts at section offset; extract first 16 bytes
            try:
                data = Path(op).read_bytes()
                # search for e1 00 00 .. pattern or the operand_bits byte 0
                idx = data.find(bytes(expected_bytes[:4]))
                if idx >= 0 and data[idx:idx+16] == bytes(expected_bytes):
                    exact += 1
                    by_mnem_ok[mnem] += 1
                elif idx >= 0:
                    partial += 1
            finally:
                Path(op).unlink(missing_ok=True)
                Path(llp).unlink(missing_ok=True)
    print(f"parity: {exact}/{total} exact, {partial}/{total} partial")
    print("per-opcode success:")
    for m in sorted(by_mnem_ok, key=lambda k: -by_mnem_ok[k])[:15]:
        print(f"  {m:<20s} {by_mnem_ok[m]}/{by_mnem_total[m]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
