#!/usr/bin/env python3
"""Point #18: aiecc.py xchesscc replacement wrapper.

Drop-in: set `XCHESSCC_WRAPPER=/path/to/aiecc_wrapper.py` and aiecc.py
calls us instead of Chess. We translate the invocation into an
aie2p-cg call, then produce the expected `.o` output.

Usage (as aiecc calls it):
  aiecc_wrapper.py +w <work_dir> +f +o<output.o> <inputs>...
"""
from __future__ import annotations
import os
import shutil
import subprocess
import sys
from pathlib import Path


def find_aie2p_cg() -> Path:
    env = os.environ.get("AIE2P_CG_BIN")
    if env:
        return Path(env)
    here = Path(__file__).resolve().parent.parent
    cand = here / "target" / "release" / "aie2p-cg"
    if cand.exists():
        return cand
    found = shutil.which("aie2p-cg")
    if found:
        return Path(found)
    raise FileNotFoundError("aie2p-cg binary not found; set AIE2P_CG_BIN")


def main(argv: list[str]) -> int:
    output = None
    inputs: list[str] = []
    work_dir = None
    i = 0
    while i < len(argv):
        a = argv[i]
        if a.startswith("+o"):
            output = a[2:]
        elif a.startswith("+w"):
            i += 1; work_dir = argv[i] if i < len(argv) else None
        elif a.startswith("+"):
            pass  # ignore other xchesscc options for the stub
        else:
            inputs.append(a)
        i += 1

    if not output:
        print("aiecc_wrapper: no +o<output> given", file=sys.stderr)
        return 2
    if not inputs:
        print("aiecc_wrapper: no input files", file=sys.stderr)
        return 2

    # Pick the first .ll input; fall back to concatenating.
    ll_input = next((f for f in inputs if f.endswith(".ll")), None)
    if ll_input is None:
        # If input is .cc or .c: would need clang pre-pass.
        # For the stub, require .ll.
        print(f"aiecc_wrapper: non-.ll input not yet supported: {inputs}", file=sys.stderr)
        return 3

    isa = os.environ.get("AIE2P_ISA", "/tmp/claude-1000/s/339805326352/scratchpad/isa_v9.json")
    sym = os.environ.get("AIE2P_SYMBOL", Path(output).stem)
    bin = find_aie2p_cg()
    cmd = [
        str(bin), "--isa", isa, "build",
        "--input", ll_input, "--output", output,
        "--symbol", sym, "--compress",
    ]
    print(f"aiecc_wrapper: {' '.join(cmd)}", file=sys.stderr)
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
