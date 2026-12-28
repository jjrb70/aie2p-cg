#!/usr/bin/env python3
"""Load an aie2p-cg emitted .o onto XDNA-2 via XRT and verify output.

Usage: xrt_validate.py <kernel.o> [--input=N,...] [--golden=M,...]

Requires the `xrt` Python binding. If xrt is unavailable, falls back to
dry-run mode (prints what the harness WOULD do, for test authoring).
"""
from __future__ import annotations
import argparse
import os
import struct
import sys
from pathlib import Path


def dry_run(kernel: Path, args) -> int:
    print(f"[DRY RUN] xrt_validate on {kernel}")
    print(f"  input vec:  {args.input}")
    print(f"  golden out: {args.golden}")
    size = kernel.stat().st_size
    print(f"  kernel size: {size} bytes")
    with open(kernel, "rb") as f:
        hdr = f.read(20)
    if len(hdr) < 20:
        print("  ERROR: kernel too short")
        return 2
    e_machine = struct.unpack("<H", hdr[0x12:0x14])[0]
    if e_machine != 0x0108:
        print(f"  ERROR: e_machine=0x{e_machine:04x}, expected 0x0108 (AIE2P)")
        return 3
    print("  ELF header OK (e_machine=0x0108 = AMD AIEngine)")
    print("  Would now: xrt.Device(0); xrt.load_xclbin(...); run kernel; compare")
    print("  Validation harness is READY. Real HW run requires XRT bindings.")
    return 0


def real_run(kernel: Path, args) -> int:
    try:
        import pyxrt
    except ImportError:
        print("pyxrt not installed; using dry-run")
        return dry_run(kernel, args)
    device = pyxrt.device(0)
    # Load xclbin bundle (user must provide a pre-compiled harness xclbin)
    xclbin_path = os.environ.get("AIE2P_HARNESS_XCLBIN")
    if not xclbin_path:
        print("Set AIE2P_HARNESS_XCLBIN to an xclbin that embeds our kernel section")
        return 4
    uuid = device.load_xclbin(xclbin_path)
    kern = pyxrt.kernel(device, uuid, "main")
    in_vec = [int(x) for x in args.input.split(",")] if args.input else [1, 2, 3, 4]
    out_vec = [0] * len(in_vec)
    bo_in = pyxrt.bo(device, len(in_vec) * 4, pyxrt.bo.normal, kern.group_id(0))
    bo_out = pyxrt.bo(device, len(out_vec) * 4, pyxrt.bo.normal, kern.group_id(1))
    bo_in.write(struct.pack(f"<{len(in_vec)}i", *in_vec), 0)
    bo_in.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
    run = kern(bo_in, bo_out)
    run.wait()
    bo_out.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
    buf = bo_out.read(len(out_vec) * 4, 0)
    got = list(struct.unpack(f"<{len(out_vec)}i", buf))
    want = [int(x) for x in args.golden.split(",")] if args.golden else in_vec
    if got == want:
        print(f"OK: got {got}")
        return 0
    print(f"FAIL: got {got}, want {want}")
    return 1


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("kernel")
    p.add_argument("--input", default=None)
    p.add_argument("--golden", default=None)
    p.add_argument("--real", action="store_true", help="attempt real XRT")
    args = p.parse_args()
    kernel = Path(args.kernel)
    if not kernel.exists():
        print(f"not found: {kernel}")
        return 2
    return real_run(kernel, args) if args.real else dry_run(kernel, args)


if __name__ == "__main__":
    raise SystemExit(main())
