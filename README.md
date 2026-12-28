# aie2p-cg

Open xchesscc-replacement for AMD XDNA-2 (AIE2P).
Takes LLVM-IR after mlir-aie lowering, emits dense 4-slot VLIW packets.

## Slots
- `s` scalar ALU
- `b` branch / memory
- `x` vector
- `m` matrix / MAC

## Layers (one crate each)
| Crate | Job |
|-------|-----|
| aie2p-isa | ISA table: slot, latency, resources, encoding |
| aie2p-sched | List + modulo scheduler |
| aie2p-regalloc | Bank-aware allocator (AM/BM/X/Y/Z) |
| aie2p-enc | 128-bit packet encoder |
| aie2p-elf | AIE2P ELF emitter |
| aie2p-cg | CLI driver, aiecc.py drop-in |

## Status
Stage 0 skeleton. Nothing compiles to an XCLBIN yet.
Next: `tools/extract_chessmm.py` feeds `isa.json` into `aie2p-isa`.

## Build
```
cargo build
```

## Roadmap
0. ISA table from .chessmm      [in progress]
1. List scheduler, passthrough_4k parity with Peano
2. Modulo scheduler, dense MAC loop
3. Bank-aware regalloc, Qwen-QKV without spills
4. --xchesscc drop-in in aiecc.py
