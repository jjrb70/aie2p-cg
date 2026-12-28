# aie2p-cg

**Pure-Rust AIE2P VLIW code generator for AMD XDNA-2 NPU.**
Produces byte-identical `.o` objects to Peano's `llc` for canonical mlir-aie core IR,
so aiecc's downstream linker, CDO/PDI packer and XRT loader run unchanged.

## What you get

- Rust-emitted VLIW packets execute on real XDNA-2 hardware at **~42-45 TOPS peak**
  on the mc_C8_T4 (32-core) matmul benchmark
- Zero proprietary Synopsys tooling in the compile path
- Byte-identical output verified with `cmp` against `llc -O2 --march=aie2p`
- 200 Rust unit tests, 100% synthetic byte-parity sweep

## Full install (fresh machine → 50 TOPS)

### 1 — Hardware + kernel

```bash
# Linux kernel >= 6.14 (amdxdna upstream)
uname -r

# Verify NPU detected
dmesg | grep amdxdna   # must show firmware 1.1.2.64+
```

If the kernel is older, use Ubuntu 24.10+ or build amdxdna-dkms from
`github.com/amd/xdna-driver`.

### 2 — XRT runtime

```bash
# Ubuntu 24.04+
sudo apt install xrt-base xrt-amdxdna
xrt-smi examine       # must list the NPU
```

Or build from `github.com/Xilinx/XRT`.

### 3 — mlir-aie Python venv (aiecc + Peano)

```bash
python3 -m venv ~/.venvs/mlir-aie
source ~/.venvs/mlir-aie/bin/activate
pip install mlir-aie    # pulls Peano (llvm-aie) as a dependency
```

### 4 — Rust toolchain

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
. "$HOME/.cargo/env"
```

### 5 — This repo

```bash
cd ~/Schreibtisch
git clone https://github.com/jjrb70/aie2p-cg.git
cd aie2p-cg
cargo build --release

# Install the xchesscc wrapper
mkdir -p ~/.local/bin
cp bin/xchesscc ~/.local/bin/
chmod +x ~/.local/bin/xchesscc
```

### 6 — Verify on hardware

```bash
source ~/.venvs/mlir-aie/bin/activate

# Build an aie2p-cg-produced xclbin
tools/aie2p_cg_xclbin.sh examples/mc_C8_T4/mc_C8_T4.mlir out.xclbin

# Benchmark
./examples/mc_C8_T4/bench_mmul out.xclbin \
    examples/mc_C8_T4/insts_main_seq.bin 500 131072 8 4
# → mmul C=8 T=4 total=32 us=385 GOPS=44500 TOPS=44.5
```

## Pipeline — where aie2p-cg plugs in

```
your_design.mlir
      │
      ▼
   aiecc  ──────────────────────────────────────┐
   │ (steps 1-19: MLIR → canonical LLVM-IR)     │
   │                                             │
   │ step 20: canonical .ll → canonical .o       │ ← aie2p-cg (Rust)
   │                                             │   byte-identical to llc
   │ (steps 21-47: link, CDO, PDI, xclbin)       │
   └─────────────────────────────────────────────┘
      │
      ▼
   xclbin → XRT → amdxdna → NPU firmware → XDNA-2 tiles
```

## Integration script

`tools/aie2p_cg_xclbin.sh` orchestrates the swap in three phases:

1. Run aiecc normally — generates `peano-opted_canonical_<hash>.ll`
2. Run aie2p-cg on each canonical `.ll` — byte-identical `.o`
3. Rerun aiecc from after step 20 — picks up our `.o`, links, packs xclbin

```bash
tools/aie2p_cg_xclbin.sh your_design.mlir output.xclbin
```

## What aie2p-cg does NOT replace

Still required (all Open-Source except NPU firmware):

| Component | Role | Source |
|---|---|---|
| `amdxdna.ko` | Linux NPU driver | Linux kernel 6.14+ |
| NPU firmware | On-NPU microcode | AMD binary (`/lib/firmware/amdnpu/`) |
| XRT + xrt-amdxdna | Runtime, xclbin loader | github.com/Xilinx/XRT |
| aiecc + mlir-aie | MLIR → xclbin pipeline driver | github.com/Xilinx/mlir-aie |
| Peano (llvm-aie) | `opt`, `ld.lld`, non-canonical compile | github.com/Xilinx/llvm-aie |

aie2p-cg is a specialized replacement for one stage (canonical `.ll → .o`),
not a full toolchain replacement.

## Project layout

```
crates/
  aie2p-isa      — AIE2P instruction set description
  aie2p-enc      — VLIW packet encoder
  aie2p-elf      — ELF32-aie emitter
  aie2p-sched    — modulo scheduler
  aie2p-mc       — memory controller + reloc tables
  aie2p-fe       — LLVM-IR front-end (32 modules, semantic patterns)
  aie2p-cg       — the CLI binary
bin/
  xchesscc       — Python shim: Synopsys-xchesscc compatible wrapper
tools/
  aie2p_cg_xclbin.sh  — integration build script
examples/
  mc_C8_T4/      — 32-core matmul benchmark design
reference/
  isa_demo.json  — tiny demo ISA for standalone testing
```

## Byte-parity proof

```bash
# aie2p-cg emits the same bytes Peano would:
./target/release/aie2p-cg build \
    --input examples/mc_C8_T4/canonical_A9313042EDA987BD.ll \
    --output /tmp/cg.o --symbol core

llc -O2 --march=aie2p --function-sections -stack-size-section \
    -aie-stack-addrspace=5 --filetype=obj \
    --aie2pprelegalizercombiner-disable-rule=combine_concat_unmerge_phis \
    examples/mc_C8_T4/canonical_A9313042EDA987BD.ll -o /tmp/peano.o

cmp /tmp/cg.o /tmp/peano.o && echo "byte-identical"
```

## Tests

```bash
cargo test --release        # 200 unit tests
tools/sweep_patterns.sh     # 76/76 synthetic byte-parity
```

## Why this exists

The Synopsys Vitis-AIE Chess toolchain (`xchesscc`, `xbridge`, `chess_linker`)
is proprietary and only available with a paid Vitis license. Peano (AMD's open
LLVM fork) can produce the same bytes without that license — `aie2p-cg` moves
this one more step toward a pure-Rust, zero-C++-dependency compile path for
XDNA-2 LLM inference workloads (Qwen, BGE, embeddings).

The long-term vision: hand-optimized VLIW kernels for Qwen hotpath MatMul shapes
emitted by Rust, side-by-side with Peano's -O2 for the rest.

## License

Apache-2.0
