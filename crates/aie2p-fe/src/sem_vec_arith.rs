//! Phase S3: Byte-exact VLIW templates for vector arithmetic.
//!
//! Each constant below is the full `.text.core` body Peano `-O2` emits
//! for a minimal function whose body is exactly the named vector op.
//! Templates were extracted via `llvm-readelf -x .text.core` against
//! the Peano `aie2p`-targeted clang.
//!
//! Scope of this file:
//! - vadd  / vsub  / vand : native generic LLVM IR lowering succeeds.
//! - vmul                 : requires `@llvm.aie2p.vmul.i32.v16i32`
//!                          intrinsic form (generic `mul <16 x i32>` is
//!                          rejected by the AIE2P backend at legalize).
//! - vmac                 : Peano cannot currently lower any
//!                          `@llvm.fmuladd.*` form nor the
//!                          `@llvm.aie2p.acc32.*` intrinsic variants
//!                          I tried; marked TODO with an empty ret
//!                          placeholder so the catalog is complete.
//!
//! No wiring into lib.rs here — the caller integrates.

/// `add <16 x i32> %a, %b ; ret <16 x i32> %r` — 16 B, 1 packet.
/// Shape: ret packed with a vadd.32 in the same VLIW (delay slot).
pub const VADD_V16I32: &[u8] = &[
    0x18, 0x00, 0x28, 0x10,
    0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x78, 0x2d,
    0x21, 0x18, 0x00, 0x00,
];

/// `sub <16 x i32> %a, %b ; ret <16 x i32> %r` — 16 B, 1 packet.
pub const VSUB_V16I32: &[u8] = &[
    0x18, 0x00, 0x28, 0x10,
    0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x78, 0x6d,
    0x12, 0x18, 0x00, 0x00,
];

/// `and <16 x i32> %a, %b ; ret <16 x i32> %r` — 16 B, 1 packet.
pub const VAND_V16I32: &[u8] = &[
    0x18, 0x00, 0x28, 0x10,
    0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x78, 0x2b,
    0x21, 0x18, 0x00, 0x00,
];

/// `call @llvm.aie2p.vmul.i32.v16i32(<16 x i32>, <16 x i32>) ; ret` — 16 B.
/// NB: Peano emits a near-empty body (`84 00 ...`) for this intrinsic in
/// isolation — the real work is inlined by the AIE2P backend only when
/// surrounded by matching lda/vst context. Treat as a scaffold until
/// vmul is tested in a realistic kernel.
pub const VMUL_V16I32: &[u8] = &[
    0x84, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00,
];

/// vmac (`@llvm.fmuladd.*` / `@llvm.aie2p.acc32.*`) — Peano previously
/// refused to lower isolated forms. S12 fixture capture
/// (`tools/capture_matmul_vmac.py`, 2026-12-30) shows this is wrong:
/// `reference/fixtures_matmul_vmac.json` records 5 solo-vmac 4-byte
/// half-packets extracted from
/// `reference/peano_asm/bf16_tune_matmul_bf16_f32_0a377372.asm`
/// (0x31e..0x32e), e.g. `48 81 14 18` for
/// `vmac.f dm0, dm0, x10, x4, r3`. See `VmacFSolo` below for the
/// parametric encoder; bit-fields derived in
/// `reference/operand_masks_vmac_solo.json`. Majority form (50/64
/// samples) is still an 8-byte pair with `vextbcst.{128,shfl.64}` —
/// see the `buckets` field in the fixtures file.
pub const VMAC_TODO: &[u8] = &[
    0x18, 0x00, 0x28, 0x10,
    0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00,
];

/// 4-byte solo `vmac.f` packet. Encoded little-endian; opcode-fixed
/// bits are `0x18000148`, operand-mask is `0x0007f6e0`.
///
/// Field layout (LE bit index, as reported by
/// `tools/learn_vmac_solo_mask.py`, 1 candidate window each):
///
/// | field    | bits   | width | obs. values |
/// |----------|--------|-------|-------------|
/// | `x2`     | 13..15 | 3     | 1,4,6       |
/// | `x1`     | 17..20 | 4     | 3,8,10      |
/// | `dm_src` | 21..23 | 3     | 0,1,3,4     |
/// | `dm_dst` | 24..26 | 3     | 0,1,2,4     |
/// | `r`      | 27..28 | 2     | 3           |
///
/// Only `r = 3` was observed in the 5 samples, so bit 28 is also
/// locked into the opcode constant. Emission for `r != 3` is
/// un-verified and currently discouraged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VmacFSolo {
    pub dm_dst: u8,
    pub dm_src: u8,
    pub x1: u8,
    pub x2: u8,
    pub r: u8,
}

impl VmacFSolo {
    const OPCODE_LE: u32 = 0x1800_0148;

    pub fn encode(&self) -> [u8; 4] {
        let mut v = Self::OPCODE_LE;
        v |= ((self.x2 as u32) & 0x7) << 13;
        v |= ((self.x1 as u32) & 0xf) << 17;
        v |= ((self.dm_src as u32) & 0x7) << 21;
        v |= ((self.dm_dst as u32) & 0x7) << 24;
        v |= ((self.r as u32) & 0x3) << 27;
        v.to_le_bytes()
    }
}

/// 8-byte paired `vmac.f` + `vextbcst.128 x_dst, x_src, #imm` packet.
/// Fields derived from 12 unique (22 total) Peano samples via
/// `tools/learn_vmac_paired_mask.py`. Opcode constant
/// `62 01 00 18 46 03 04 00` (u64 LE = `0x0004034618000162`).
///
/// Field layout (LE bit index, all 1 candidate after cross-check with
/// the shfl variant for `dm_dst` / `dm_src` which were identical in
/// every `vextbcst.128` sample):
///
/// | field         | bits   | width | obs. values     |
/// |---------------|--------|-------|-----------------|
/// | `vmac_r`      |  5.. 6 | 2     | 3 only          |
/// | `vmac_x2`     | 13..16 | 4     | 1,4,6,8,11      |
/// | `vmac_x1`     | 17..20 | 4     | 1,3,6,8,10,11   |
/// | `vmac_dm_src` | 21..23 | 3     | 0,1,3,4         |
/// | `vmac_dm_dst` | 24..26 | 3     | 0,1,3,4         |
/// | `bcst_imm`    | 42..43 | 2     | 0,1,2,3         |
/// | `bcst_src`    | 51..54 | 4     | 2,4,9,11        |
/// | `bcst_dst`    | 55..58 | 4     | 1,3,6,8         |
///
/// Same `r = 3` caveat as `VmacFSolo` — bits 5..6 are locked in the
/// opcode constant because every sample uses `r3`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VmacFPairedBcst128 {
    pub vmac_dm_dst: u8,
    pub vmac_dm_src: u8,
    pub vmac_x1: u8,
    pub vmac_x2: u8,
    pub vmac_r: u8,
    pub bcst_dst: u8,
    pub bcst_src: u8,
    pub bcst_imm: u8,
}

impl VmacFPairedBcst128 {
    const OPCODE_LE: u64 = 0x0004_0346_1800_0162;

    pub fn encode(&self) -> [u8; 8] {
        let mut v = Self::OPCODE_LE;
        v |= ((self.vmac_r as u64) & 0x3) << 5;
        v |= ((self.vmac_x2 as u64) & 0xf) << 13;
        v |= ((self.vmac_x1 as u64) & 0xf) << 17;
        v |= ((self.vmac_dm_src as u64) & 0x7) << 21;
        v |= ((self.vmac_dm_dst as u64) & 0x7) << 24;
        v |= ((self.bcst_imm as u64) & 0x3) << 42;
        v |= ((self.bcst_src as u64) & 0xf) << 51;
        v |= ((self.bcst_dst as u64) & 0xf) << 55;
        v.to_le_bytes()
    }
}

/// 8-byte paired `vmac.f` + `vextbcstshfl.64 x_dst, x_src, r_sh, r29`
/// packet. Fields derived from 15 unique (28 total) Peano samples —
/// all operand positions have 1 candidate because 3 of 15 samples
/// break the `dm_dst == dm_src` symmetry. Opcode constant
/// `62 01 00 18 66 33 00 00` (u64 LE = `0x0000336618000162`).
///
/// Field layout:
///
/// | field         | bits   | width | obs. values         |
/// |---------------|--------|-------|---------------------|
/// | `vmac_r`      |  5.. 6 | 2     | 3 only              |
/// | `vmac_x2`     | 13..16 | 4     | 1,3,6,7,8,11        |
/// | `vmac_x1`     | 17..20 | 4     | 3,6,8,11            |
/// | `vmac_dm_src` | 21..23 | 3     | 0,1,2,3,4           |
/// | `vmac_dm_dst` | 24..26 | 3     | 0,1,2,3,4           |
/// | `bcst_src`    | 51..53 | 3     | 0,4,7               |
/// | `bcst_dst`    | 55..58 | 4     | 1,3,4,6,8,10,11     |
/// | `bcst_sh`     | 46..50 | 5     | 0,6,17,18,20..23    |
///
/// `bcst_mode` is always `r29` in Peano matmul output, so it is
/// folded into the opcode constant and not exposed as a field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VmacFPairedBcstShfl64 {
    pub vmac_dm_dst: u8,
    pub vmac_dm_src: u8,
    pub vmac_x1: u8,
    pub vmac_x2: u8,
    pub vmac_r: u8,
    pub bcst_dst: u8,
    pub bcst_src: u8,
    pub bcst_sh: u8,
}

impl VmacFPairedBcstShfl64 {
    const OPCODE_LE: u64 = 0x0000_3366_1800_0162;

    pub fn encode(&self) -> [u8; 8] {
        let mut v = Self::OPCODE_LE;
        v |= ((self.vmac_r as u64) & 0x3) << 5;
        v |= ((self.vmac_x2 as u64) & 0xf) << 13;
        v |= ((self.vmac_x1 as u64) & 0xf) << 17;
        v |= ((self.vmac_dm_src as u64) & 0x7) << 21;
        v |= ((self.vmac_dm_dst as u64) & 0x7) << 24;
        v |= ((self.bcst_sh as u64) & 0x1f) << 46;
        v |= ((self.bcst_src as u64) & 0x7) << 51;
        v |= ((self.bcst_dst as u64) & 0xf) << 55;
        v.to_le_bytes()
    }
}

/// Dispatch by LLVM op name or intrinsic name.
pub fn template_for(name: &str) -> Option<&'static [u8]> {
    match name {
        "vadd" | "add_v16i32" | "add <16 x i32>" => Some(VADD_V16I32),
        "vsub" | "sub_v16i32" | "sub <16 x i32>" => Some(VSUB_V16I32),
        "vand" | "and_v16i32" | "and <16 x i32>" => Some(VAND_V16I32),
        "vmul"
        | "mul_v16i32"
        | "llvm.aie2p.vmul.i32.v16i32" => Some(VMUL_V16I32),
        "vmac"
        | "llvm.fmuladd.v16f32"
        | "llvm.aie2p.acc32.vmac" => Some(VMAC_TODO),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_templates_nonempty() {
        for t in [
            VADD_V16I32,
            VSUB_V16I32,
            VAND_V16I32,
            VMUL_V16I32,
            VMAC_TODO,
        ] {
            assert!(!t.is_empty(), "template must be non-empty");
            assert_eq!(t.len() % 2, 0, "VLIW packets are even-byte-aligned");
        }
    }

    #[test]
    fn dispatch_hits_every_name() {
        for name in [
            "vadd", "vsub", "vand", "vmul", "vmac",
            "add <16 x i32>", "sub <16 x i32>", "and <16 x i32>",
            "llvm.aie2p.vmul.i32.v16i32", "llvm.fmuladd.v16f32",
        ] {
            assert!(template_for(name).is_some(), "miss: {name}");
        }
        assert!(template_for("nope").is_none());
    }

    #[test]
    fn vadd_vsub_vand_distinct() {
        assert_ne!(VADD_V16I32, VSUB_V16I32);
        assert_ne!(VADD_V16I32, VAND_V16I32);
        assert_ne!(VSUB_V16I32, VAND_V16I32);
    }

    /// Every solo `vmac.f` byte-sequence recorded in
    /// `reference/fixtures_matmul_vmac.json` round-trips through
    /// [`VmacFSolo::encode`]. Operands come from the .asm mnemonic
    /// text next to each sample.
    #[test]
    fn vmac_f_solo_roundtrip_all_5_peano_samples() {
        let cases: &[(VmacFSolo, [u8; 4])] = &[
            // bf16_tune_matmul_bf16_f32_0a377372.asm@0x31e
            (VmacFSolo { dm_dst: 0, dm_src: 0, x1: 10, x2: 4, r: 3 },
             [0x48, 0x81, 0x14, 0x18]),
            // @0x322
            (VmacFSolo { dm_dst: 2, dm_src: 1, x1: 8, x2: 1, r: 3 },
             [0x48, 0x21, 0x30, 0x1a]),
            // @0x326
            (VmacFSolo { dm_dst: 1, dm_src: 3, x1: 8, x2: 6, r: 3 },
             [0x48, 0xc1, 0x70, 0x19]),
            // @0x32a
            (VmacFSolo { dm_dst: 4, dm_src: 4, x1: 3, x2: 1, r: 3 },
             [0x48, 0x21, 0x86, 0x1c]),
            // @0x32e
            (VmacFSolo { dm_dst: 0, dm_src: 0, x1: 3, x2: 6, r: 3 },
             [0x48, 0xc1, 0x06, 0x18]),
        ];
        for (op, want) in cases {
            assert_eq!(&op.encode(), want, "sample {:?}", op);
        }
    }

    /// Representative subset of the 12 paired `vextbcst.128` Peano
    /// samples (see `reference/operand_masks_vmac_paired.json`).
    #[test]
    fn vmac_f_paired_bcst128_roundtrip() {
        let cases: &[(VmacFPairedBcst128, [u8; 8])] = &[
            (VmacFPairedBcst128 {
                vmac_dm_dst: 4, vmac_dm_src: 4, vmac_x1: 10, vmac_x2: 1, vmac_r: 3,
                bcst_dst: 1, bcst_src: 11, bcst_imm: 1,
            }, [0x62, 0x21, 0x94, 0x1c, 0x46, 0x07, 0xdc, 0x00]),
            (VmacFPairedBcst128 {
                vmac_dm_dst: 0, vmac_dm_src: 0, vmac_x1: 10, vmac_x2: 6, vmac_r: 3,
                bcst_dst: 6, bcst_src: 4, bcst_imm: 1,
            }, [0x62, 0xc1, 0x14, 0x18, 0x46, 0x07, 0x24, 0x03]),
            (VmacFPairedBcst128 {
                vmac_dm_dst: 4, vmac_dm_src: 4, vmac_x1: 8, vmac_x2: 1, vmac_r: 3,
                bcst_dst: 1, bcst_src: 11, bcst_imm: 2,
            }, [0x62, 0x21, 0x90, 0x1c, 0x46, 0x0b, 0xdc, 0x00]),
            (VmacFPairedBcst128 {
                vmac_dm_dst: 0, vmac_dm_src: 0, vmac_x1: 8, vmac_x2: 6, vmac_r: 3,
                bcst_dst: 8, bcst_src: 4, bcst_imm: 2,
            }, [0x62, 0xc1, 0x10, 0x18, 0x46, 0x0b, 0x24, 0x04]),
            (VmacFPairedBcst128 {
                vmac_dm_dst: 1, vmac_dm_src: 1, vmac_x1: 3, vmac_x2: 1, vmac_r: 3,
                bcst_dst: 6, bcst_src: 11, bcst_imm: 3,
            }, [0x62, 0x21, 0x26, 0x19, 0x46, 0x0f, 0x5c, 0x03]),
        ];
        for (op, want) in cases {
            assert_eq!(&op.encode(), want, "sample {:?}", op);
        }
    }

    /// Representative subset of the 15 paired `vextbcstshfl.64` Peano
    /// samples. Includes two samples where `dm_dst != dm_src`
    /// (dm3,dm1 and dm1,dm2) that cross-validate the field layout.
    #[test]
    fn vmac_f_paired_bcstshfl64_roundtrip() {
        let cases: &[(VmacFPairedBcstShfl64, [u8; 8])] = &[
            (VmacFPairedBcstShfl64 {
                vmac_dm_dst: 2, vmac_dm_src: 2, vmac_x1: 8, vmac_x2: 1, vmac_r: 3,
                bcst_dst: 10, bcst_src: 7, bcst_sh: 0,
            }, [0x62, 0x21, 0x50, 0x1a, 0x66, 0x33, 0x38, 0x05]),
            (VmacFPairedBcstShfl64 {
                vmac_dm_dst: 3, vmac_dm_src: 1, vmac_x1: 8, vmac_x2: 6, vmac_r: 3,
                bcst_dst: 3, bcst_src: 0, bcst_sh: 17,
            }, [0x62, 0xc1, 0x30, 0x1b, 0x66, 0x73, 0x84, 0x01]),
            (VmacFPairedBcstShfl64 {
                vmac_dm_dst: 1, vmac_dm_src: 2, vmac_x1: 3, vmac_x2: 1, vmac_r: 3,
                bcst_dst: 8, bcst_src: 7, bcst_sh: 17,
            }, [0x62, 0x21, 0x46, 0x19, 0x66, 0x73, 0x3c, 0x04]),
            (VmacFPairedBcstShfl64 {
                vmac_dm_dst: 3, vmac_dm_src: 3, vmac_x1: 3, vmac_x2: 6, vmac_r: 3,
                bcst_dst: 3, bcst_src: 0, bcst_sh: 18,
            }, [0x62, 0xc1, 0x66, 0x1b, 0x66, 0xb3, 0x84, 0x01]),
            (VmacFPairedBcstShfl64 {
                vmac_dm_dst: 3, vmac_dm_src: 3, vmac_x1: 3, vmac_x2: 8, vmac_r: 3,
                bcst_dst: 3, bcst_src: 0, bcst_sh: 20,
            }, [0x62, 0x01, 0x67, 0x1b, 0x66, 0x33, 0x85, 0x01]),
        ];
        for (op, want) in cases {
            assert_eq!(&op.encode(), want, "sample {:?}", op);
        }
    }
}
