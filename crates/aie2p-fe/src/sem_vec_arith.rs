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

/// vmac (`@llvm.fmuladd.*` / `@llvm.aie2p.acc32.*`) — Peano currently
/// refuses to lower any form I attempted (`unable to translate
/// instruction` and `unable to legalize`). Placeholder empty-ret so the
/// catalog is complete; must be re-extracted from a real matmul kernel.
pub const VMAC_TODO: &[u8] = &[
    0x18, 0x00, 0x28, 0x10,
    0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00,
];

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
}
