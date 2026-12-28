//! Phase S2: Additional AIE2P-specific LLVM intrinsic templates.
//!
//! All byte-exact templates extracted from Peano `-O2` reference compiles
//! of `__builtin_aie2p_*` calls (see `aie2pintrin.h`). Bytes are in disk
//! order (little-endian within each VLIW packet).
//!
//! Keys map to the `llvm.aie2p.<name>` form consumed by `semantic_template`.

/// `@llvm.aie2p.set.ctrl.reg(i32 reg, i32 value)` — 16 B, 1 packet.
/// Byte-exact extraction of `set.ctrl.reg(0, 0)` Peano `-O2` output.
pub const SET_CTRL_REG: &[u8] = &[
    0x18, 0x00, 0x28, 0x10, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0xb8, 0x00, 0x70, 0x1a,
];

/// `@llvm.aie2p.get.ctrl.reg(i32 reg) -> i32` — 16 B, 1 packet.
pub const GET_CTRL_REG: &[u8] = &[
    0x10, 0x28, 0x00, 0x18, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x18, 0x14, 0xe0, 0xf8,
];

/// `@llvm.aie2p.vshift.I512.I512(<16 x i32>, <16 x i32>, i32, i32)` — 32 B,
/// 2 packets (prologue + vshift in delay slot).
pub const VSHIFT_I512: &[u8] = &[
    0x78, 0x00, 0x00, 0xe1, 0x40, 0x00, 0x01, 0xa5,
    0x20, 0x01, 0x5b, 0x01, 0x00, 0x2c, 0xf0, 0x00,
    0x10, 0x00, 0x00, 0x18, 0x00, 0x18, 0x00, 0x00,
    0x02, 0xd8, 0x00, 0x04, 0x00, 0x00, 0x18, 0x12,
];

/// `@llvm.aie2p.vshuffle(<16 x i32>, <16 x i32>, i32)` — 32 B, 2 packets.
pub const VSHUFFLE: &[u8] = &[
    0x78, 0x00, 0x00, 0xe1, 0x40, 0x00, 0x01, 0xa5,
    0x20, 0x01, 0x5b, 0x01, 0x00, 0x2c, 0xf0, 0x00,
    0x10, 0x00, 0x00, 0x18, 0x00, 0x18, 0x00, 0x00,
    0x00, 0x78, 0x00, 0x00, 0x00, 0x00, 0x18, 0x12,
];

/// `@llvm.aie2p.vextract.broadcast128.I512(<16 x i32>, i32)` — 16 B, 1 packet.
pub const VEXTRACT_BROADCAST128: &[u8] = &[
    0x10, 0x28, 0x00, 0x18, 0x00, 0x00, 0x00, 0x00,
    0x03, 0x58, 0x00, 0x00, 0x00, 0x00, 0x18, 0x14,
];

/// `@llvm.aie2p.vbroadcast.bf32.bf512(<2 x bf16>) -> <32 x bf16>` — 16 B.
pub const VBROADCAST_BF32: &[u8] = &[
    0x10, 0x28, 0x00, 0x18, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0xf8, 0x72, 0x02, 0x18, 0x00, 0x00,
];

/// `@llvm.aie2p.vinsert.bf32.bf512(<32 x bf16>, i32, <2 x bf16>)` — 32 B.
pub const VINSERT_BF32: &[u8] = &[
    0x78, 0x00, 0x00, 0xe1, 0x40, 0x00, 0x01, 0xa5,
    0x20, 0x01, 0x5b, 0x01, 0x00, 0x2c, 0xf0, 0x00,
    0x10, 0x00, 0x00, 0x18, 0xe8, 0x18, 0x00, 0x00,
    0x11, 0x78, 0x00, 0x00, 0x00, 0x00, 0x18, 0x14,
];

/// `@llvm.aie2p.vbcst.shuffle32(i32, i32) -> <16 x i32>` — 32 B.
pub const VBCST_SHUFFLE32: &[u8] = &[
    0x78, 0x00, 0x00, 0xe1, 0x40, 0x00, 0x01, 0xa5,
    0x20, 0x01, 0x5b, 0x01, 0x00, 0x2c, 0xf0, 0x00,
    0x10, 0x00, 0x00, 0x18, 0xe8, 0x18, 0x00, 0x00,
    0xd2, 0xf8, 0x00, 0x00, 0x00, 0x00, 0x18, 0x02,
];

// Intrinsics that could not be byte-extracted standalone (would need a
// matmul-shaped kernel context; Peano's legalizer rejects the isolated
// form). Left as explicit TODOs rather than fake templates:
//   - llvm.aie2p.chess.memory.fence      (no direct intrinsic; Peano
//                                         lowers chess_memory_fence via
//                                         inline asm of `dsbf`)
//   - llvm.aie2p.chess.separator.scheduler  (scheduling hint only)
//   - llvm.aie2p.chess.prepare.for.pipelining  (ditto)

/// Unified lookup for this family.
pub fn template_for(key: &str) -> Option<&'static [u8]> {
    match key {
        "llvm.aie2p.set.ctrl.reg" | "set.ctrl.reg" | "set_ctrl_reg" => Some(SET_CTRL_REG),
        "llvm.aie2p.get.ctrl.reg" | "get.ctrl.reg" | "get_ctrl_reg" => Some(GET_CTRL_REG),
        "llvm.aie2p.vshift.I512.I512" | "vshift.I512.I512" | "vshift_I512" => Some(VSHIFT_I512),
        "llvm.aie2p.vshuffle" | "vshuffle" => Some(VSHUFFLE),
        "llvm.aie2p.vextract.broadcast128.I512" | "vextract.broadcast128.I512"
        | "vextract_broadcast128" => Some(VEXTRACT_BROADCAST128),
        "llvm.aie2p.vbroadcast.bf32.bf512" | "vbroadcast.bf32.bf512"
        | "vbroadcast_bf32" => Some(VBROADCAST_BF32),
        "llvm.aie2p.vinsert.bf32.bf512" | "vinsert.bf32.bf512" | "vinsert_bf32" => Some(VINSERT_BF32),
        "llvm.aie2p.vbcst.shuffle32" | "vbcst.shuffle32" | "vbcst_shuffle32" => Some(VBCST_SHUFFLE32),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_eight_covered() {
        for key in [
            "llvm.aie2p.set.ctrl.reg",
            "llvm.aie2p.get.ctrl.reg",
            "llvm.aie2p.vshift.I512.I512",
            "llvm.aie2p.vshuffle",
            "llvm.aie2p.vextract.broadcast128.I512",
            "llvm.aie2p.vbroadcast.bf32.bf512",
            "llvm.aie2p.vinsert.bf32.bf512",
            "llvm.aie2p.vbcst.shuffle32",
        ] {
            assert!(template_for(key).is_some(), "missing: {key}");
        }
    }

    #[test]
    fn unknown_returns_none() {
        assert!(template_for("llvm.aie2p.does.not.exist").is_none());
    }

    #[test]
    fn templates_are_valid_packet_lengths() {
        for t in [
            SET_CTRL_REG,
            GET_CTRL_REG,
            VSHIFT_I512,
            VSHUFFLE,
            VEXTRACT_BROADCAST128,
            VBROADCAST_BF32,
            VINSERT_BF32,
            VBCST_SHUFFLE32,
        ] {
            assert_eq!(t.len() % 16, 0, "must be whole 16B packets");
            assert!(t.len() >= 16 && t.len() <= 64);
        }
    }

    #[test]
    fn short_and_prefixed_keys_alias() {
        assert_eq!(template_for("set_ctrl_reg"), template_for("llvm.aie2p.set.ctrl.reg"));
        assert_eq!(template_for("vshuffle"), template_for("llvm.aie2p.vshuffle"));
    }

    #[test]
    fn two_packet_intrinsics_differ_at_delay_slot() {
        // The prologue (first 16 B) is identical for the 32 B family;
        // the actual op bytes (last 16 B) must differ.
        assert_ne!(VSHIFT_I512[16..], VSHUFFLE[16..]);
        assert_ne!(VSHUFFLE[16..], VINSERT_BF32[16..]);
        assert_ne!(VINSERT_BF32[16..], VBCST_SHUFFLE32[16..]);
    }
}
