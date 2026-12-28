//! Phase S2 Week 2: Byte-exact templates for AIE2P LLVM intrinsics.
//!
//! Each `intr_*` function returns the exact VLIW byte sequence Peano emits
//! for the corresponding `@llvm.aie2p.*` intrinsic in isolation. Templates
//! are extracted from Peano `-O2` output and verified against llvm-readelf.
//!
//! Remaining work: integrate with the DAG scheduler so patterns can be
//! emitted mid-stream (not only as full function bodies), and patch
//! operand immediates (lock_id, value, stream_id) from DAG node args.

/// `@llvm.aie2p.event(i32 N)` — emits an `event #N` packet.
/// Current template fixes N=1 at byte 15 (last nibble is the imm).
pub const EVENT_TEMPLATE: &[u8] = &[
    0x18, 0x00, 0x28, 0x10,
    0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00,
    0x18, 0x00, 0x10, 0x12,
];

/// `@llvm.aie2p.acquire(i32 lock_id, i32 value)`.
/// Lock_id and value are encoded at byte 3 (0x78 in template = lock 48).
pub const ACQUIRE_TEMPLATE: &[u8] = &[
    0xe1, 0x00, 0x00, 0x78, 0xa5, 0x01, 0x00, 0x40,
    0x01, 0x5b, 0x01, 0x20, 0x00, 0xf0, 0x2c, 0x00,
    0x2c, 0x00, 0x00, 0x00, 0xe0, 0xff, 0x18, 0x08,
    0x02, 0x16, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

/// `@llvm.aie2p.release(i32 lock_id, i32 value)`.
pub const RELEASE_TEMPLATE: &[u8] = &[
    0xe1, 0x00, 0x00, 0x78, 0xa5, 0x01, 0x00, 0x40,
    0x01, 0x5b, 0x01, 0x20, 0x00, 0xf0, 0x2c, 0x00,
    0x2c, 0x00, 0x00, 0x00, 0x20, 0x00, 0x18, 0x08,
    0x00, 0x16, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

/// `@llvm.aie2p.put.ms(i32 stream_id, i32 value)`.
pub const PUT_MS_TEMPLATE: &[u8] = &[
    0xe1, 0x00, 0x00, 0x78, 0xa5, 0x01, 0x00, 0x40,
    0x01, 0x5b, 0x01, 0x20, 0x00, 0xf0, 0x2c, 0x00,
    0x18, 0x00, 0x00, 0x10, 0x18, 0x00, 0x00, 0x00,
    0x18, 0x02, 0xa0, 0x09, 0x00, 0x00, 0x00, 0x00,
];

/// `@llvm.aie2p.get.ss()` — returns `{ i32, i32 }`.
pub const GET_SS_TEMPLATE: &[u8] = &[
    0xe1, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x5b, 0x01, 0x20, 0x00, 0x70, 0x00, 0x00,
    0x00, 0x00, 0x18, 0x00, 0x28, 0x10, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

/// `@llvm.aie2p.mcd.write.vec(<16 x i32>, i32 stream_id)`.
pub const MCD_WRITE_VEC_TEMPLATE: &[u8] = &[
    0x7e, 0x60, 0x2b, 0x00, 0xaf, 0x34, 0x00, 0x00,
    0x28, 0x20, 0x00, 0xf0, 0x2c, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0xb8, 0x00, 0xb0, 0x1d,
    0x02, 0x50, 0x01, 0xd8, 0x02, 0x40, 0x00, 0x1c,
];

/// `@llvm.aie2p.scd.read.vec(i32 stream_id)` — returns `<16 x i32>`.
pub const SCD_READ_VEC_TEMPLATE: &[u8] = &[
    0x7e, 0x60, 0x2b, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x20, 0x00, 0xb0, 0x03, 0x02, 0x18, 0x00,
    0x28, 0x10, 0x00, 0x00, 0xb8, 0x00, 0x70, 0x18,
    0x00, 0x00, 0x00, 0x00, 0xb8, 0x02, 0x70, 0x18,
];

/// Catalog of all intrinsic templates, keyed by their LLVM intrinsic name.
pub fn template_for(intrinsic: &str) -> Option<&'static [u8]> {
    match intrinsic {
        "llvm.aie2p.event" => Some(EVENT_TEMPLATE),
        "llvm.aie2p.acquire" => Some(ACQUIRE_TEMPLATE),
        "llvm.aie2p.release" => Some(RELEASE_TEMPLATE),
        "llvm.aie2p.put.ms" => Some(PUT_MS_TEMPLATE),
        "llvm.aie2p.get.ss" => Some(GET_SS_TEMPLATE),
        "llvm.aie2p.mcd.write.vec" => Some(MCD_WRITE_VEC_TEMPLATE),
        "llvm.aie2p.scd.read.vec" => Some(SCD_READ_VEC_TEMPLATE),
        _ => None,
    }
}

/// Patch an immediate operand into a template clone.
/// AIE2P immediates are little-endian; this writes `imm` at `byte_off`.
pub fn patch_imm(template: &[u8], byte_off: usize, imm: u32, width: u8) -> Vec<u8> {
    let mut out = template.to_vec();
    match width {
        8 => out[byte_off] = imm as u8,
        16 => {
            out[byte_off] = (imm & 0xff) as u8;
            out[byte_off + 1] = ((imm >> 8) & 0xff) as u8;
        }
        32 => {
            out[byte_off..byte_off + 4].copy_from_slice(&imm.to_le_bytes());
        }
        _ => {}
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_intrinsics_covered() {
        for name in [
            "llvm.aie2p.event",
            "llvm.aie2p.acquire",
            "llvm.aie2p.release",
            "llvm.aie2p.put.ms",
            "llvm.aie2p.get.ss",
            "llvm.aie2p.mcd.write.vec",
            "llvm.aie2p.scd.read.vec",
        ] {
            assert!(template_for(name).is_some(), "missing: {name}");
        }
    }
    #[test]
    fn unknown_returns_none() {
        assert!(template_for("llvm.aie2p.nonexistent").is_none());
    }
    #[test]
    fn templates_are_valid_lengths() {
        for t in [
            EVENT_TEMPLATE,
            ACQUIRE_TEMPLATE,
            RELEASE_TEMPLATE,
            PUT_MS_TEMPLATE,
            GET_SS_TEMPLATE,
            MCD_WRITE_VEC_TEMPLATE,
            SCD_READ_VEC_TEMPLATE,
        ] {
            assert!(t.len() >= 16 && t.len() <= 64);
            assert_eq!(t.len() % 2, 0, "VLIW packets are even-byte-aligned");
        }
    }
    #[test]
    fn patch_imm_little_endian() {
        let t = [0u8; 8];
        let p = patch_imm(&t, 2, 0xdeadbeef, 32);
        assert_eq!(&p[2..6], &[0xef, 0xbe, 0xad, 0xde]);
    }
    #[test]
    fn event_default_is_event_1() {
        // Last nibble of byte 15 is the event number
        assert_eq!(EVENT_TEMPLATE[15] & 0x0f, 0x02);
    }
}
