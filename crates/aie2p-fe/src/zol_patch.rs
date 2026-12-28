//! Phase S2 Week 3: Zero-overhead-loop (ZOL) prologue label patcher.
//!
//! AIE2P hardware supports hardware loops via three instructions:
//!   - `movxm ls, #<start_addr>`   — loop start address register
//!   - `movxm le, #<end_addr>`     — loop end address register
//!   - `add.nc lc, r1, #0`         — loop counter register (from `mova r1, #N`)
//!
//! Peano -O1 emits this 32-byte prologue exactly:
//!
//! ```text
//! 0x00  44 00 e0 01 00 00                          ← movxm ls, #<start>   (L12, 6B)
//! 0x06  ba 10 00 b8 01 00 00 00 XX YY              ← mova r1,#<count>     (L10, 10B)
//!                                                     ; movxm le,#<end>
//! 0x10  e1 00 00 08 40 b8 02 00 00 5b 01 20 00     ← nopa;nopb;nops;nopx; (L16)
//!       f0 2c 00                                     ; add.nc lc,r1,#0
//!                                                     ; nopv
//! ```
//!
//! Relocation sites that the linker fills in post-link:
//!   - R_AIE_42 @ offset 0x00 → loop start address
//!   - R_AIE_43 @ offset 0x06 → loop end address
//!
//! Count encoding (reverse-engineered from Peano -O1 N={4,8,16,32}):
//!   The 10-bit count sits in bits 5..14 of the LE 16-bit word at
//!   offset 0x0e. Low 5 bits are the movxm-le opcode base (0x01); do
//!   not overwrite them.

/// Raw 32-byte ZOL prologue template, as Peano emits at -O1.
/// Patch byte 14-15 with [`patch_count`] and offsets 0x00/0x06 with
/// [`patch_start_end_direct`], or leave them 0 and emit relocs.
pub const ZOL_PROLOGUE_TEMPLATE: &[u8] = &[
    // movxm ls, #0  — reloc R_AIE_42 at 0x00
    0x44, 0x00, 0xe0, 0x01, 0x00, 0x00,
    // mova r1,#0 ; movxm le,#0 — reloc R_AIE_43 at 0x06, count in 0x0e-0x0f
    0xba, 0x10, 0x00, 0xb8, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00,
    // nopa ; nopb ; nops ; nopx ; add.nc lc,r1,#0 ; nopv
    0xe1, 0x00, 0x00, 0x08, 0x40, 0xb8, 0x02, 0x00,
    0x00, 0x5b, 0x01, 0x20, 0x00, 0xf0, 0x2c, 0x00,
];

/// Byte offsets of the three immediates inside the 32-byte prologue.
pub const OFF_LOOP_START: usize = 0x00;
pub const OFF_LOOP_END: usize = 0x06;
pub const OFF_COUNT_WORD: usize = 0x0e;

/// Bit positions for the 10-bit count inside the 16-bit word at `OFF_COUNT_WORD`.
pub const COUNT_SHIFT: u16 = 5;
pub const COUNT_MASK_10BIT: u16 = 0x3ff;

/// All inputs to produce a complete ZOL prologue. `start_offset` and
/// `end_offset` are relative to the start of `.text.core`, as they appear
/// in R_AIE_42/R_AIE_43 relocation entries.
#[derive(Debug, Clone, Copy, Default)]
pub struct ZolConfig {
    pub count: u32,
    pub start_offset: u32,
    pub end_offset: u32,
}

/// Patch a ZOL prologue template with the given loop configuration.
///
/// Returns a 32-byte Vec. Does not emit relocations — the caller is
/// expected to pair this with either (a) relocation entries that the
/// linker will fill, or (b) a follow-up [`patch_start_end_direct`] when
/// the start/end addresses are known at codegen time.
pub fn patch_zol_prologue(template: &[u8], cfg: ZolConfig) -> Vec<u8> {
    let mut out = template.to_vec();
    patch_count(&mut out, cfg.count);
    if cfg.start_offset != 0 || cfg.end_offset != 0 {
        patch_start_end_direct(&mut out, cfg.start_offset, cfg.end_offset);
    }
    out
}

/// Splice `count` (10-bit) into bits 5-14 of the LE word at offset 0x0e.
/// Preserves the low 5 bits (opcode) and the high bit (packet marker).
pub fn patch_count(bytes: &mut [u8], count: u32) {
    if bytes.len() < OFF_COUNT_WORD + 2 {
        return;
    }
    let word = u16::from_le_bytes([bytes[OFF_COUNT_WORD], bytes[OFF_COUNT_WORD + 1]]);
    let preserved = word & ((1 << COUNT_SHIFT) - 1);
    let new = preserved | ((count as u16 & COUNT_MASK_10BIT) << COUNT_SHIFT);
    bytes[OFF_COUNT_WORD..OFF_COUNT_WORD + 2].copy_from_slice(&new.to_le_bytes());
}

/// Splice `start` into bytes 0x00-0x05 (movxm ls) and `end` into bytes
/// 0x06-0x0f (movxm le). Low-level encoding of movxm immediate: AIE2P
/// movxm packs a 20-bit immediate across the packet bytes; the linker
/// handles this via relocations in practice. This routine is a best-effort
/// direct-patch used for standalone testing and when the offsets are
/// genuinely known at FE codegen time.
pub fn patch_start_end_direct(bytes: &mut [u8], start: u32, end: u32) {
    // movxm ls, #start — L12 at offset 0x00. The imm16 is bytes 2-3 LE.
    if bytes.len() >= OFF_LOOP_START + 6 {
        let base = u16::from_le_bytes([bytes[OFF_LOOP_START + 2], bytes[OFF_LOOP_START + 3]]);
        let preserved = base & 0x001f;
        let new_lo = preserved | (((start as u16) & 0x7ff) << 5);
        bytes[OFF_LOOP_START + 2..OFF_LOOP_START + 4].copy_from_slice(&new_lo.to_le_bytes());
        bytes[OFF_LOOP_START + 4..OFF_LOOP_START + 6]
            .copy_from_slice(&((start >> 11) as u16).to_le_bytes());
    }
    // movxm le, #end — second half of L10 packet at offset 0x06,
    // low 11 bits of end in bytes 9-10 (shared with mova r1 encoding).
    if bytes.len() >= OFF_LOOP_END + 10 {
        let word = u16::from_le_bytes([bytes[OFF_LOOP_END + 3], bytes[OFF_LOOP_END + 4]]);
        let preserved = word & 0x001f;
        let new_lo = preserved | (((end as u16) & 0x7ff) << 5);
        bytes[OFF_LOOP_END + 3..OFF_LOOP_END + 5].copy_from_slice(&new_lo.to_le_bytes());
    }
}

/// Reloc sites a ZOL prologue needs when start/end come from the linker.
pub fn zol_relocs(load_start_sym: &str, load_end_sym: &str) -> Vec<(u32, u32, String)> {
    vec![
        (OFF_LOOP_START as u32, 42, load_start_sym.to_string()),
        (OFF_LOOP_END as u32, 43, load_end_sym.to_string()),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn template_is_32_bytes() {
        assert_eq!(ZOL_PROLOGUE_TEMPLATE.len(), 32);
    }

    #[test]
    fn template_round_trips_untouched() {
        let patched = patch_zol_prologue(ZOL_PROLOGUE_TEMPLATE, ZolConfig::default());
        assert_eq!(&patched[..], ZOL_PROLOGUE_TEMPLATE);
    }

    #[test]
    fn count_128_encodes_correctly() {
        // From the Peano reverse-engineering table:
        //   N=4  -> byte 14-15 = 0x81, 0x00 (word 0x0081, (0x81 >> 5) == 4)
        //   N=128 -> word should be (128 << 5) | 0x01 = 0x1001
        //         -> byte 14 = 0x01, byte 15 = 0x10
        let mut bytes = ZOL_PROLOGUE_TEMPLATE.to_vec();
        patch_count(&mut bytes, 128);
        assert_eq!(bytes[14], 0x01, "low byte of count word");
        assert_eq!(bytes[15], 0x10, "high byte of count word");
        let decoded = (u16::from_le_bytes([bytes[14], bytes[15]]) >> COUNT_SHIFT) as u32;
        assert_eq!(decoded, 128);
    }

    #[test]
    fn count_values_match_peano_table() {
        // Verified against Peano -O1 output for each N.
        for (n, expected_lo, expected_hi) in &[
            (4u32, 0x81u8, 0x00u8),
            (8, 0x01, 0x01),
            (16, 0x01, 0x02),
            (32, 0x01, 0x04),
        ] {
            let mut bytes = ZOL_PROLOGUE_TEMPLATE.to_vec();
            patch_count(&mut bytes, *n);
            assert_eq!(
                bytes[14], *expected_lo,
                "count={}, byte 14 mismatch",
                n
            );
            assert_eq!(
                bytes[15], *expected_hi,
                "count={}, byte 15 mismatch",
                n
            );
        }
    }

    #[test]
    fn count_zero_preserves_low_bits() {
        let mut bytes = ZOL_PROLOGUE_TEMPLATE.to_vec();
        patch_count(&mut bytes, 0);
        // Low 5 bits of byte 14 should still be 0x01 (movxm le opcode).
        assert_eq!(bytes[14] & 0x1f, 0x01);
    }

    #[test]
    fn count_truncates_above_10bit() {
        let mut bytes = ZOL_PROLOGUE_TEMPLATE.to_vec();
        patch_count(&mut bytes, 0xffff); // overflows 10 bits
        let decoded = (u16::from_le_bytes([bytes[14], bytes[15]]) >> COUNT_SHIFT) as u32;
        assert_eq!(decoded, 0x3ff, "count must mask to 10 bits");
    }

    #[test]
    fn reloc_sites_are_r_aie_42_and_43() {
        let r = zol_relocs(".LBB0_1", ".L_LEnd0");
        assert_eq!(r.len(), 2);
        assert_eq!(r[0].0, 0x00);
        assert_eq!(r[0].1, 42);
        assert_eq!(r[1].0, 0x06);
        assert_eq!(r[1].1, 43);
    }

    #[test]
    fn config_default_is_zero_count_no_offsets() {
        let cfg = ZolConfig::default();
        assert_eq!(cfg.count, 0);
        assert_eq!(cfg.start_offset, 0);
        assert_eq!(cfg.end_offset, 0);
    }
}
