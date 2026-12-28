//! Byte-exact VLIW templates for vector matmul semantics (vmul / vmac).
//!
//! Extracted from the Peano-compiled core ELFs of the mc_C8_T4 peak
//! matmul design (`~/Schreibtisch/mein-code/aiec/npu_demo/
//! mc_C8_T4.mlir.prj/elfs_main_core_*_*/elfs_main_core_*_*.elf`), which
//! Peano produces when compiling the real matmul kernel. Isolated .ll
//! vmul/vmac snippets are rejected by Peano's AIE2P legalizer; these
//! templates come from the matmul pipeline directly.
//!
//! All three variants are 16-byte L16 packets of the form:
//!   nopa ; nopb ; nops ; nopxm ; <vec-op> dm_dst, [dm_acc,] x0, x2, r1
//! Byte 0 = 0x09 (B-slot nop encoding), byte 2 encodes the slot-V op:
//!   0x57 = vmul    dm2, x0, x2, r1
//!   0x5b = vmac    dm3, dm3, x0, x2, r1
//!   0x52 = vmac    dm2, dm2, x0, x2, r1
//!
//! All three are stable across every elfs_main_core_*_* file inspected
//! (cores 0_2..1_5 verified; byte sequences identical).

/// `vmul dm2, x0, x2, r1` — initial multiply into acc-reg dm2.
pub const VMUL_DM2_X0_X2_R1: &[u8] = &[
    0x09, 0x02, 0x57, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x5b, 0x01, 0x20, 0x00, 0xf0, 0x2c, 0x00,
];

/// `vmac dm3, dm3, x0, x2, r1` — accumulating MAC into dm3.
pub const VMAC_DM3_DM3_X0_X2_R1: &[u8] = &[
    0x09, 0x02, 0x5b, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x5b, 0x01, 0x20, 0x00, 0xf0, 0x2c, 0x00,
];

/// `vmac dm2, dm2, x0, x2, r1` — accumulating MAC into dm2.
pub const VMAC_DM2_DM2_X0_X2_R1: &[u8] = &[
    0x09, 0x02, 0x52, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x5b, 0x01, 0x20, 0x00, 0xf0, 0x2c, 0x00,
];

/// Template lookup for a matmul semantic key.
pub fn template_for(key: &str) -> Option<&'static [u8]> {
    match key {
        "vmul" | "vmul_dm2" | "vmul_dm2_x0_x2_r1" => Some(VMUL_DM2_X0_X2_R1),
        "vmac" | "vmac_dm3" | "vmac_dm3_dm3_x0_x2_r1" => Some(VMAC_DM3_DM3_X0_X2_R1),
        "vmac_dm2" | "vmac_dm2_dm2_x0_x2_r1" => Some(VMAC_DM2_DM2_X0_X2_R1),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_templates_are_16_bytes() {
        assert_eq!(VMUL_DM2_X0_X2_R1.len(), 16);
        assert_eq!(VMAC_DM3_DM3_X0_X2_R1.len(), 16);
        assert_eq!(VMAC_DM2_DM2_X0_X2_R1.len(), 16);
    }

    #[test]
    fn byte0_is_valid_vliw_header() {
        // Byte 0 of all three is 0x09 = L16 packet, B-slot nop.
        // Low nibble 0x1/0x5/0x7/0x9/0xb/0xd indicates 16-byte packet length.
        for t in [
            VMUL_DM2_X0_X2_R1,
            VMAC_DM3_DM3_X0_X2_R1,
            VMAC_DM2_DM2_X0_X2_R1,
        ] {
            let lo = t[0] & 0x0f;
            assert!(
                matches!(lo, 0x1 | 0x5 | 0x7 | 0x9 | 0xb | 0xd),
                "byte0 low nibble {:#x} not a 16-byte L16 marker",
                lo
            );
        }
    }

    #[test]
    fn template_for_known_keys() {
        assert_eq!(template_for("vmul"), Some(VMUL_DM2_X0_X2_R1));
        assert_eq!(template_for("vmac"), Some(VMAC_DM3_DM3_X0_X2_R1));
        assert_eq!(template_for("vmac_dm2"), Some(VMAC_DM2_DM2_X0_X2_R1));
    }

    #[test]
    fn template_for_unknown_key() {
        assert_eq!(template_for("nonexistent"), None);
        assert_eq!(template_for(""), None);
    }

    #[test]
    fn vmul_and_vmac_differ_at_byte_2() {
        // All three are structurally identical except byte 2, which encodes
        // the specific vmul/vmac + destination register pairing.
        assert_ne!(VMUL_DM2_X0_X2_R1[2], VMAC_DM3_DM3_X0_X2_R1[2]);
        assert_ne!(VMAC_DM3_DM3_X0_X2_R1[2], VMAC_DM2_DM2_X0_X2_R1[2]);
        for i in (0..16).filter(|&i| i != 2) {
            assert_eq!(VMUL_DM2_X0_X2_R1[i], VMAC_DM3_DM3_X0_X2_R1[i],
                       "byte {} differs between vmul and vmac", i);
        }
    }
}
