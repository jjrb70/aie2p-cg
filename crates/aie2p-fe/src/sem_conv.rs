//! Byte-exact VLIW templates for LLVM type-conversion ops on AIE2P.
//! All templates are 16 bytes (one L16 packet): `ret lr` in A-slot plus
//! the conversion op in the delay-slot. Extracted from Peano -O2 output.

pub const ZEXT_I16_I32: &[u8] = &[
    0x18, 0x00, 0x28, 0x10, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x18, 0xb0, 0x40, 0x10,
];

pub const SEXT_I16_I32: &[u8] = &[
    0x18, 0x00, 0x28, 0x10, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x18, 0x70, 0x40, 0x10,
];

pub const TRUNC_I32_I16: &[u8] = &[
    0x18, 0x00, 0x28, 0x10, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0xf8, 0xa0, 0x10, 0x18,
];

pub const BITCAST_I32_FLOAT: &[u8] = &[
    0x18, 0x00, 0x28, 0x10, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0xf8, 0xa0, 0x10, 0x18,
];

pub const ZEXT_I8_I32: &[u8] = &[
    0x18, 0x00, 0x28, 0x10, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x18, 0x90, 0x40, 0x10,
];

pub const SEXT_I8_I32: &[u8] = &[
    0x18, 0x00, 0x28, 0x10, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x18, 0x50, 0x40, 0x10,
];

pub fn template_for(op: &str) -> Option<&'static [u8]> {
    match op {
        "zext_i16_i32" => Some(ZEXT_I16_I32),
        "sext_i16_i32" => Some(SEXT_I16_I32),
        "trunc_i32_i16" => Some(TRUNC_I32_I16),
        "bitcast_i32_float" => Some(BITCAST_I32_FLOAT),
        "zext_i8_i32" => Some(ZEXT_I8_I32),
        "sext_i8_i32" => Some(SEXT_I8_I32),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_templates_16_bytes() {
        for name in ["zext_i16_i32", "sext_i16_i32", "trunc_i32_i16",
                     "bitcast_i32_float", "zext_i8_i32", "sext_i8_i32"] {
            assert_eq!(template_for(name).unwrap().len(), 16, "{name}");
        }
    }

    #[test]
    fn unknown_returns_none() {
        assert!(template_for("fptosi_f_i32").is_none());
    }

    #[test]
    fn all_start_with_ret_lr() {
        // byte 0..4 = ret lr packet-header for every conversion
        for name in ["zext_i16_i32", "sext_i16_i32", "trunc_i32_i16",
                     "bitcast_i32_float", "zext_i8_i32", "sext_i8_i32"] {
            let t = template_for(name).unwrap();
            assert_eq!(&t[0..4], &[0x18, 0x00, 0x28, 0x10], "{name}");
        }
    }

    #[test]
    fn zext_sext_distinguishable() {
        // bit 6 of byte 13 distinguishes signed vs unsigned ext (0x70 vs 0xb0 for i16)
        assert_ne!(ZEXT_I16_I32[13], SEXT_I16_I32[13]);
        assert_ne!(ZEXT_I8_I32[13], SEXT_I8_I32[13]);
    }
}
