//! Phase S2: byte-exact VLIW templates for scalar i32 arithmetic.
//!
//! Each template is the full `.text.core` body produced by
//! `clang -c -target aie2p -O2` on:
//!     define i32 @core(i32 %a, i32 %b) { %r = <op> i32 %a, %b; ret i32 %r }
//! ABI: r0 = r0 <op> r1 (folded into ret-delay-slot where possible).

/// `sub i32` (16 B). sub r0, r0, r1 in ret delay.
pub const SUB_TEMPLATE: &[u8] = &[
    0x18, 0x00, 0x28, 0x10,
    0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00,
    0x98, 0x21, 0x40, 0x10,
];

/// `mul i32` (16 B). mul r0, r0, r1 in ret delay.
pub const MUL_TEMPLATE: &[u8] = &[
    0x18, 0x00, 0x28, 0x10,
    0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x98, 0x1f,
    0x80, 0x10, 0x00, 0x00,
];

/// `and i32` (16 B).
pub const AND_TEMPLATE: &[u8] = &[
    0x18, 0x00, 0x28, 0x10,
    0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00,
    0x98, 0x14, 0x80, 0x10,
];

/// `or i32` (16 B).
pub const OR_TEMPLATE: &[u8] = &[
    0x18, 0x00, 0x28, 0x10,
    0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00,
    0x98, 0x15, 0x80, 0x10,
];

/// `xor i32` (16 B).
pub const XOR_TEMPLATE: &[u8] = &[
    0x18, 0x00, 0x28, 0x10,
    0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00,
    0x98, 0x16, 0x80, 0x10,
];

/// `shl i32` (16 B).
pub const SHL_TEMPLATE: &[u8] = &[
    0x18, 0x00, 0x28, 0x10,
    0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00,
    0x98, 0x2d, 0x40, 0x10,
];

/// `lshr i32` (32 B). Needs const-prologue packet to materialise mask
/// before the shift; shift is in the second packet.
pub const LSHR_TEMPLATE: &[u8] = &[
    0xe1, 0x00, 0x00, 0x78, 0xa5, 0x01, 0x00, 0x40,
    0x01, 0x5b, 0x01, 0x20, 0x00, 0xf0, 0x2c, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x18, 0x00, 0x00, 0x00,
    0x98, 0x21, 0x00, 0x10, 0x98, 0x0d, 0x40, 0x10,
];

/// `ashr i32` (32 B). Same shape as lshr; shift opcode differs.
pub const ASHR_TEMPLATE: &[u8] = &[
    0xe1, 0x00, 0x00, 0x78, 0xa5, 0x01, 0x00, 0x40,
    0x01, 0x5b, 0x01, 0x20, 0x00, 0xf0, 0x2c, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x18, 0x00, 0x00, 0x00,
    0x98, 0x21, 0x00, 0x10, 0x98, 0x0e, 0x40, 0x10,
];

/// Lookup a scalar arithmetic template by LLVM mnemonic.
pub fn template_for(op: &str) -> Option<&'static [u8]> {
    match op {
        "sub" => Some(SUB_TEMPLATE),
        "mul" => Some(MUL_TEMPLATE),
        "and" => Some(AND_TEMPLATE),
        "or" => Some(OR_TEMPLATE),
        "xor" => Some(XOR_TEMPLATE),
        "shl" => Some(SHL_TEMPLATE),
        "lshr" => Some(LSHR_TEMPLATE),
        "ashr" => Some(ASHR_TEMPLATE),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_ops_resolve() {
        for op in ["sub", "mul", "and", "or", "xor", "shl", "lshr", "ashr"] {
            assert!(template_for(op).is_some(), "missing: {op}");
        }
    }

    #[test]
    fn unknown_returns_none() {
        assert!(template_for("fdiv").is_none());
        assert!(template_for("").is_none());
    }

    #[test]
    fn single_packet_ops_are_16b() {
        for t in [SUB_TEMPLATE, MUL_TEMPLATE, AND_TEMPLATE, OR_TEMPLATE,
                  XOR_TEMPLATE, SHL_TEMPLATE] {
            assert_eq!(t.len(), 16);
        }
    }

    #[test]
    fn shift_right_ops_are_32b() {
        assert_eq!(LSHR_TEMPLATE.len(), 32);
        assert_eq!(ASHR_TEMPLATE.len(), 32);
    }

    #[test]
    fn all_templates_byte_even() {
        for op in ["sub", "mul", "and", "or", "xor", "shl", "lshr", "ashr"] {
            let t = template_for(op).unwrap();
            assert_eq!(t.len() % 2, 0, "{op} template must be even-aligned");
        }
    }

    #[test]
    fn ret_lr_header_on_single_packet_ops() {
        // Single-packet ops (sub/mul/and/or/xor/shl) start with ret lr header.
        for op in ["sub", "mul", "and", "or", "xor", "shl"] {
            let t = template_for(op).unwrap();
            assert_eq!(&t[0..4], &[0x18, 0x00, 0x28, 0x10], "{op} header");
        }
    }

    #[test]
    fn opcode_byte_distinguishes_ops() {
        // Every single-packet op must differ in its final 4 bytes.
        let singles = [
            ("sub", SUB_TEMPLATE),
            ("and", AND_TEMPLATE),
            ("or", OR_TEMPLATE),
            ("xor", XOR_TEMPLATE),
            ("shl", SHL_TEMPLATE),
        ];
        for (i, (na, a)) in singles.iter().enumerate() {
            for (nb, b) in &singles[i + 1..] {
                assert_ne!(&a[12..16], &b[12..16],
                    "{na} and {nb} must differ in op bytes");
            }
        }
    }
}
