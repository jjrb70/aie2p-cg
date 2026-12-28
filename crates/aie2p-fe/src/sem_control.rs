//! Phase S2 — control-flow semantics templates.
//!
//! Byte-exact VLIW bodies for the 7 LLVM control-flow kernels, extracted
//! from Peano `clang -c -target aie2p -O2`:
//!   br_unconditional, br_conditional, icmp_eq, icmp_slt,
//!   select, ret_void, ret_i32.
//!
//! These are whole `.text.core` payloads for the minimal one-op kernel.
//! Branch/compare operand encodings are not patched yet; this is the
//! reference shape the scheduler must match before any kernel with real
//! control flow can be emitted end-to-end.

/// `br label %next` — folds into the tail-call-return prologue packet.
pub const BR_UNCONDITIONAL: &[u8] = &[
    0x2c, 0x00, 0x50, 0xf0, 0x2c, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

/// `br i1 %c, label %t, label %f` — O2 collapses both arms to ret.
pub const BR_CONDITIONAL: &[u8] = &[
    0x2c, 0x00, 0x50, 0xf0, 0x2c, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

/// `icmp eq i32 %a, %b` + `ret i1`.
pub const ICMP_EQ: &[u8] = &[
    0x18, 0x00, 0x28, 0x10, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x98, 0x27, 0x40, 0x10,
];

/// `icmp slt i32 %a, %b` + `ret i1`.
pub const ICMP_SLT: &[u8] = &[
    0x18, 0x00, 0x28, 0x10, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x98, 0x2a, 0x40, 0x10,
];

/// `select i1 %c, i32 %a, i32 %b` + `ret i32`.
pub const SELECT: &[u8] = &[
    0xe1, 0x00, 0x00, 0x78, 0xa5, 0x01, 0x00, 0x40,
    0x01, 0x5b, 0x01, 0x20, 0x00, 0xf0, 0x2c, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x18, 0x00, 0x01, 0x00,
    0x98, 0x04, 0x76, 0x10, 0x18, 0x3a, 0x80, 0x10,
];

/// `ret void`.
pub const RET_VOID: &[u8] = &[
    0x2c, 0x00, 0x50, 0xf0, 0x2c, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

/// `ret i32 %v`.
pub const RET_I32: &[u8] = &[
    0x18, 0x00, 0x28, 0x10, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0xf8, 0xa0, 0x10, 0x18,
];

/// Catalog lookup by canonical semantic name.
pub fn template_for(name: &str) -> Option<&'static [u8]> {
    match name {
        "br_unconditional" => Some(BR_UNCONDITIONAL),
        "br_conditional" => Some(BR_CONDITIONAL),
        "icmp_eq" => Some(ICMP_EQ),
        "icmp_slt" => Some(ICMP_SLT),
        "select" => Some(SELECT),
        "ret_void" => Some(RET_VOID),
        "ret_i32" => Some(RET_I32),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_templates_covered() {
        for name in [
            "br_unconditional",
            "br_conditional",
            "icmp_eq",
            "icmp_slt",
            "select",
            "ret_void",
            "ret_i32",
        ] {
            assert!(template_for(name).is_some(), "missing: {name}");
        }
    }

    #[test]
    fn unknown_returns_none() {
        assert!(template_for("not_a_real_op").is_none());
    }

    #[test]
    fn templates_are_even_byte_aligned() {
        for t in [
            BR_UNCONDITIONAL,
            BR_CONDITIONAL,
            ICMP_EQ,
            ICMP_SLT,
            SELECT,
            RET_VOID,
            RET_I32,
        ] {
            assert!(!t.is_empty());
            assert_eq!(t.len() % 2, 0, "VLIW packets are even-byte");
            assert!(t.len() <= 64);
        }
    }

    #[test]
    fn select_is_two_packets() {
        // Prologue (16 B) + body (16 B)
        assert_eq!(SELECT.len(), 32);
    }

    #[test]
    fn simple_kernels_are_one_packet() {
        assert_eq!(ICMP_EQ.len(), 16);
        assert_eq!(ICMP_SLT.len(), 16);
        assert_eq!(RET_I32.len(), 16);
        assert_eq!(RET_VOID.len(), 16);
    }

    #[test]
    fn eq_and_slt_differ_in_body_opcode() {
        // Byte 13 encodes the compare predicate (0x27 for eq, 0x2a for slt).
        assert_ne!(ICMP_EQ[13], ICMP_SLT[13]);
        assert_eq!(ICMP_EQ[13], 0x27);
        assert_eq!(ICMP_SLT[13], 0x2a);
    }
}
