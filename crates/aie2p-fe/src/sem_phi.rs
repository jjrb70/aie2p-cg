//! Phase S2: byte-exact templates for missing control-flow semantics
//! (phi/switch/unreachable/indirectbr/undef/freeze).
//!
//! Templates extracted from Peano `clang -c -target aie2p -O2`.
//! Sections noted inline when Peano places the body outside `.text.core`.

/// `phi i32 [%a, %bb1], [%b, %bb2]` — Peano resolves PHI via SSA
/// deconstruction into movs in the predecessor blocks. Template body
/// is 32 B over 2 packets: prologue + delay-slot filler + final move.
pub const PHI_I32: &[u8] = &[
    0xe1, 0x00, 0x00, 0x78, 0xa5, 0x01, 0x00, 0x40,
    0x01, 0x5b, 0x01, 0x20, 0x00, 0xf0, 0x2c, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x18, 0x00, 0x01, 0x00,
    0x98, 0x04, 0x76, 0x10, 0x18, 0x3a, 0x80, 0x10,
];

/// `switch i32 %v, label %d [ i32 1, label %c1  i32 2, label %c2 ]`.
/// Three packets: prologue, jump-table setup, dispatch + ret.
pub const SWITCH_I32: &[u8] = &[
    0xe1, 0x00, 0x00, 0x78, 0xa5, 0x01, 0x00, 0x40,
    0x01, 0x5b, 0x01, 0x20, 0x00, 0xf0, 0x2c, 0x00,
    0x2c, 0x00, 0x00, 0x00, 0x40, 0x00, 0xba, 0x58,
    0x14, 0x48, 0x3c, 0xb0, 0x03, 0x00, 0x03, 0x00,
    0x2c, 0x74, 0x00, 0x01, 0x22, 0x00, 0x2c, 0x4f,
    0xec, 0x00, 0x43, 0x01, 0x18, 0x0a, 0xc0, 0x10,
];

/// `unreachable` after a noreturn call. Peano places body into
/// `.text.unlikely.core` (16 B).
pub const UNREACHABLE: &[u8] = &[
    0x04, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

/// `indirectbr ptr %p, [...]` — Peano emits an empty `.text.core`
/// for an undef-pointer indirectbr (fully optimized out at O2).
/// No real template available; kept as 4-byte ret so classify-and-emit
/// cannot crash. TODO: re-extract from a real address-taken label
/// scenario where the ptr is bound.
pub const INDIRECTBR_STUB: &[u8] = &[0x18, 0x00, 0x28, 0x10];

/// `add i32 undef, 1 ret i32 %x` — Peano folds to a short single-packet
/// body (undef propagates; only the constant materialisation remains).
pub const UNDEF_USE: &[u8] = &[
    0x2c, 0x00, 0x50, 0xf0, 0x2c, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

/// `freeze i32 %v` — Peano treats as mov, emits 16-byte ret + mov in delay slot.
pub const FREEZE_I32: &[u8] = &[
    0x18, 0x00, 0x28, 0x10, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0xf8, 0xa0, 0x10, 0x18,
];

pub fn template_for(key: &str) -> Option<&'static [u8]> {
    match key {
        "phi_i32" => Some(PHI_I32),
        "switch_i32" => Some(SWITCH_I32),
        "unreachable" => Some(UNREACHABLE),
        "indirectbr" => Some(INDIRECTBR_STUB),
        "undef_use" => Some(UNDEF_USE),
        "freeze_i32" | "freeze" => Some(FREEZE_I32),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_keys_resolve() {
        for k in ["phi_i32", "switch_i32", "unreachable", "indirectbr",
                  "undef_use", "freeze_i32", "freeze"] {
            assert!(template_for(k).is_some(), "missing: {k}");
        }
    }
    #[test]
    fn unknown_returns_none() {
        assert!(template_for("nope").is_none());
    }
    #[test]
    fn sizes_are_vliw_aligned() {
        for &t in &[PHI_I32, SWITCH_I32, UNREACHABLE, INDIRECTBR_STUB,
                    UNDEF_USE, FREEZE_I32] {
            assert!(!t.is_empty());
            assert_eq!(t.len() % 2, 0);
        }
    }
    #[test]
    fn switch_is_three_packets() {
        assert_eq!(SWITCH_I32.len(), 48);
    }
    #[test]
    fn phi_is_two_packets() {
        assert_eq!(PHI_I32.len(), 32);
    }
}
