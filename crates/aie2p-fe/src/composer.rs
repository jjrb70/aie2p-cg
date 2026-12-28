//! Phase S2 Week 3: pattern composition.
//!
//! Each `sem_*::*_TEMPLATE` byte-array is a self-contained minimal
//! function: prologue → work → ret + delay-slot filler. To build real
//! kernels we concatenate several of them, keeping ONE prologue
//! (the first) and ONE ret (the last) and splicing the "work" regions
//! in between.
//!
//! Prologue detection — the AIE2P function prologue is a 16-byte L16
//! packet of the shape `e1 .. .. .. .. .. .. .. .. 5b 01 20 00 f0 2c 00`
//! (nopa; nopb; nops; movxm; nopv). Bytes 1–8 encode the movxm
//! immediate; byte 0 and bytes 9–15 are a fixed signature.
//!
//! Ret detection — `18 00 28 10` is `ret lr`. We treat the first
//! occurrence as the function epilogue boundary. Delay-slot work after
//! the ret in a source template is dropped during composition; the
//! final ret in the composed body gets its own 12-byte nop-pad.

/// Byte-exact prologue used when the composer needs to insert one.
pub const DEFAULT_PROLOGUE: [u8; 16] = [
    0xe1, 0x00, 0x00, 0x10, 0x00, 0x30, 0x00, 0x00,
    0x00, 0x5b, 0x01, 0x20, 0x00, 0xf0, 0x2c, 0x00,
];

/// Byte-exact ret + 3 nop delay-slot packets (16 B total).
pub const DEFAULT_EPILOGUE: [u8; 16] = [
    0x18, 0x00, 0x28, 0x10,
    0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00,
];

/// Raw concatenation: prologue + every input (unchanged) + epilogue.
/// Used for multi-BB real kernels where strip_epilogue would eat the
/// per-op work that lives in ret delay slots. Produces more bytes but
/// keeps every template's full contribution.
pub fn compose_raw(patterns: &[&[u8]]) -> ComposedBody {
    let mut out = Vec::with_capacity(32 + patterns.iter().map(|p| p.len()).sum::<usize>());
    out.extend_from_slice(&DEFAULT_PROLOGUE);
    for p in patterns {
        out.extend_from_slice(p);
    }
    out.extend_from_slice(&DEFAULT_EPILOGUE);
    ComposedBody { bytes: out }
}

const PROLOGUE_SIG_HEAD: u8 = 0xe1;
const PROLOGUE_SIG_TAIL: [u8; 7] = [0x5b, 0x01, 0x20, 0x00, 0xf0, 0x2c, 0x00];
const RET_LR: [u8; 4] = [0x18, 0x00, 0x28, 0x10];

pub struct ComposedBody {
    pub bytes: Vec<u8>,
}

/// Returns true if `pat` begins with the standard 16-byte L16 prologue
/// signature (nopa; nopb; nops; movxm; nopv).
fn has_prologue(pat: &[u8]) -> bool {
    pat.len() >= 16 && pat[0] == PROLOGUE_SIG_HEAD && pat[9..16] == PROLOGUE_SIG_TAIL
}

/// Strip the standard prologue if present, otherwise return `pat` unchanged.
fn strip_prologue(pat: &[u8]) -> &[u8] {
    if has_prologue(pat) {
        &pat[16..]
    } else {
        pat
    }
}

/// Return bytes before the first `ret lr` packet. If no ret is found,
/// return the slice as-is.
fn strip_epilogue(pat: &[u8]) -> &[u8] {
    match pat.windows(4).position(|w| w == RET_LR) {
        Some(off) => &pat[..off],
        None => pat,
    }
}

/// Concatenate the work regions of several templates into one function
/// body: `DEFAULT_PROLOGUE + strip_both(p0) + strip_both(p1) + … + DEFAULT_EPILOGUE`.
///
/// Special cases:
/// * `patterns == []` → prologue + epilogue only (bare `ret` body).
/// * `patterns == [p]` → `p` unchanged (single-pattern pass-through, so
///   templates whose work lives in the ret delay slots are preserved).
pub fn compose(patterns: &[&[u8]]) -> ComposedBody {
    if patterns.len() == 1 {
        return ComposedBody { bytes: patterns[0].to_vec() };
    }
    let mut out = Vec::with_capacity(32 + patterns.len() * 16);
    out.extend_from_slice(&DEFAULT_PROLOGUE);
    for p in patterns {
        let work = strip_epilogue(strip_prologue(p));
        out.extend_from_slice(work);
    }
    out.extend_from_slice(&DEFAULT_EPILOGUE);
    ComposedBody { bytes: out }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Inline byte fixtures, mirroring entries in sibling modules
    // (`patterns::SCALAR_LOAD_STORE`, `patterns::SCALAR_ADD`,
    //  `intrinsics::EVENT_TEMPLATE`), so this module compiles and
    // tests pass standalone without lib.rs integration.
    const FX_SCALAR_LDST: &[u8] = &[
        0xe1, 0x00, 0x00, 0x10, 0x00, 0x30, 0x00, 0x00,
        0x00, 0x5b, 0x01, 0x20, 0x00, 0xf0, 0x2c, 0x00,
        0x2c, 0x00, 0x00, 0xd0, 0x82, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x18, 0x00, 0x28, 0x10, 0x00, 0x00,
        0x00, 0x00, 0x44, 0x00, 0xc0, 0x00, 0x00, 0x00,
        0x98, 0x11, 0x04, 0x08, 0x18, 0x00, 0x10, 0x12,
    ];
    const FX_VECTOR_LDST: &[u8] = &[
        0xe1, 0x00, 0x00, 0x10, 0x00, 0x30, 0x00, 0x00,
        0x00, 0x5b, 0x01, 0x20, 0x00, 0xf0, 0x2c, 0x00,
        0x12, 0x00, 0x00, 0x68, 0x08, 0xf0, 0x2c, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x18, 0x00, 0x28, 0x10,
        0x00, 0x00, 0x00, 0x00, 0x44, 0x00, 0xc0, 0x00,
        0x00, 0x00, 0x18, 0x13, 0x04, 0x08, 0x00, 0x00,
    ];
    const FX_SCALAR_ADD: &[u8] = &[
        0x18, 0x00, 0x28, 0x10,
        0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00,
        0x98, 0x10, 0x80, 0x10,
    ];
    const FX_EVENT: &[u8] = &[
        0x18, 0x00, 0x28, 0x10,
        0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00,
        0x18, 0x00, 0x10, 0x12,
    ];

    #[test]
    fn single_pattern_passthrough() {
        let c = compose(&[FX_SCALAR_LDST]);
        assert_eq!(c.bytes, FX_SCALAR_LDST);
    }

    #[test]
    fn empty_is_prologue_plus_epilogue() {
        let c = compose(&[]);
        assert_eq!(c.bytes.len(), 32);
        assert_eq!(&c.bytes[..16], &DEFAULT_PROLOGUE);
        assert_eq!(&c.bytes[16..], &DEFAULT_EPILOGUE);
    }

    #[test]
    fn two_identicals_longer_than_one() {
        let c1 = compose(&[FX_SCALAR_LDST]);
        let c2 = compose(&[FX_SCALAR_LDST, FX_SCALAR_LDST]);
        assert!(c2.bytes.len() > c1.bytes.len());
    }

    #[test]
    fn prologue_detection() {
        assert!(has_prologue(FX_SCALAR_LDST));
        assert!(has_prologue(FX_VECTOR_LDST));
        // Ret-leading templates have no L16 prologue.
        assert!(!has_prologue(FX_SCALAR_ADD));
        assert!(!has_prologue(FX_EVENT));
    }

    #[test]
    fn strip_prologue_shortens_when_present() {
        let after = strip_prologue(FX_SCALAR_LDST);
        assert_eq!(after.len(), FX_SCALAR_LDST.len() - 16);
        assert_eq!(strip_prologue(FX_SCALAR_ADD), FX_SCALAR_ADD);
    }

    #[test]
    fn strip_epilogue_cuts_at_ret() {
        let before = strip_epilogue(FX_SCALAR_LDST);
        assert!(before.len() < FX_SCALAR_LDST.len());
        for w in before.windows(4) {
            assert_ne!(w, RET_LR);
        }
    }

    #[test]
    fn compose_two_patterns_starts_with_prologue_ends_with_ret() {
        let c = compose(&[FX_SCALAR_LDST, FX_VECTOR_LDST]);
        assert_eq!(&c.bytes[..16], &DEFAULT_PROLOGUE);
        let tail_off = c.bytes.len() - 16;
        assert_eq!(&c.bytes[tail_off..], &DEFAULT_EPILOGUE);
    }
}

