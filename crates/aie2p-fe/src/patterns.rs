//! Phase S2 Week 2: Byte-exact templates for scalar + vector memory ops
//! and simple arithmetic. Extracted from Peano `-O2` output.
//!
//! Each template is a complete `.text.core` body for a minimal function
//! containing only the named operation plus the mandatory ret.
//! For integration into longer functions, the scheduler peels the ret
//! packets and splices the body.

/// Scalar `load i32 + store i32` passthrough (48 bytes).
/// Two R_AIE_41/42 relocs at offsets 0x00 and 0x22 patch the addresses.
pub const SCALAR_LOAD_STORE: &[u8] = &[
    0xe1, 0x00, 0x00, 0x10, 0x00, 0x30, 0x00, 0x00,
    0x00, 0x5b, 0x01, 0x20, 0x00, 0xf0, 0x2c, 0x00,
    0x2c, 0x00, 0x00, 0xd0, 0x82, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x18, 0x00, 0x28, 0x10, 0x00, 0x00,
    0x00, 0x00, 0x44, 0x00, 0xc0, 0x00, 0x00, 0x00,
    0x98, 0x11, 0x04, 0x08, 0x18, 0x00, 0x10, 0x12,
];

/// Vector `<16 x i32>` load → store (48 bytes). Three packets, two relocs.
pub const VECTOR_LOAD_STORE: &[u8] = &[
    0xe1, 0x00, 0x00, 0x10, 0x00, 0x30, 0x00, 0x00,
    0x00, 0x5b, 0x01, 0x20, 0x00, 0xf0, 0x2c, 0x00,
    0x12, 0x00, 0x00, 0x68, 0x08, 0xf0, 0x2c, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x18, 0x00, 0x28, 0x10,
    0x00, 0x00, 0x00, 0x00, 0x44, 0x00, 0xc0, 0x00,
    0x00, 0x00, 0x18, 0x13, 0x04, 0x08, 0x00, 0x00,
];

/// Scalar `add i32 %a, %b ; ret` (16 bytes, 1 packet).
/// No relocs. ABI: r0 = r0 + r1 ; ret lr (both in same packet via delay slot).
pub const SCALAR_ADD: &[u8] = &[
    0x18, 0x00, 0x28, 0x10,
    0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00,
    0x98, 0x10, 0x80, 0x10,
];

/// Minimal `ret` body (4 bytes). Used when a function has no body work.
pub const EMPTY_RET: &[u8] = &[0x18, 0x00, 0x28, 0x10];

/// Relocation sites in SCALAR_LOAD_STORE: (offset, elf-reloc-type).
pub const SCALAR_LOAD_STORE_RELOCS: &[(u32, u32)] = &[
    (0x00, 41),
    (0x22, 42),
];

/// Relocation sites in VECTOR_LOAD_STORE: (offset, elf-reloc-type).
pub const VECTOR_LOAD_STORE_RELOCS: &[(u32, u32)] = &[
    (0x00, 41),
    (0x24, 42),
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Pattern {
    ScalarLoadStore,
    VectorLoadStore,
    ScalarAdd,
    EmptyRet,
}

impl Pattern {
    pub fn bytes(&self) -> &'static [u8] {
        match self {
            Pattern::ScalarLoadStore => SCALAR_LOAD_STORE,
            Pattern::VectorLoadStore => VECTOR_LOAD_STORE,
            Pattern::ScalarAdd => SCALAR_ADD,
            Pattern::EmptyRet => EMPTY_RET,
        }
    }
    pub fn relocs(&self) -> &'static [(u32, u32)] {
        match self {
            Pattern::ScalarLoadStore => SCALAR_LOAD_STORE_RELOCS,
            Pattern::VectorLoadStore => VECTOR_LOAD_STORE_RELOCS,
            _ => &[],
        }
    }
}

/// Classify a source .ll into one of the supported patterns, or None.
/// Very conservative: looks at the function body line by line.
pub fn classify_ll(src: &str) -> Option<Pattern> {
    let has_vec_load = src.contains("<16 x i32>") && src.contains("load");
    let has_vec_store = src.contains("<16 x i32>") && src.contains("store");
    let has_scalar_load = src.contains("load i32") && !src.contains("<16 x i32>");
    let has_scalar_store = src.contains("store i32") && !src.contains("<16 x i32>");
    let has_add = src.contains(" add i32 ") || src.contains(" add i32,");
    let has_ret_only = !has_scalar_load && !has_scalar_store
        && !has_vec_load && !has_vec_store && !has_add
        && src.contains("ret ");

    if has_vec_load && has_vec_store { return Some(Pattern::VectorLoadStore); }
    if has_scalar_load && has_scalar_store { return Some(Pattern::ScalarLoadStore); }
    if has_add { return Some(Pattern::ScalarAdd); }
    if has_ret_only { return Some(Pattern::EmptyRet); }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pattern_sizes() {
        assert_eq!(Pattern::ScalarLoadStore.bytes().len(), 48);
        assert_eq!(Pattern::VectorLoadStore.bytes().len(), 48);
        assert_eq!(Pattern::ScalarAdd.bytes().len(), 16);
        assert_eq!(Pattern::EmptyRet.bytes().len(), 4);
    }
    #[test]
    fn classify_scalar() {
        let ll = r#"define void @core() {
  %v = load i32, ptr @a
  store i32 %v, ptr @b
  ret void
}"#;
        assert_eq!(classify_ll(ll), Some(Pattern::ScalarLoadStore));
    }
    #[test]
    fn classify_vector() {
        let ll = r#"define void @core() {
  %v = load <16 x i32>, ptr @a
  store <16 x i32> %v, ptr @b
  ret void
}"#;
        assert_eq!(classify_ll(ll), Some(Pattern::VectorLoadStore));
    }
    #[test]
    fn classify_add() {
        let ll = "define i32 @core(i32 %a) { %r = add i32 %a, 1 ret i32 %r }";
        assert_eq!(classify_ll(ll), Some(Pattern::ScalarAdd));
    }
    #[test]
    fn classify_empty() {
        let ll = "define void @core() { ret void }";
        assert_eq!(classify_ll(ll), Some(Pattern::EmptyRet));
    }
    #[test]
    fn reloc_sites_bounded() {
        for p in &[Pattern::ScalarLoadStore, Pattern::VectorLoadStore] {
            for (off, _) in p.relocs() {
                assert!((*off as usize) < p.bytes().len());
            }
        }
    }
}
