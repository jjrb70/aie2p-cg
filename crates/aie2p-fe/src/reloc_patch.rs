//! Reloc-site patching for byte-exact pattern templates.
//!
//! Peano emits `.rela.text.core` entries for every address-bearing
//! `movxm p<n>, <sym>` immediate in the templates. Our templates carry
//! the same zero-filled immediate fields; we just need to publish the
//! matching reloc sites so the linker patches the real addresses in.
//!
//! Peano's observed sites for the supported patterns:
//!   ScalarLoadStore : (0x00, R_AIE_41, input),  (0x22, R_AIE_42, output)
//!   VectorLoadStore : (0x00, R_AIE_41, input),  (0x24, R_AIE_42, output)
//!
//! Both are 32-bit absolute relocs with addend 0.

use crate::patterns::Pattern;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RelocSite {
    pub offset: u32,
    pub r_type: u32,
    pub symbol: String,
    pub addend: i64,
}

/// Build the reloc-site list for a given pattern, with caller-supplied
/// symbol names for the load and store addresses. Returns an empty vec
/// for patterns that carry no memory references (e.g. ScalarAdd).
pub fn pattern_relocs(pat: Pattern, load_sym: &str, store_sym: &str) -> Vec<RelocSite> {
    let template_sites = pat.relocs();
    let mut out = Vec::with_capacity(template_sites.len());
    for (idx, (offset, r_type)) in template_sites.iter().enumerate() {
        // Convention: first site = load, second = store.
        let sym = if idx == 0 { load_sym } else { store_sym };
        out.push(RelocSite {
            offset: *offset,
            r_type: *r_type,
            symbol: sym.to_string(),
            addend: 0,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_load_store_matches_peano() {
        let r = pattern_relocs(Pattern::ScalarLoadStore, "input", "output");
        assert_eq!(r.len(), 2, "Peano emits 2 relocs for scalar passthrough");
        assert_eq!(r[0], RelocSite { offset: 0x00, r_type: 41, symbol: "input".into(),  addend: 0 });
        assert_eq!(r[1], RelocSite { offset: 0x22, r_type: 42, symbol: "output".into(), addend: 0 });
    }

    #[test]
    fn vector_load_store_matches_peano() {
        let r = pattern_relocs(Pattern::VectorLoadStore, "input", "output");
        assert_eq!(r.len(), 2);
        assert_eq!(r[0].offset, 0x00);
        assert_eq!(r[0].r_type, 41);
        assert_eq!(r[1].offset, 0x24); // vector template store offset
        assert_eq!(r[1].r_type, 42);
    }

    #[test]
    fn scalar_add_has_no_relocs() {
        let r = pattern_relocs(Pattern::ScalarAdd, "x", "y");
        assert!(r.is_empty());
    }

    #[test]
    fn empty_ret_has_no_relocs() {
        let r = pattern_relocs(Pattern::EmptyRet, "x", "y");
        assert!(r.is_empty());
    }

    #[test]
    fn symbol_names_propagate() {
        let r = pattern_relocs(Pattern::ScalarLoadStore, "my_in", "my_out");
        assert_eq!(r[0].symbol, "my_in");
        assert_eq!(r[1].symbol, "my_out");
    }

    #[test]
    fn offsets_within_template_body() {
        for pat in [Pattern::ScalarLoadStore, Pattern::VectorLoadStore] {
            let body_len = pat.bytes().len() as u32;
            for site in pattern_relocs(pat.clone(), "a", "b") {
                assert!(site.offset + 4 <= body_len,
                    "reloc at 0x{:x} for {:?} is out of bounds (body {} B)",
                    site.offset, pat, body_len);
            }
        }
    }

    #[test]
    fn reloc_types_are_r_aie_41_42() {
        for pat in [Pattern::ScalarLoadStore, Pattern::VectorLoadStore] {
            let r = pattern_relocs(pat, "a", "b");
            assert_eq!(r[0].r_type, 41, "first reloc = R_AIE_41 (load)");
            assert_eq!(r[1].r_type, 42, "second reloc = R_AIE_42 (store)");
        }
    }
}
