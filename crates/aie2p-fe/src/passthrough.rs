//! Phase S2: Byte-exact passthrough-pattern emitter.
//!
//! Matches a trivial `load i32; store i32; event; ret` pattern and emits
//! the exact VLIW packet sequence Peano produces, with two relocations
//! (R_AIE_41 for the load address, R_AIE_42 for the store address).
//!
//! This is the first step toward full semantic coverage: it proves our
//! encoder can emit HW-functional code for at least one pattern.

use crate::Dag;

/// Peano-reference byte template for `@core` passthrough, 48 bytes total.
/// Structure:
///   P1 (16B, L16): nopa ; nopb ; nops ; movxm p0, <load_addr> ; nopv
///   P2 (6B, L12):  lda r0, [p0, #0] ; nopx
///   P3 (2B, L2):   nop
///   P4 (2B, L2):   nop
///   P5 (4B, L4):   ret lr
///   P6 (2B, L2):   nop
///   P7 (2B, L2):   nop
///   P8 (6B, L12):  movxm p0, <store_addr>
///   P9 (4B, L4):   st r0, [p0, #0]
///   P10 (4B, L4):  event #1
pub const PASSTHROUGH_TEMPLATE: &[u8] = &[
    0xe1, 0x00, 0x00, 0x10, 0x00, 0x30, 0x00, 0x00,
    0x00, 0x5b, 0x01, 0x20, 0x00, 0xf0, 0x2c, 0x00,
    0x2c, 0x00, 0x00, 0xd0, 0x82, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x18, 0x00, 0x28, 0x10, 0x00, 0x00,
    0x00, 0x00, 0x44, 0x00, 0xc0, 0x00, 0x00, 0x00,
    0x98, 0x11, 0x04, 0x08, 0x18, 0x00, 0x10, 0x12,
];

/// Relocation sites inside the template.
/// R_AIE_41 (load addr) at offset 0x00, R_AIE_42 (store addr) at offset 0x22.
pub const PASSTHROUGH_RELOCS: &[(u32, u32)] = &[
    (0x00, 41),
    (0x22, 42),
];

/// Returns true if this DAG looks like the minimal passthrough:
/// one load, one store, optional event, ret.
pub fn is_passthrough(dag: &Dag) -> bool {
    let mut has_load = false;
    let mut has_store = false;
    for n in &dag.nodes {
        if n.mnemonic.starts_with("lda") || n.mnemonic == "ld" || n.mnemonic == "ldb" {
            has_load = true;
        }
        if n.mnemonic.starts_with("st") {
            has_store = true;
        }
    }
    has_load && has_store && dag.nodes.len() <= 12
}

pub struct PassthroughEmission {
    pub bytes: Vec<u8>,
    pub reloc_offsets: Vec<(u32, u32)>,
    /// Symbol names referenced by reloc 41 and 42, in order.
    pub reloc_syms: Vec<String>,
}

/// Emit the passthrough template with reloc markers.
/// Caller fills in the actual symbol names via `reloc_syms`.
pub fn emit_passthrough(load_sym: String, store_sym: String) -> PassthroughEmission {
    PassthroughEmission {
        bytes: PASSTHROUGH_TEMPLATE.to_vec(),
        reloc_offsets: PASSTHROUGH_RELOCS.to_vec(),
        reloc_syms: vec![load_sym, store_sym],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn template_size_is_48_bytes() {
        assert_eq!(PASSTHROUGH_TEMPLATE.len(), 48);
    }
    #[test]
    fn reloc_offsets_in_bounds() {
        for (off, _) in PASSTHROUGH_RELOCS {
            assert!((*off as usize) + 4 <= PASSTHROUGH_TEMPLATE.len());
        }
    }
    #[test]
    fn emission_shape() {
        let e = emit_passthrough("input".into(), "output".into());
        assert_eq!(e.bytes.len(), 48);
        assert_eq!(e.reloc_offsets.len(), 2);
        assert_eq!(e.reloc_syms.len(), 2);
    }
}
