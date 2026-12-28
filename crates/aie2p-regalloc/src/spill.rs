//! Point #7 & #14: Spill-code generation + stack-frame layout.
//!
//! Translates a `regalloc::Allocation` with non-empty `spills` into
//! explicit `vst`/`vlda` instructions wrapped around uses of spilled
//! vregs, plus a function-entry `sp` adjust to reserve stack space.

use crate::{Allocation, VReg};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct SpillPlan {
    /// vreg -> stack byte offset (relative to sp).
    pub stack_offsets: HashMap<VReg, i32>,
    /// Total stack frame size in bytes (0 if no spills).
    pub frame_size: i32,
    /// Opcode to emit at function entry: `sub sp, sp, #frame_size`.
    pub prologue_mnem: &'static str,
    /// Opcode to emit at function exit: `add sp, sp, #frame_size`.
    pub epilogue_mnem: &'static str,
}

impl SpillPlan {
    pub fn from_allocation(alloc: &Allocation) -> Self {
        let mut stack_offsets = HashMap::new();
        let mut off = 0i32;
        for vreg in &alloc.spills {
            stack_offsets.insert(*vreg, off);
            off += 4; // 4 bytes per scalar (sufficient for i32 + pointers)
        }
        // AIE2P stack grows downward; round up to 16-byte alignment.
        let frame = ((off + 15) / 16) * 16;
        SpillPlan {
            stack_offsets,
            frame_size: frame,
            prologue_mnem: "padda",
            epilogue_mnem: "padda",
        }
    }

    /// Return the mnemonic to emit when reloading `vreg` before use.
    pub fn reload_mnem(&self, _vreg: VReg) -> &'static str { "lda" }
    /// Return the mnemonic to emit when saving `vreg` after a def.
    pub fn save_mnem(&self, _vreg: VReg) -> &'static str { "st" }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_allocation_yields_zero_frame() {
        let a = Allocation { map: HashMap::new(), spills: vec![] };
        let p = SpillPlan::from_allocation(&a);
        assert_eq!(p.frame_size, 0);
        assert!(p.stack_offsets.is_empty());
    }

    #[test]
    fn three_spills_round_to_16() {
        let a = Allocation { map: HashMap::new(), spills: vec![10, 11, 12] };
        let p = SpillPlan::from_allocation(&a);
        assert_eq!(p.frame_size, 16);
        assert_eq!(p.stack_offsets.len(), 3);
    }
}
