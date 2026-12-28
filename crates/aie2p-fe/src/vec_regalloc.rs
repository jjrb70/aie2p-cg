//! Vector register allocator for aie2p-cg matmul composition.
//!
//! AIE2P vector/accumulator bank sizes (from `aie2p-regalloc::AIE2P_BANKS`):
//!   - Scalar  r0..r31  (32)
//!   - Pointer p0..p7   (8)
//!   - VecAM   x0..x7   (sem_matmul src operands; width 8 in encoding)
//!   - VecBM   x0..x7   (ditto)
//!   - AccX    dm0..dm7 (vmac acc/dst)
//!   - AccY, AccZ       (reserved — matmul uses AccX)
//!
//! `vec_operand_patch::VecOperands` constrains:
//!   - dst, acc    < 8   (3-bit encoding)
//!   - src1, src2  < 16  (encoded across byte 1+2)
//!   - scalar      < 16  (4-bit encoding)
//!
//! Round-robin keeps consecutive vmacs distinct without liveness analysis;
//! for the matmul chains sem_matmul composes, N ≤ 8 is the common case so
//! modulo wrap does not collide.

use crate::vec_operand_patch::VecOperands;

#[derive(Debug, Clone, Copy)]
pub struct VecRegAlloc {
    pub next_x: u8,
    pub next_dm: u8,
    pub scalar_counter: u8,
}

impl Default for VecRegAlloc {
    fn default() -> Self {
        Self { next_x: 0, next_dm: 0, scalar_counter: 0 }
    }
}

impl VecRegAlloc {
    pub fn new() -> Self { Self::default() }

    /// Allocate a vector-source register (x0..x7). `hint` is unused today
    /// but reserved for future liveness-aware passes.
    pub fn alloc_vec_reg(&mut self, _hint: &str) -> u8 {
        let r = self.next_x % 8;
        self.next_x = self.next_x.wrapping_add(1);
        r
    }

    /// Allocate an accumulator/dst register (dm0..dm7). vmacs in a chain
    /// usually accumulate into the same acc; emit a dedicated `fresh_acc`
    /// call when a new chain starts.
    pub fn alloc_acc_reg(&mut self) -> u8 {
        let r = self.next_dm % 8;
        self.next_dm = self.next_dm.wrapping_add(1);
        r
    }

    /// Allocate a scalar companion register (r0..r15 slice). Only 4-bit
    /// encoding slot in `VecOperands::scalar`, so range is 0..16.
    pub fn alloc_scalar(&mut self) -> u8 {
        let r = self.scalar_counter % 16;
        self.scalar_counter = self.scalar_counter.wrapping_add(1);
        r
    }

    /// Hand back fresh operands for a single vmul: distinct dst and both
    /// vector sources; accumulator slot mirrors dst (vmul initialises it).
    pub fn fresh_vmul(&mut self) -> VecOperands {
        let dst = self.alloc_acc_reg();
        VecOperands::new(dst, dst, self.alloc_vec_reg("src1"), self.alloc_vec_reg("src2"), self.alloc_scalar())
    }

    /// Hand back operands for a vmac that accumulates into `acc` (reusing
    /// the prior op's dst): dst = acc, fresh src1/src2.
    pub fn next_vmac(&mut self, acc: u8) -> VecOperands {
        VecOperands::new(acc, acc, self.alloc_vec_reg("src1"), self.alloc_vec_reg("src2"), self.alloc_scalar())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vec_operand_patch::patch_vmac;

    #[test]
    fn alloc_vec_round_robin_over_8() {
        let mut a = VecRegAlloc::new();
        let regs: Vec<u8> = (0..16).map(|_| a.alloc_vec_reg("x")).collect();
        assert_eq!(&regs[0..8], &[0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(&regs[8..16], &[0, 1, 2, 3, 4, 5, 6, 7]);
    }

    #[test]
    fn alloc_acc_distinct_across_8() {
        let mut a = VecRegAlloc::new();
        let regs: Vec<u8> = (0..8).map(|_| a.alloc_acc_reg()).collect();
        for i in 0..8 {
            assert_eq!(regs[i], i as u8);
        }
    }

    #[test]
    fn alloc_scalar_wraps_at_16() {
        let mut a = VecRegAlloc::new();
        let regs: Vec<u8> = (0..32).map(|_| a.alloc_scalar()).collect();
        assert_eq!(regs[0], 0);
        assert_eq!(regs[15], 15);
        assert_eq!(regs[16], 0);
    }

    #[test]
    fn four_vmacs_in_a_row_have_distinct_dst_accs() {
        // Simulate composing a vmul followed by three vmacs, each
        // allocated via `alloc_acc_reg()`. Verify dst accs are distinct.
        let mut a = VecRegAlloc::new();
        let op0 = a.fresh_vmul();
        let op1 = VecOperands::new(a.alloc_acc_reg(), op0.dst, a.alloc_vec_reg("s"), a.alloc_vec_reg("s"), a.alloc_scalar());
        let op2 = VecOperands::new(a.alloc_acc_reg(), op1.dst, a.alloc_vec_reg("s"), a.alloc_vec_reg("s"), a.alloc_scalar());
        let op3 = VecOperands::new(a.alloc_acc_reg(), op2.dst, a.alloc_vec_reg("s"), a.alloc_vec_reg("s"), a.alloc_scalar());
        let dsts = [op0.dst, op1.dst, op2.dst, op3.dst];
        // All four distinct within the 0..8 window.
        for i in 0..4 {
            for j in (i + 1)..4 {
                assert_ne!(dsts[i], dsts[j], "dst collision at {}/{}", i, j);
            }
        }
    }

    #[test]
    fn next_vmac_keeps_acc_stable() {
        // Chain accumulates into a single acc across vmacs.
        let mut a = VecRegAlloc::new();
        let acc = a.alloc_acc_reg();
        let m0 = a.next_vmac(acc);
        let m1 = a.next_vmac(acc);
        let m2 = a.next_vmac(acc);
        assert_eq!(m0.dst, acc);
        assert_eq!(m1.dst, acc);
        assert_eq!(m2.dst, acc);
        // src operands should rotate even if dst is fixed.
        assert_ne!((m0.src1, m0.src2), (m1.src1, m1.src2));
    }

    #[test]
    fn allocated_operands_drive_valid_patch() {
        // The allocated ops must satisfy patch_vmac's range check:
        // dst/acc < 8, src1/src2 < 16, scalar < 16.
        let template = [0x08u8, 0x00, 0x00, 0x00];
        let mut a = VecRegAlloc::new();
        for _ in 0..4 {
            let ops = a.fresh_vmul();
            let patched = patch_vmac(&template, ops);
            assert!(patched.is_some(), "patch failed for {:?}", ops);
            let p = patched.unwrap();
            // byte 3 low 3 bits = dst
            assert_eq!(p[3] & 0x07, ops.dst);
        }
    }
}
