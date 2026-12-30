//! S12 vmac wire — honest-gap report + forward-facing encoder.
//!
//! **Research finding (2026-12-30):** no production call-site currently
//! carries the register-mapping information needed to drive
//! [`sem_vec_arith::VmacFSolo::encode`] from raw LLVM IR.
//! `chess_chain::detect_chain` (`crates/aie2p-fe/src/chess_chain.rs:149`)
//! recognises a vmac line only by counting it (`vmac_run += 1` at
//! line 152) and collapses the entire run into a single
//! `ChainOp::Vmac { count }` — the SSA operand text is dropped before
//! `template_bytes_for` (same file, line 220) ever runs. The two
//! register tables available in-tree —
//! `vec_regalloc::VecRegAlloc` (`crates/aie2p-fe/src/vec_regalloc.rs`,
//! round-robin allocator, lines 20–75) and `vec_operand_patch::patch_vmac`
//! (`crates/aie2p-fe/src/vec_operand_patch.rs`, L8 byte patcher, lines
//! 45–57) — are both only invoked from their own `#[cfg(test)]` blocks;
//! `grep -rn 'VecRegAlloc' --include=*.rs` outside those modules yields
//! nothing. `operand_patch::patch_intrinsic`
//! (`crates/aie2p-fe/src/operand_patch.rs`, lines 24–48) deliberately
//! covers event/acquire/release/put.ms only, no vmac branch. So the
//! wiring task reduces to: pick a `reg_ctx` shape, encode against it in
//! isolation, and document the chess_chain gap until someone threads an
//! allocator state through `ChessChain`. This file does that: it exposes
//! [`emit_vmac_from_llvm_ir`] + [`VmacRegCtx`] so the caller side exists
//! and is unit-tested, without yet touching chess_chain.
//!
//! When a real wiring lands, the plumbing is: extend `ChainOp::Vmac` to
//! carry the IR line (or a pre-resolved `VecOperands`), run a vmac-aware
//! pass that fills a `VmacRegCtx` by walking SSA defs → `VecRegAlloc`
//! slots, then route `template_bytes_for(ChainOp::Vmac …)` through
//! [`emit_vmac_from_llvm_ir`] instead of the current
//! `semantic_template("vmac8").or_else(semantic_template("vmac"))?`
//! static-blob path.

use std::collections::HashMap;

use crate::sem_vec_arith::VmacFSolo;

/// Physical register classification for an SSA operand. The AIE2P vmac
/// solo form takes two x-bank sources (`x1`, `x2`) and one dm-bank
/// accumulator (`dm_dst == dm_src`); mapping the three `<16 x float>`
/// SSA args onto those banks requires the classification, not just an
/// index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhysReg {
    /// `xN` vector source register, 0..16 (3-bit `x2`, 4-bit `x1`).
    Vec(u8),
    /// `dmN` accumulator register, 0..8.
    Acc(u8),
}

impl PhysReg {
    fn as_vec(self) -> Option<u8> {
        match self {
            PhysReg::Vec(n) => Some(n),
            _ => None,
        }
    }
    fn as_acc(self) -> Option<u8> {
        match self {
            PhysReg::Acc(n) => Some(n),
            _ => None,
        }
    }
}

/// Minimal register-mapping context the vmac encoder needs. Keyed by the
/// bare SSA name (no leading `%`). `r` is the scalar-shift immediate —
/// every Peano sample we have observed uses `r = 3`; encoding is
/// un-verified for other values (see [`VmacFSolo`] docs).
#[derive(Debug, Clone)]
pub struct VmacRegCtx {
    pub ssa_regs: HashMap<String, PhysReg>,
    pub r: u8,
}

/// Recognise `@llvm.aie2p.acc32.vmac*` LLVM IR text and emit the
/// 4-byte `VmacFSolo` packet Peano would emit, using `reg_ctx` to map
/// the three `<16 x float>` SSA operands to physical registers
/// (`%a → x1`, `%b → x2`, `%acc → dm_dst == dm_src`).
///
/// Returns `None` for any line that:
///   - does not call an `@llvm.aie2p.acc32.vmac*` intrinsic,
///   - does not expose exactly three `%ssa` operand tokens,
///   - names an operand that `reg_ctx.ssa_regs` does not resolve,
///   - resolves `%a` / `%b` to a non-vector reg, or `%acc` to a
///     non-accumulator reg.
pub fn emit_vmac_from_llvm_ir(ir_line: &str, reg_ctx: &VmacRegCtx) -> Option<Vec<u8>> {
    if !ir_line.contains("@llvm.aie2p.acc32.vmac") {
        return None;
    }
    let args = parse_ssa_args(ir_line)?;
    if args.len() != 3 {
        return None;
    }
    let x1 = reg_ctx.ssa_regs.get(&args[0])?.as_vec()?;
    let x2 = reg_ctx.ssa_regs.get(&args[1])?.as_vec()?;
    let dm = reg_ctx.ssa_regs.get(&args[2])?.as_acc()?;
    let solo = VmacFSolo {
        dm_dst: dm,
        dm_src: dm,
        x1,
        x2,
        r: reg_ctx.r,
    };
    Some(solo.encode().to_vec())
}

/// Extract every `%<ident>` token from the parenthesised arg list, in
/// source order. Returns `None` if there is no `(...)` pair.
fn parse_ssa_args(ir_line: &str) -> Option<Vec<String>> {
    let open = ir_line.find('(')?;
    let close = ir_line.rfind(')')?;
    if close <= open {
        return None;
    }
    let inner = &ir_line[open + 1..close];
    let mut out = Vec::new();
    for arg in inner.split(',') {
        if let Some(pct) = arg.find('%') {
            let tail = &arg[pct + 1..];
            let end = tail
                .find(|c: char| !(c.is_alphanumeric() || c == '_' || c == '.'))
                .unwrap_or(tail.len());
            let name = &tail[..end];
            if !name.is_empty() {
                out.push(name.to_string());
            }
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reuses the first Peano sample from
    /// `sem_vec_arith::vmac_f_solo_roundtrip_all_5_peano_samples`:
    /// `VmacFSolo { dm_dst: 0, dm_src: 0, x1: 10, x2: 4, r: 3 }`
    /// encodes to `[0x48, 0x81, 0x14, 0x18]`. Here the same bytes come
    /// out of the LLVM-IR wire once the ctx resolves each SSA name to
    /// the right bank.
    #[test]
    fn synthetic_ir_line_encodes_to_peano_sample_bytes() {
        let mut ssa = HashMap::new();
        ssa.insert("a".to_string(), PhysReg::Vec(10));
        ssa.insert("b".to_string(), PhysReg::Vec(4));
        ssa.insert("acc".to_string(), PhysReg::Acc(0));
        let ctx = VmacRegCtx { ssa_regs: ssa, r: 3 };

        let ir = "call void @llvm.aie2p.acc32.vmac.v16f32(\
                  <16 x float> %a, <16 x float> %b, <16 x float> %acc)";
        let got = emit_vmac_from_llvm_ir(ir, &ctx).expect("encode");
        assert_eq!(got, vec![0x48, 0x81, 0x14, 0x18]);
    }

    #[test]
    fn non_vmac_intrinsic_returns_none() {
        let ctx = VmacRegCtx { ssa_regs: HashMap::new(), r: 3 };
        assert!(emit_vmac_from_llvm_ir(
            "call void @llvm.aie2p.event(i32 1)", &ctx).is_none());
    }

    #[test]
    fn missing_ssa_mapping_returns_none() {
        // ctx has only %a and %b — %acc is unmapped.
        let mut ssa = HashMap::new();
        ssa.insert("a".to_string(), PhysReg::Vec(10));
        ssa.insert("b".to_string(), PhysReg::Vec(4));
        let ctx = VmacRegCtx { ssa_regs: ssa, r: 3 };
        let ir = "call void @llvm.aie2p.acc32.vmac.v16f32(\
                  <16 x float> %a, <16 x float> %b, <16 x float> %acc)";
        assert!(emit_vmac_from_llvm_ir(ir, &ctx).is_none());
    }

    #[test]
    fn wrong_bank_classification_returns_none() {
        // %acc resolved as Vec instead of Acc — encoder must refuse.
        let mut ssa = HashMap::new();
        ssa.insert("a".to_string(), PhysReg::Vec(10));
        ssa.insert("b".to_string(), PhysReg::Vec(4));
        ssa.insert("acc".to_string(), PhysReg::Vec(0));
        let ctx = VmacRegCtx { ssa_regs: ssa, r: 3 };
        let ir = "call void @llvm.aie2p.acc32.vmac.v16f32(\
                  <16 x float> %a, <16 x float> %b, <16 x float> %acc)";
        assert!(emit_vmac_from_llvm_ir(ir, &ctx).is_none());
    }

    #[test]
    fn parse_ssa_args_walks_three_operands() {
        let ir = "call void @llvm.aie2p.acc32.vmac.v16f32(\
                  <16 x float> %a, <16 x float> %b, <16 x float> %c)";
        assert_eq!(parse_ssa_args(ir), Some(vec![
            "a".into(), "b".into(), "c".into()
        ]));
    }

    /// Honest-gap marker: wiring into `chess_chain::ChainOp::Vmac` cannot
    /// land until that enum carries operand text (or a pre-resolved
    /// `VecOperands`). Flipping this to a real test needs the chain op
    /// to grow an `ir_line: String` field *and* a vmac-aware allocator
    /// pass to populate `VmacRegCtx`; neither exists yet. See file-level
    /// doc for the plan.
    #[test]
    #[ignore = "chess_chain::ChainOp::Vmac carries only a count, not \
                operand text — honest-gap until that enum is extended \
                with an IR line or a pre-resolved VecOperands slot."]
    fn chess_chain_vmac_uses_parametric_encoder() {
        unreachable!("placeholder: see #[ignore] reason");
    }
}
