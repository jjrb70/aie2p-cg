//! Chess-intrinsic chain emitter for real AIE2P matmul-shaped kernels.
//!
//! Real Peano-compiled core bodies follow a stream chain:
//!   acquire(lock, -1) -> load/get_ss -> vmul/vmac* -> store/mcd_write
//!     -> release(lock, 1) -> (repeat per buffer) -> event -> ret
//!
//! This module detects such chains in chesslinked `.ll` text and emits
//! a composed byte body by splicing the matching per-intrinsic templates
//! through `composer::compose`. Operand immediates are patched via
//! `operand_patch::patch_intrinsic` where known.

use crate::{composer, operand_patch, semantic_template};

#[derive(Debug, Clone)]
pub enum ChainOp {
    Acquire { lock: i32, value: i32 },
    Load { ty: String },
    Vmac { count: u32 },
    Store { ty: String },
    Release { lock: i32, value: i32 },
    Event { num: i32 },
    GetSs,
    PutMs { stream: i32, value: i32 },
    ScdReadVec { stream: i32 },
    McdWriteVec { stream: i32 },
    SetCtrlReg,
}

#[derive(Debug, Clone, Default)]
pub struct ChessChain {
    pub ops: Vec<ChainOp>,
}

fn parse_i32(tok: &str) -> i32 {
    let t = tok.trim().trim_end_matches(',').trim_start_matches("i32").trim();
    let t = t.trim_start_matches("i1").trim();
    if let Some(stripped) = t.strip_prefix("-") {
        stripped.parse::<i32>().map(|x| -x).unwrap_or(0)
    } else {
        t.parse::<i32>().unwrap_or(0)
    }
}

fn args_of(line: &str) -> Vec<i32> {
    let open = line.find('(');
    let close = line.rfind(')');
    if let (Some(o), Some(c)) = (open, close) {
        if c > o {
            let inner = &line[o + 1..c];
            return inner
                .split(',')
                .map(|s| parse_i32(s))
                .collect();
        }
    }
    Vec::new()
}

/// Scan a chesslinked `.ll` body for the acq/load/vmac/store/rel pattern.
/// Returns `Some(chain)` if any aie2p intrinsic calls are present —
/// i.e. this looks like a chess-style kernel, not a trivial scalar body.
pub fn detect_chain(ll_src: &str) -> Option<ChessChain> {
    let mut chain = ChessChain::default();
    let mut vmac_run: u32 = 0;

    let flush_vmac = |chain: &mut ChessChain, run: &mut u32| {
        if *run > 0 {
            chain.ops.push(ChainOp::Vmac { count: *run });
            *run = 0;
        }
    };

    let mut saw_intrinsic = false;
    for raw in ll_src.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with(';') || line.starts_with("declare")
            || line.starts_with("target") || line.starts_with("source_filename")
            || line.starts_with("attributes") || line.starts_with("!")
            || line.starts_with("define") || line.starts_with("}")
        {
            continue;
        }

        if line.contains("@llvm.aie2p.acquire") {
            flush_vmac(&mut chain, &mut vmac_run);
            let a = args_of(line);
            chain.ops.push(ChainOp::Acquire {
                lock: a.first().copied().unwrap_or(0),
                value: a.get(1).copied().unwrap_or(-1),
            });
            saw_intrinsic = true;
        } else if line.contains("@llvm.aie2p.release") {
            flush_vmac(&mut chain, &mut vmac_run);
            let a = args_of(line);
            chain.ops.push(ChainOp::Release {
                lock: a.first().copied().unwrap_or(0),
                value: a.get(1).copied().unwrap_or(1),
            });
            saw_intrinsic = true;
        } else if line.contains("@llvm.aie2p.event") {
            flush_vmac(&mut chain, &mut vmac_run);
            let a = args_of(line);
            chain.ops.push(ChainOp::Event {
                num: a.first().copied().unwrap_or(1),
            });
            saw_intrinsic = true;
        } else if line.contains("@llvm.aie2p.get.ss") {
            flush_vmac(&mut chain, &mut vmac_run);
            chain.ops.push(ChainOp::GetSs);
            saw_intrinsic = true;
        } else if line.contains("@llvm.aie2p.put.ms") {
            flush_vmac(&mut chain, &mut vmac_run);
            let a = args_of(line);
            chain.ops.push(ChainOp::PutMs {
                stream: a.first().copied().unwrap_or(0),
                value: a.get(1).copied().unwrap_or(0),
            });
            saw_intrinsic = true;
        } else if line.contains("@llvm.aie2p.scd.read.vec") {
            flush_vmac(&mut chain, &mut vmac_run);
            let a = args_of(line);
            chain.ops.push(ChainOp::ScdReadVec {
                stream: a.first().copied().unwrap_or(0),
            });
            saw_intrinsic = true;
        } else if line.contains("@llvm.aie2p.mcd.write.vec") {
            flush_vmac(&mut chain, &mut vmac_run);
            let a = args_of(line);
            chain.ops.push(ChainOp::McdWriteVec {
                stream: a.first().copied().unwrap_or(0),
            });
            saw_intrinsic = true;
        } else if line.contains("@llvm.aie2p.set.ctrl.reg") {
            flush_vmac(&mut chain, &mut vmac_run);
            chain.ops.push(ChainOp::SetCtrlReg);
            saw_intrinsic = true;
        } else if line.contains(" load ") && line.contains("<16 x i32>") {
            flush_vmac(&mut chain, &mut vmac_run);
            chain.ops.push(ChainOp::Load { ty: "v16i32".into() });
        } else if line.contains(" store ") && line.contains("<16 x i32>") {
            flush_vmac(&mut chain, &mut vmac_run);
            chain.ops.push(ChainOp::Store { ty: "v16i32".into() });
        } else if line.contains(" load ") && line.contains("i32") {
            flush_vmac(&mut chain, &mut vmac_run);
            chain.ops.push(ChainOp::Load { ty: "i32".into() });
        } else if line.contains(" store ") && line.contains("i32") {
            flush_vmac(&mut chain, &mut vmac_run);
            chain.ops.push(ChainOp::Store { ty: "i32".into() });
        } else if line.contains("vmac") || line.contains("@llvm.aie2p.acc32")
            || line.contains("@llvm.fmuladd")
        {
            vmac_run += 1;
            saw_intrinsic = true;
        }
    }
    flush_vmac(&mut chain, &mut vmac_run);

    if !saw_intrinsic {
        return None;
    }
    Some(chain)
}

fn template_bytes_for(op: &ChainOp) -> Option<Vec<u8>> {
    match op {
        ChainOp::Acquire { lock, value } => {
            let t = semantic_template("llvm.aie2p.acquire")?;
            Some(operand_patch::patch_intrinsic(
                "llvm.aie2p.acquire",
                t,
                &[*lock as u32, *value as u32],
            ))
        }
        ChainOp::Release { lock, value } => {
            let t = semantic_template("llvm.aie2p.release")?;
            Some(operand_patch::patch_intrinsic(
                "llvm.aie2p.release",
                t,
                &[*lock as u32, *value as u32],
            ))
        }
        ChainOp::Event { num } => {
            let t = semantic_template("llvm.aie2p.event")?;
            Some(operand_patch::patch_intrinsic(
                "llvm.aie2p.event",
                t,
                &[*num as u32],
            ))
        }
        ChainOp::PutMs { stream, value } => {
            let t = semantic_template("llvm.aie2p.put.ms")?;
            Some(operand_patch::patch_intrinsic(
                "llvm.aie2p.put.ms",
                t,
                &[*stream as u32, *value as u32],
            ))
        }
        ChainOp::GetSs => semantic_template("llvm.aie2p.get.ss").map(|b| b.to_vec()),
        ChainOp::ScdReadVec { .. } => {
            semantic_template("llvm.aie2p.scd.read.vec").map(|b| b.to_vec())
        }
        ChainOp::McdWriteVec { .. } => {
            semantic_template("llvm.aie2p.mcd.write.vec").map(|b| b.to_vec())
        }
        ChainOp::SetCtrlReg => semantic_template("set_ctrl_reg").map(|b| b.to_vec()),
        ChainOp::Load { ty } => {
            if ty == "v16i32" {
                semantic_template("vector_load_store").map(|b| b.to_vec())
            } else {
                semantic_template("scalar_load_store").map(|b| b.to_vec())
            }
        }
        ChainOp::Store { ty } => {
            if ty == "v16i32" {
                semantic_template("vector_load_store").map(|b| b.to_vec())
            } else {
                semantic_template("scalar_load_store").map(|b| b.to_vec())
            }
        }
        ChainOp::Vmac { count } => {
            let t = semantic_template("vmac8")
                .or_else(|| semantic_template("vmac"))?;
            let mut out = Vec::with_capacity(t.len() * (*count as usize));
            for _ in 0..*count {
                out.extend_from_slice(t);
            }
            Some(out)
        }
    }
}

pub fn emit_chain(chain: &ChessChain) -> Vec<u8> {
    let bodies: Vec<Vec<u8>> = chain
        .ops
        .iter()
        .filter_map(template_bytes_for)
        .collect();
    if bodies.is_empty() {
        return composer::DEFAULT_PROLOGUE
            .iter()
            .chain(composer::DEFAULT_EPILOGUE.iter())
            .copied()
            .collect();
    }
    let refs: Vec<&[u8]> = bodies.iter().map(|v| v.as_slice()).collect();
    composer::compose(&refs).bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_acquire_release_chain() {
        let src = r#"
define void @core() {
entry:
  call void @llvm.aie2p.acquire(i32 48, i32 -1)
  %v = call <16 x i32> @llvm.aie2p.scd.read.vec(i32 0)
  call void @llvm.aie2p.mcd.write.vec(<16 x i32> %v, i32 0)
  call void @llvm.aie2p.release(i32 48, i32 1)
  call void @llvm.aie2p.event(i32 1)
  ret void
}
"#;
        let chain = detect_chain(src).expect("chain detected");
        assert!(chain.ops.len() >= 4);
        assert!(matches!(chain.ops[0], ChainOp::Acquire { lock: 48, value: -1 }));
        assert!(matches!(
            chain.ops.last().unwrap(),
            ChainOp::Event { num: 1 }
        ));
    }

    #[test]
    fn no_chain_for_scalar_body() {
        let src = r#"
define void @core() {
entry:
  %v = load i32, ptr @a, align 4
  store i32 %v, ptr @b, align 4
  ret void
}
"#;
        assert!(detect_chain(src).is_none());
    }

    #[test]
    fn emit_chain_produces_bytes() {
        let src = r#"
define void @core() {
  call void @llvm.aie2p.acquire(i32 48, i32 -1)
  call void @llvm.aie2p.event(i32 1)
  call void @llvm.aie2p.release(i32 48, i32 1)
  ret void
}
"#;
        let chain = detect_chain(src).unwrap();
        let bytes = emit_chain(&chain);
        assert!(bytes.len() > 48, "composed body should exceed single template");
    }

    #[test]
    fn real_kernel_emits_substantial_body() {
        let src = r#"
define void @core() {
  call void @llvm.aie2p.set.ctrl.reg(i32 0, i32 0)
  call void @llvm.aie2p.acquire(i32 48, i32 -1)
  call void @llvm.aie2p.acquire(i32 49, i32 -1)
  %v = call <16 x i32> @llvm.aie2p.scd.read.vec(i32 0)
  call void @llvm.aie2p.mcd.write.vec(<16 x i32> %v, i32 0)
  call void @llvm.aie2p.release(i32 48, i32 1)
  call void @llvm.aie2p.release(i32 49, i32 1)
  call void @llvm.aie2p.acquire(i32 50, i32 -1)
  call void @llvm.aie2p.release(i32 50, i32 1)
  call void @llvm.aie2p.event(i32 1)
  ret void
}
"#;
        let chain = detect_chain(src).unwrap();
        let bytes = emit_chain(&chain);
        // chesslinked_main_core_0_2.ll has 13 intrinsic calls; body must be
        // substantially larger than the ~60 B scalar-passthrough default.
        assert!(bytes.len() > 100, "got {} bytes, want > 100", bytes.len());
    }
}
