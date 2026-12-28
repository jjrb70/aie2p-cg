//! Textual LLVM-IR (.ll) front-end.
//!
//! Reads a subset of LLVM IR — single function, no PHI, no calls —
//! and emits an aie2p-sched `Dag`. Enough to drive scheduler/encoder
//! tests on real Peano-output snippets.
//!
//! Recognised mapping (LLVM → AIE2P mnemonic):
//!   add / sub / and / or / xor / shl / lshr / ashr     -> add
//!   load                                               -> ld
//!   mul <N x iM>  (vector)                             -> vmul
//!   fmul / fma / llvm.fmuladd                          -> mac
//!   mul iM        (scalar)                             -> add       (ALU-shaped)
//!   ret / br / store                                   -> add       (fallback)

use aie2p_sched::{Dag, NodeId};
use std::collections::HashMap;

pub mod addrgen;
pub mod isel;
pub mod labels;
pub mod modulo_addr;

#[derive(Debug, thiserror::Error)]
pub enum FeError {
    #[error("no function body found")]
    NoBody,
}

pub fn parse_ll(src: &str) -> Result<Dag, FeError> {
    let mut dag = Dag::new();
    let mut name_to_id: HashMap<String, NodeId> = HashMap::new();
    let mut in_body = false;
    let mut found_any = false;

    for raw in src.lines() {
        let line = raw.trim();
        if line.starts_with("define ") {
            in_body = true;
            continue;
        }
        if !in_body {
            continue;
        }
        if line == "}" {
            break;
        }
        if line.is_empty() || line.starts_with(';') {
            continue;
        }
        // Basic-block label, e.g. "entry:" or "loop.body:"
        if line.ends_with(':') && !line.contains(' ') {
            continue;
        }
        // Control-flow terminators and bookkeeping ops have no AIE2P
        // VLIW analogue - DMA controls memory, return is implicit.
        let head = line.split_whitespace().next().unwrap_or("");
        if matches!(head, "ret" | "br" | "switch" | "unreachable" | "declare" | "attributes") {
            continue;
        }

        let (dst, rhs) = match line.split_once('=') {
            Some((d, r)) => (Some(d.trim().trim_start_matches('%').to_string()), r.trim()),
            None => (None, line),
        };

        let (mnem, reads) = classify(rhs, &name_to_id);
        let id = dag.push(&mnem, reads);
        if let Some(d) = dst {
            name_to_id.insert(d, id);
        }
        found_any = true;
    }

    if !found_any {
        return Err(FeError::NoBody);
    }
    Ok(dag)
}

fn classify(rhs: &str, env: &HashMap<String, NodeId>) -> (String, Vec<NodeId>) {
    let head = rhs.split_whitespace().next().unwrap_or("");
    // Real AIE2P intrinsic calls: `call ... @llvm.aie2p.<name>(...)` or
    // the underlying builtin `@__builtin_aie2p_<name>(...)`. Keep the full
    // intrinsic name so the ISA table can look it up.
    let mnem: String = if head == "call" || head == "tail" || head == "musttail" {
        if let Some(start) = rhs.find("@llvm.aie2p.") {
            let s = &rhs[start + 1..];
            let end = s.find('(').unwrap_or(s.len());
            let short = &s["llvm.aie2p.".len()..end];
            format!("__builtin_aie2p_{}", short.replace('.', "_"))
        } else if let Some(start) = rhs.find("@__builtin_aie2p_") {
            let s = &rhs[start + 1..];
            let end = s.find('(').unwrap_or(s.len());
            s[..end].to_string()
        } else if let Some(start) = rhs.find('@') {
            // Bare callee like `@vmac.f` or `@vadd.32` - the mnemonic
            // itself, as it appears in llvm-objdump disassembly. Used so
            // that reverse-engineered fixtures are addressable from .ll.
            let s = &rhs[start + 1..];
            let end = s.find('(').unwrap_or(s.len());
            s[..end].to_string()
        } else {
            "add".to_string()
        }
    } else {
        // Point #4: instruction selection — type-aware LLVM-IR -> AIE2P.
        // Prefer vector-specific opcodes (vadd.32, vmul.f) when the IR
        // operand carries an `<N x TYPE>` shape; scalar opcodes otherwise.
        let is_vec = rhs.contains('<') && rhs.contains(" x ");
        let is_bf = rhs.contains("bfloat") || rhs.contains("bf16");
        let is_float = rhs.contains("float") || rhs.contains("double") || is_bf;
        match head {
            "load" if is_vec => "vlda",
            "load" => "ldb",
            "store" if is_vec => "vst",
            "store" => "st",
            "fmul" | "fma" | "llvm.fmuladd" if is_vec => "vmac.f",
            "fmul" | "fma" | "llvm.fmuladd" => "vmul.f",
            "fadd" if is_vec => "vadd.f",
            "fadd" => "vadd.f",
            "mul" if is_vec => "vmul.32",
            "add" if is_vec => "vadd.32",
            "sub" if is_vec => "vsub.32",
            "shl" if is_vec => "vlshl",
            "or" if is_vec => "vor",
            "xor" if is_vec => "vxor",
            "and" if is_vec => "vand",
            "getelementptr" => "padda",
            "or" => "or",
            "xor" => "xor",
            "and" => "and",
            "shl" | "lshr" | "ashr" => "lshl",
            "sub" => "sub",
            "mul" => "mul",
            "add" => "add",
            _ if is_float => "vmac.f",
            _ => "add",
        }
        .to_string()
    };
    let mut reads = Vec::new();
    for tok in rhs.split(|c: char| c == ',' || c.is_whitespace()) {
        if let Some(name) = tok.strip_prefix('%') {
            let name =
                name.trim_end_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '.');
            if let Some(id) = env.get(name) {
                reads.push(*id);
            }
        }
    }
    reads.sort();
    reads.dedup();
    (mnem, reads)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_tiny_add_chain() {
        let src = r#"
define i32 @f(i32 %a, i32 %b) {
entry:
  %x = add i32 %a, %b
  %y = add i32 %x, %b
  ret i32 %y
}
"#;
        let dag = parse_ll(src).unwrap();
        // ret is skipped (no VLIW analogue), so only the two adds remain.
        assert_eq!(dag.nodes.len(), 2);
        assert_eq!(dag.nodes[1].reads, vec![0]);
    }

    #[test]
    fn classifies_vector_mul_as_vmul_32() {
        let src = r#"
define <4 x i32> @f(<4 x i32> %a, <4 x i32> %b) {
  %x = mul <4 x i32> %a, %b
  ret <4 x i32> %x
}
"#;
        let dag = parse_ll(src).unwrap();
        // Point #4 selection: vector mul -> vmul.32 (real AIE2P opcode)
        assert_eq!(dag.nodes[0].mnemonic, "vmul.32");
    }

    #[test]
    fn classifies_scalar_fmul_as_vmul_f() {
        let src = r#"
define float @f(float %a, float %b) {
  %x = fmul float %a, %b
  ret float %x
}
"#;
        let dag = parse_ll(src).unwrap();
        // Point #4 selection: fmul -> vmul.f (scalar float goes through
        // the vector-float pipe on AIE2P; no dedicated scalar fmul).
        assert_eq!(dag.nodes[0].mnemonic, "vmul.f");
    }

    #[test]
    fn recognises_real_aie2p_intrinsic() {
        let src = r#"
define void @f() {
  %x = call i32 @llvm.aie2p.acquire(i32 0, i32 1)
  call void @llvm.aie2p.event(i32 0)
  ret void
}
"#;
        let dag = parse_ll(src).unwrap();
        assert_eq!(dag.nodes[0].mnemonic, "__builtin_aie2p_acquire");
        assert_eq!(dag.nodes[1].mnemonic, "__builtin_aie2p_event");
    }

    #[test]
    fn recognises_builtin_direct_call() {
        let src = r#"
define i64 @f() {
  %c = call i64 @__builtin_aie2p_fifo_ld_pop_()
  ret i64 %c
}
"#;
        let dag = parse_ll(src).unwrap();
        assert_eq!(dag.nodes[0].mnemonic, "__builtin_aie2p_fifo_ld_pop_");
    }
}
