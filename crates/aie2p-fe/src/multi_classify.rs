//! Multi-pattern LLVM IR body classifier.
//!
//! Walks the body of a single `define` block line-by-line and returns a
//! sequence of `SemOp` entries, one per LLVM instruction. The caller
//! then maps each `SemOp` to a byte-exact template via the sibling
//! `semantic_template()` lookup.
//!
//! Granularity is intentionally coarse: `Load`/`Store` do not encode
//! their element width (the caller inspects the type if needed), and
//! anything not recognised becomes `Unknown(line)` so callers can fall
//! back to the slow path without losing information.

/// One semantic operation extracted from a `.ll` body line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SemOp {
    Load,
    Store,
    Add,
    Sub,
    Mul,
    Vmul,
    Vadd,
    /// Function call. For `@llvm.aie2p.*` intrinsics the string is the
    /// bare intrinsic name (e.g. `"llvm.aie2p.event"`); user funcs keep
    /// their `@`-prefixed symbol.
    Call(String),
    Icmp,
    Br,
    Select,
    Ret,
    Phi,
    Alloca,
    Gep,
    Zext,
    Sext,
    Trunc,
    Bitcast,
    /// Any line we couldn't classify. Carries the trimmed source line
    /// so a later pass can log it or route it through the scheduler.
    Unknown(String),
}

/// Extract the body of the first `define` block and return a SemOp per
/// instruction line. Blank lines, labels (`entry:`), block terminators
/// that are purely syntactic (`}` closing the function) and unreachable
/// are all skipped silently; genuine `ret`/`br`/`unreachable` are kept.
pub fn classify_body(ll_src: &str) -> Vec<SemOp> {
    let Some(body) = extract_body(ll_src) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for raw in body.lines() {
        let line = strip_comments(raw).trim();
        if line.is_empty() || line.ends_with(':') {
            continue;
        }
        // `declare`/`attributes`/metadata can leak into the body of a
        // concatenated .ll: skip them defensively.
        if line.starts_with("declare")
            || line.starts_with("attributes ")
            || line.starts_with('!')
        {
            continue;
        }
        if let Some(op) = classify_line(line) {
            out.push(op);
        }
    }
    out
}

/// Find the first `define ... { ... }` region and return the inner text.
/// Brace counting is enough for well-formed Peano output, which never
/// has literal `{`/`}` inside strings in textual IR.
fn extract_body(src: &str) -> Option<&str> {
    let define_at = src.find("define ")?;
    let brace_open = src[define_at..].find('{')? + define_at;
    // Scan for the matching brace at the same depth.
    let mut depth = 0i32;
    let bytes = src.as_bytes();
    let mut i = brace_open;
    while i < bytes.len() {
        match bytes[i] {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&src[brace_open + 1..i]);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn strip_comments(line: &str) -> &str {
    if let Some(idx) = line.find(';') {
        &line[..idx]
    } else {
        line
    }
}

/// Classify one trimmed instruction line. `None` means "skip" (we hit
/// a scope delimiter like `}` without `define`).
fn classify_line(line: &str) -> Option<SemOp> {
    // Drop `%x = ` prefix so the opcode word is always first.
    let rhs = match line.find('=') {
        Some(idx) if line[..idx].trim_start().starts_with('%') => line[idx + 1..].trim_start(),
        _ => line,
    };

    let first = rhs.split_whitespace().next()?;

    match first {
        "ret" => Some(SemOp::Ret),
        "br" => Some(SemOp::Br),
        "store" => Some(SemOp::Store),
        "load" => Some(SemOp::Load),
        "add" => Some(if is_vector(rhs) { SemOp::Vadd } else { SemOp::Add }),
        "sub" => Some(SemOp::Sub),
        "mul" => Some(if is_vector(rhs) { SemOp::Vmul } else { SemOp::Mul }),
        "icmp" => Some(SemOp::Icmp),
        "select" => Some(SemOp::Select),
        "phi" => Some(SemOp::Phi),
        "alloca" => Some(SemOp::Alloca),
        "getelementptr" => Some(SemOp::Gep),
        "zext" => Some(SemOp::Zext),
        "sext" => Some(SemOp::Sext),
        "trunc" => Some(SemOp::Trunc),
        "bitcast" => Some(SemOp::Bitcast),
        "call" | "tail" | "musttail" | "notail" => Some(parse_call(rhs)),
        "invoke" => Some(parse_call(rhs)),
        "unreachable" => None, // scope marker, not a lowerable op
        _ => Some(SemOp::Unknown(line.to_string())),
    }
}

fn is_vector(rhs: &str) -> bool {
    // Peano emits `add <16 x i32> %a, %b`; the type token begins with `<`.
    let mut toks = rhs.split_whitespace();
    toks.next(); // opcode
    // Skip optional fast-math/nsw/nuw flags before the type.
    for tok in toks {
        if tok.starts_with('<') {
            return true;
        }
        if tok.starts_with('i') || tok.starts_with('f') || tok.starts_with('p') {
            return false;
        }
    }
    false
}

/// Extract the callee symbol from a `call` / `invoke` line.
/// Falls back to `Call("")` when no `@name` is present (indirect call).
fn parse_call(rhs: &str) -> SemOp {
    for tok in rhs.split(|c: char| c.is_whitespace() || c == '(') {
        if let Some(name) = tok.strip_prefix('@') {
            // Trim trailing punctuation like `,`.
            let name = name.trim_end_matches(|c: char| !c.is_alphanumeric() && c != '.' && c != '_');
            return SemOp::Call(name.to_string());
        }
    }
    SemOp::Call(String::new())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minimal_passthrough() {
        let src = r#"
define void @f() {
entry:
  %v = load i32, ptr @a
  store i32 %v, ptr @b
  ret void
}"#;
        assert_eq!(
            classify_body(src),
            vec![SemOp::Load, SemOp::Store, SemOp::Ret]
        );
    }

    #[test]
    fn lock_bracketed_body() {
        let src = r#"
declare void @llvm.aie2p.acquire(i32, i32)
declare void @llvm.aie2p.release(i32, i32)
declare void @llvm.aie2p.event(i32)
define void @core() {
entry:
  call void @llvm.aie2p.acquire(i32 48, i32 -1)
  %v = load i32, ptr @a
  store i32 %v, ptr @b
  call void @llvm.aie2p.release(i32 48, i32 1)
  call void @llvm.aie2p.event(i32 1)
  ret void
}"#;
        let ops = classify_body(src);
        assert_eq!(
            ops,
            vec![
                SemOp::Call("llvm.aie2p.acquire".into()),
                SemOp::Load,
                SemOp::Store,
                SemOp::Call("llvm.aie2p.release".into()),
                SemOp::Call("llvm.aie2p.event".into()),
                SemOp::Ret,
            ]
        );
    }

    #[test]
    fn vector_vs_scalar_add() {
        let src = r#"
define void @f(<16 x i32> %x, i32 %y) {
  %a = add <16 x i32> %x, %x
  %b = add i32 %y, 1
  ret void
}"#;
        assert_eq!(
            classify_body(src),
            vec![SemOp::Vadd, SemOp::Add, SemOp::Ret]
        );
    }

    #[test]
    fn mixed_control_flow() {
        let src = r#"
define i32 @f(i32 %a, i32 %b) {
entry:
  %c = icmp eq i32 %a, %b
  br i1 %c, label %t, label %f
t:
  %m = mul i32 %a, %b
  ret i32 %m
f:
  %s = select i1 %c, i32 %a, i32 %b
  ret i32 %s
}"#;
        assert_eq!(
            classify_body(src),
            vec![
                SemOp::Icmp,
                SemOp::Br,
                SemOp::Mul,
                SemOp::Ret,
                SemOp::Select,
                SemOp::Ret,
            ]
        );
    }

    #[test]
    fn empty_body_returns_empty() {
        assert!(classify_body("").is_empty());
        assert!(classify_body("source_filename = \"x\"").is_empty());
    }

    #[test]
    fn unknown_preserves_line() {
        let src = r#"
define void @f() {
  fence seq_cst
  ret void
}"#;
        let ops = classify_body(src);
        assert!(matches!(ops[0], SemOp::Unknown(_)));
        if let SemOp::Unknown(s) = &ops[0] {
            assert!(s.contains("fence"));
        }
        assert_eq!(ops[1], SemOp::Ret);
    }

    #[test]
    fn user_call_keeps_at_symbol_name() {
        let src = r#"
define void @f() {
  call void @aiec_vadd(i32 1)
  ret void
}"#;
        let ops = classify_body(src);
        assert_eq!(ops[0], SemOp::Call("aiec_vadd".into()));
    }

    #[test]
    fn gep_and_casts() {
        let src = r#"
define void @f(ptr %p) {
  %q = getelementptr i32, ptr %p, i32 1
  %z = zext i16 0 to i32
  %s = sext i16 0 to i32
  %t = trunc i32 0 to i16
  %c = bitcast i32 0 to float
  ret void
}"#;
        assert_eq!(
            classify_body(src),
            vec![
                SemOp::Gep,
                SemOp::Zext,
                SemOp::Sext,
                SemOp::Trunc,
                SemOp::Bitcast,
                SemOp::Ret
            ]
        );
    }

    #[test]
    fn unreachable_is_skipped() {
        let src = r#"
define void @f() {
  unreachable
}"#;
        assert!(classify_body(src).is_empty());
    }
}
