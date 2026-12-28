//! Type-aware IR classifier.
//!
//! Sibling to `multi_classify`: walks an LLVM IR body and emits `TypedOp`
//! entries that carry element/vector type information. The caller maps
//! each `TypedOp` through `template_key()` to the right
//! `sem_*::template_for()` key — e.g. `load i8` → `"load_i8"`,
//! `load <16 x i32>` → `"vector_load_store"`.

/// LLVM IR type categories that aie2p-cg currently distinguishes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IrType {
    I1,
    I8,
    I16,
    I32,
    I64,
    F32,
    F64,
    /// The canonical 512-bit lane: `<16 x i32>`.
    Vec16I32,
    /// Any other `<N x i32>`.
    VecNI32(u32),
    /// Any other `<N x i<width>>` or `<N x f<width>>` we don't special-case.
    VecOther(String),
    Ptr,
    Void,
    Other(String),
}

/// Typed counterpart of `multi_classify::SemOp`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypedOp {
    Load { ty: IrType },
    Store { ty: IrType },
    Add { ty: IrType },
    Sub { ty: IrType },
    Mul { ty: IrType },
    FAdd { ty: IrType },
    FSub { ty: IrType },
    FMul { ty: IrType },
    And { ty: IrType },
    Or { ty: IrType },
    Xor { ty: IrType },
    Shl { ty: IrType },
    LShr { ty: IrType },
    AShr { ty: IrType },
    Icmp { ty: IrType },
    Fcmp { ty: IrType },
    Select { ty: IrType },
    Phi { ty: IrType },
    Alloca { ty: IrType },
    Gep { ty: IrType },
    Zext { from: IrType, to: IrType },
    Sext { from: IrType, to: IrType },
    Trunc { from: IrType, to: IrType },
    Bitcast { from: IrType, to: IrType },
    FpExt { from: IrType, to: IrType },
    FpTrunc { from: IrType, to: IrType },
    SiToFp { from: IrType, to: IrType },
    FpToSi { from: IrType, to: IrType },
    Br,
    Ret,
    Call(String),
    Unknown(String),
}

/// Parse one LLVM IR type token, consuming a single whitespace-separated
/// word or the full `<N x T>` vector form.
pub fn parse_type(s: &str) -> IrType {
    let t = s.trim().trim_end_matches(',');
    if t.starts_with('<') {
        // `<N x i32>`, `<N x float>`, etc.
        let inner = t.trim_start_matches('<').trim_end_matches('>').trim();
        let parts: Vec<&str> = inner.split_whitespace().collect();
        if parts.len() == 3 && parts[1] == "x" {
            if let Ok(n) = parts[0].parse::<u32>() {
                if parts[2] == "i32" {
                    return if n == 16 { IrType::Vec16I32 } else { IrType::VecNI32(n) };
                }
            }
        }
        return IrType::VecOther(t.to_string());
    }
    match t {
        "i1" => IrType::I1,
        "i8" => IrType::I8,
        "i16" => IrType::I16,
        "i32" => IrType::I32,
        "i64" => IrType::I64,
        "float" => IrType::F32,
        "double" => IrType::F64,
        "ptr" => IrType::Ptr,
        "void" => IrType::Void,
        _ => IrType::Other(t.to_string()),
    }
}

/// Walk one `define` body and yield typed ops, one per instruction line.
pub fn classify_body_typed(ll_src: &str) -> Vec<TypedOp> {
    let Some(body) = extract_body(ll_src) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for raw in body.lines() {
        let line = strip_comments(raw).trim();
        if line.is_empty() || line.ends_with(':') {
            continue;
        }
        if line.starts_with("declare")
            || line.starts_with("attributes ")
            || line.starts_with('!')
        {
            continue;
        }
        if let Some(op) = classify_line_typed(line) {
            out.push(op);
        }
    }
    out
}

fn extract_body(src: &str) -> Option<&str> {
    let define_at = src.find("define ")?;
    let brace_open = src[define_at..].find('{')? + define_at;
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
    if let Some(idx) = line.find(';') { &line[..idx] } else { line }
}

/// Split a rhs into tokens, keeping `<N x T>` vector forms as one token.
fn tokenize_angle_aware(rhs: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut buf = String::new();
    let mut angle_depth = 0i32;
    for c in rhs.chars() {
        match c {
            '<' => { angle_depth += 1; buf.push(c); }
            '>' => { angle_depth -= 1; buf.push(c); }
            ch if ch.is_whitespace() && angle_depth == 0 => {
                if !buf.is_empty() { out.push(std::mem::take(&mut buf)); }
            }
            _ => buf.push(c),
        }
    }
    if !buf.is_empty() { out.push(buf); }
    out
}

/// Locate the first type token in `rhs` by scanning past optional flags.
fn first_type(rhs: &str) -> IrType {
    let toks = tokenize_angle_aware(rhs);
    let mut iter = toks.iter();
    iter.next(); // opcode
    for tok in iter {
        if matches!(tok.as_str(), "nsw" | "nuw" | "exact" | "fast" | "nnan" | "ninf"
                        | "nsz" | "arcp" | "contract" | "afn" | "reassoc") {
            continue;
        }
        return parse_type(tok);
    }
    IrType::Other(String::new())
}

/// Parse `<op> <from_ty> <...> to <to_ty>` for cast instructions.
fn cast_types(rhs: &str) -> (IrType, IrType) {
    let parts = tokenize_angle_aware(rhs);
    let from = parts.get(1).map(|s| parse_type(s)).unwrap_or(IrType::Other(String::new()));
    let to_idx = parts.iter().position(|t| t == "to");
    let to = to_idx.and_then(|i| parts.get(i + 1)).map(|s| parse_type(s))
        .unwrap_or(IrType::Other(String::new()));
    (from, to)
}

/// `store <ty> %v, ptr %p` — the type is the second token.
fn store_type(rhs: &str) -> IrType {
    let toks = tokenize_angle_aware(rhs);
    let mut iter = toks.iter();
    iter.next(); // "store"
    for tok in iter {
        if matches!(tok.as_str(), "volatile" | "atomic") { continue; }
        return parse_type(tok);
    }
    IrType::Other(String::new())
}

/// `load <ty>, ptr %p` — type is first non-flag token after `load`.
fn load_type(rhs: &str) -> IrType {
    let toks = tokenize_angle_aware(rhs);
    let mut iter = toks.iter();
    iter.next(); // "load"
    for tok in iter {
        if matches!(tok.as_str(), "volatile" | "atomic") { continue; }
        return parse_type(tok);
    }
    IrType::Other(String::new())
}

/// `alloca <ty>[, i32 N]`.
fn alloca_type(rhs: &str) -> IrType {
    let toks = tokenize_angle_aware(rhs);
    let mut iter = toks.iter();
    iter.next();
    for tok in iter {
        if tok == "inalloca" { continue; }
        return parse_type(tok);
    }
    IrType::Other(String::new())
}

/// `getelementptr [inbounds] <ty>, ptr %p, ...`.
fn gep_type(rhs: &str) -> IrType {
    let toks = tokenize_angle_aware(rhs);
    let mut iter = toks.iter();
    iter.next();
    for tok in iter {
        if tok == "inbounds" { continue; }
        return parse_type(tok);
    }
    IrType::Other(String::new())
}

fn classify_line_typed(line: &str) -> Option<TypedOp> {
    let rhs = match line.find('=') {
        Some(idx) if line[..idx].trim_start().starts_with('%') => line[idx + 1..].trim_start(),
        _ => line,
    };
    let first = rhs.split_whitespace().next()?;

    Some(match first {
        "ret" => TypedOp::Ret,
        "br" => TypedOp::Br,
        "store" => TypedOp::Store { ty: store_type(rhs) },
        "load" => TypedOp::Load { ty: load_type(rhs) },
        "add" => TypedOp::Add { ty: first_type(rhs) },
        "sub" => TypedOp::Sub { ty: first_type(rhs) },
        "mul" => TypedOp::Mul { ty: first_type(rhs) },
        "fadd" => TypedOp::FAdd { ty: first_type(rhs) },
        "fsub" => TypedOp::FSub { ty: first_type(rhs) },
        "fmul" => TypedOp::FMul { ty: first_type(rhs) },
        "and" => TypedOp::And { ty: first_type(rhs) },
        "or" => TypedOp::Or { ty: first_type(rhs) },
        "xor" => TypedOp::Xor { ty: first_type(rhs) },
        "shl" => TypedOp::Shl { ty: first_type(rhs) },
        "lshr" => TypedOp::LShr { ty: first_type(rhs) },
        "ashr" => TypedOp::AShr { ty: first_type(rhs) },
        "icmp" => {
            let parts = tokenize_angle_aware(rhs);
            let ty = parts.get(2).map(|s| parse_type(s)).unwrap_or(IrType::Other(String::new()));
            TypedOp::Icmp { ty }
        }
        "fcmp" => {
            let parts = tokenize_angle_aware(rhs);
            let ty = parts.get(2).map(|s| parse_type(s)).unwrap_or(IrType::Other(String::new()));
            TypedOp::Fcmp { ty }
        }
        "select" => {
            let parts = tokenize_angle_aware(rhs);
            let ty = parts.get(3).map(|s| parse_type(s)).unwrap_or(IrType::Other(String::new()));
            TypedOp::Select { ty }
        }
        "phi" => TypedOp::Phi { ty: first_type(rhs) },
        "alloca" => TypedOp::Alloca { ty: alloca_type(rhs) },
        "getelementptr" => TypedOp::Gep { ty: gep_type(rhs) },
        "zext" => { let (f, t) = cast_types(rhs); TypedOp::Zext { from: f, to: t } }
        "sext" => { let (f, t) = cast_types(rhs); TypedOp::Sext { from: f, to: t } }
        "trunc" => { let (f, t) = cast_types(rhs); TypedOp::Trunc { from: f, to: t } }
        "bitcast" => { let (f, t) = cast_types(rhs); TypedOp::Bitcast { from: f, to: t } }
        "fpext" => { let (f, t) = cast_types(rhs); TypedOp::FpExt { from: f, to: t } }
        "fptrunc" => { let (f, t) = cast_types(rhs); TypedOp::FpTrunc { from: f, to: t } }
        "sitofp" => { let (f, t) = cast_types(rhs); TypedOp::SiToFp { from: f, to: t } }
        "fptosi" => { let (f, t) = cast_types(rhs); TypedOp::FpToSi { from: f, to: t } }
        "call" | "tail" | "musttail" | "notail" | "invoke" => parse_call(rhs),
        "unreachable" => return None,
        _ => TypedOp::Unknown(line.to_string()),
    })
}

fn parse_call(rhs: &str) -> TypedOp {
    for tok in rhs.split(|c: char| c.is_whitespace() || c == '(') {
        if let Some(name) = tok.strip_prefix('@') {
            let name = name.trim_end_matches(
                |c: char| !c.is_alphanumeric() && c != '.' && c != '_',
            );
            return TypedOp::Call(name.to_string());
        }
    }
    TypedOp::Call(String::new())
}

/// Map a typed op to the best-fitting `sem_*::template_for` key.
/// Return value borrows from `op` when the key is dynamic (`Call`); all
/// other variants return a static string literal.
pub fn template_key(op: &TypedOp) -> &str {
    match op {
        TypedOp::Load { ty } => match ty {
            IrType::I8 => "load_i8",
            IrType::I16 => "load_i16",
            IrType::I32 => "scalar_load_store",
            IrType::Vec16I32 | IrType::VecNI32(_) | IrType::VecOther(_) => "vector_load_store",
            _ => "scalar_load_store",
        },
        TypedOp::Store { ty } => match ty {
            IrType::I8 => "store_i8",
            IrType::I16 => "store_i16",
            IrType::I32 => "scalar_load_store",
            IrType::Vec16I32 | IrType::VecNI32(_) | IrType::VecOther(_) => "vector_load_store",
            _ => "scalar_load_store",
        },
        TypedOp::Add { ty } => match ty {
            IrType::Vec16I32 | IrType::VecNI32(_) => "vadd",
            _ => "add",
        },
        TypedOp::Sub { ty } => match ty {
            IrType::Vec16I32 | IrType::VecNI32(_) => "vsub",
            _ => "sub",
        },
        TypedOp::Mul { ty } => match ty {
            IrType::Vec16I32 | IrType::VecNI32(_) => "vmul",
            _ => "mul",
        },
        TypedOp::FAdd { .. } => "fadd",
        TypedOp::FSub { .. } => "fsub",
        TypedOp::FMul { .. } => "fmul",
        TypedOp::And { ty } => match ty {
            IrType::Vec16I32 | IrType::VecNI32(_) => "vand",
            _ => "and",
        },
        TypedOp::Or { .. } => "or",
        TypedOp::Xor { .. } => "xor",
        TypedOp::Shl { .. } => "shl",
        TypedOp::LShr { .. } => "lshr",
        TypedOp::AShr { .. } => "ashr",
        TypedOp::Icmp { .. } => "icmp_eq",
        TypedOp::Fcmp { .. } => "fcmp",
        TypedOp::Select { .. } => "select",
        TypedOp::Phi { .. } => "phi_i32",
        TypedOp::Alloca { .. } => "alloca_i32",
        TypedOp::Gep { .. } => "gep_offset",
        TypedOp::Zext { from, .. } => match from {
            IrType::I8 => "zext_i8_i32",
            _ => "zext_i16_i32",
        },
        TypedOp::Sext { from, .. } => match from {
            IrType::I8 => "sext_i8_i32",
            _ => "sext_i16_i32",
        },
        TypedOp::Trunc { .. } => "trunc_i32_i16",
        TypedOp::Bitcast { .. } => "bitcast_i32_float",
        TypedOp::FpExt { .. } => "fpext",
        TypedOp::FpTrunc { .. } => "fptrunc",
        TypedOp::SiToFp { .. } => "sitofp",
        TypedOp::FpToSi { .. } => "fptosi",
        TypedOp::Br => "br_unconditional",
        TypedOp::Ret => "",
        TypedOp::Call(name) => name.as_str(),
        TypedOp::Unknown(_) => "",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_simple_types() {
        assert_eq!(parse_type("i32"), IrType::I32);
        assert_eq!(parse_type("i8"), IrType::I8);
        assert_eq!(parse_type("float"), IrType::F32);
        assert_eq!(parse_type("ptr"), IrType::Ptr);
        assert_eq!(parse_type("void"), IrType::Void);
    }

    #[test]
    fn parse_vector_type() {
        assert_eq!(parse_type("<16 x i32>"), IrType::Vec16I32);
        assert_eq!(parse_type("<8 x i32>"), IrType::VecNI32(8));
    }

    #[test]
    fn load_width_variants() {
        let src = r#"
define void @f(ptr %p, ptr %q, ptr %r) {
  %a = load i8, ptr %p
  %b = load i16, ptr %q
  %c = load i32, ptr %r
  %d = load <16 x i32>, ptr %p
  ret void
}"#;
        let ops = classify_body_typed(src);
        assert_eq!(ops[0], TypedOp::Load { ty: IrType::I8 });
        assert_eq!(ops[1], TypedOp::Load { ty: IrType::I16 });
        assert_eq!(ops[2], TypedOp::Load { ty: IrType::I32 });
        assert_eq!(ops[3], TypedOp::Load { ty: IrType::Vec16I32 });
    }

    #[test]
    fn store_width_variants() {
        let src = r#"
define void @f(i8 %a, i16 %b, i32 %c, <16 x i32> %v, ptr %p) {
  store i8 %a, ptr %p
  store i16 %b, ptr %p
  store i32 %c, ptr %p
  store <16 x i32> %v, ptr %p
  ret void
}"#;
        let ops = classify_body_typed(src);
        assert_eq!(ops[0], TypedOp::Store { ty: IrType::I8 });
        assert_eq!(ops[1], TypedOp::Store { ty: IrType::I16 });
        assert_eq!(ops[2], TypedOp::Store { ty: IrType::I32 });
        assert_eq!(ops[3], TypedOp::Store { ty: IrType::Vec16I32 });
    }

    #[test]
    fn scalar_vs_vector_arith() {
        let src = r#"
define void @f(<16 x i32> %v, i32 %s) {
  %va = add <16 x i32> %v, %v
  %sa = add i32 %s, %s
  ret void
}"#;
        let ops = classify_body_typed(src);
        assert_eq!(ops[0], TypedOp::Add { ty: IrType::Vec16I32 });
        assert_eq!(ops[1], TypedOp::Add { ty: IrType::I32 });
    }

    #[test]
    fn cast_from_to_captured() {
        let src = r#"
define void @f(i8 %a, i16 %b, i32 %c) {
  %z = zext i8 %a to i32
  %s = sext i16 %b to i32
  %t = trunc i32 %c to i16
  %x = bitcast i32 %c to float
  ret void
}"#;
        let ops = classify_body_typed(src);
        assert_eq!(ops[0], TypedOp::Zext { from: IrType::I8, to: IrType::I32 });
        assert_eq!(ops[1], TypedOp::Sext { from: IrType::I16, to: IrType::I32 });
        assert_eq!(ops[2], TypedOp::Trunc { from: IrType::I32, to: IrType::I16 });
        assert_eq!(ops[3], TypedOp::Bitcast { from: IrType::I32, to: IrType::F32 });
    }

    #[test]
    fn float_arith() {
        let src = r#"
define void @f(float %a, float %b) {
  %x = fadd float %a, %b
  %y = fmul float %a, %b
  ret void
}"#;
        let ops = classify_body_typed(src);
        assert_eq!(ops[0], TypedOp::FAdd { ty: IrType::F32 });
        assert_eq!(ops[1], TypedOp::FMul { ty: IrType::F32 });
    }

    #[test]
    fn icmp_select_type_tracked() {
        let src = r#"
define i32 @f(i32 %a, i32 %b) {
  %c = icmp eq i32 %a, %b
  %r = select i1 %c, i32 %a, i32 %b
  ret i32 %r
}"#;
        let ops = classify_body_typed(src);
        assert_eq!(ops[0], TypedOp::Icmp { ty: IrType::I32 });
        assert_eq!(ops[1], TypedOp::Select { ty: IrType::I32 });
    }

    #[test]
    fn call_intrinsic_name_kept() {
        let src = r#"
define void @f() {
  call void @llvm.aie2p.event(i32 1)
  ret void
}"#;
        let ops = classify_body_typed(src);
        assert_eq!(ops[0], TypedOp::Call("llvm.aie2p.event".into()));
    }

    #[test]
    fn template_key_dispatch() {
        assert_eq!(template_key(&TypedOp::Load { ty: IrType::I8 }), "load_i8");
        assert_eq!(template_key(&TypedOp::Load { ty: IrType::I16 }), "load_i16");
        assert_eq!(template_key(&TypedOp::Load { ty: IrType::I32 }), "scalar_load_store");
        assert_eq!(
            template_key(&TypedOp::Load { ty: IrType::Vec16I32 }),
            "vector_load_store"
        );
        assert_eq!(template_key(&TypedOp::Add { ty: IrType::Vec16I32 }), "vadd");
        assert_eq!(template_key(&TypedOp::Add { ty: IrType::I32 }), "add");
        assert_eq!(
            template_key(&TypedOp::Zext { from: IrType::I8, to: IrType::I32 }),
            "zext_i8_i32"
        );
        assert_eq!(
            template_key(&TypedOp::Zext { from: IrType::I16, to: IrType::I32 }),
            "zext_i16_i32"
        );
    }

    #[test]
    fn mixed_realistic_body() {
        let src = r#"
define i32 @core(ptr %p) {
entry:
  %a = load i8, ptr %p
  %z = zext i8 %a to i32
  %b = load <16 x i32>, ptr %p
  store <16 x i32> %b, ptr %p
  call void @llvm.aie2p.event(i32 3)
  ret i32 %z
}"#;
        let ops = classify_body_typed(src);
        assert_eq!(ops.len(), 6);
        assert_eq!(ops[0], TypedOp::Load { ty: IrType::I8 });
        assert_eq!(ops[1], TypedOp::Zext { from: IrType::I8, to: IrType::I32 });
        assert_eq!(ops[2], TypedOp::Load { ty: IrType::Vec16I32 });
        assert_eq!(ops[3], TypedOp::Store { ty: IrType::Vec16I32 });
        assert_eq!(ops[4], TypedOp::Call("llvm.aie2p.event".into()));
        assert_eq!(ops[5], TypedOp::Ret);

        // Dispatcher keys per op
        assert_eq!(template_key(&ops[0]), "load_i8");
        assert_eq!(template_key(&ops[2]), "vector_load_store");
    }
}
