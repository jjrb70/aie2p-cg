//! Phase S2 Week 4: Parser for LLVM IR call-argument lists.
//!
//! Extracts the integer immediate operands from a `call ... @fn(i32 N, i32 M, ...)`
//! source line so the operand-patchers (`operand_patch.rs`, `vec_operand_patch.rs`)
//! can splice them into byte templates.
//!
//! Scope: integer operands only. `null`, `undef`, `poison`, non-integer
//! types and SSA refs (`%x`) resolve to 0. Negative, decimal and 0x-hex
//! literals are supported.

/// Parse a single call's arg list, returning each resolved integer.
///
/// Accepts the full source line (with or without leading SSA assignment),
/// locates the first `(` ... `)` pair, splits on top-level commas and
/// parses the value token (the last whitespace-separated token in each arg).
pub fn parse_call_args(src_line: &str) -> Vec<i64> {
    let s = src_line.trim();
    let open = match s.find('(') {
        Some(i) => i,
        None => return Vec::new(),
    };
    // Find the matching close paren (no nested parens expected in LLVM arg lists
    // except inside constant expressions, which we don't support here).
    let close = match s[open + 1..].rfind(')') {
        Some(i) => open + 1 + i,
        None => return Vec::new(),
    };
    let args = &s[open + 1..close];
    if args.trim().is_empty() {
        return Vec::new();
    }

    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut cur = String::new();
    for ch in args.chars() {
        match ch {
            '(' | '<' | '{' | '[' => { depth += 1; cur.push(ch); }
            ')' | '>' | '}' | ']' => { depth -= 1; cur.push(ch); }
            ',' if depth == 0 => {
                out.push(parse_one(&cur));
                cur.clear();
            }
            _ => cur.push(ch),
        }
    }
    if !cur.trim().is_empty() {
        out.push(parse_one(&cur));
    }
    out
}

fn parse_one(arg: &str) -> i64 {
    // An LLVM arg is `<type> <value>`, e.g. `i32 5`, `i32 -1`, `i32 0x10`,
    // `ptr %x`, `i32 null`. The value is the last whitespace-separated
    // token (modulo trailing attributes like `noundef`, which we skip).
    let trimmed = arg.trim();
    if trimmed.is_empty() {
        return 0;
    }
    // Strip trailing attribute tokens (noundef, nonnull, zeroext etc.) —
    // treat the last token that parses as a number as the value.
    for tok in trimmed.rsplit(|c: char| c.is_whitespace()) {
        let t = tok.trim_end_matches(',');
        if let Some(v) = parse_literal(t) {
            return v;
        }
    }
    0
}

fn parse_literal(tok: &str) -> Option<i64> {
    let t = tok.trim();
    if t.is_empty() {
        return None;
    }
    // SSA ref, placeholder, type name, attribute: resolve to 0 only when
    // the whole token is one of these; otherwise leave it for later tokens.
    if matches!(t, "null" | "undef" | "poison" | "zeroinitializer" | "true") {
        return Some(if t == "true" { 1 } else { 0 });
    }
    if t == "false" {
        return Some(0);
    }
    if t.starts_with('%') || t.starts_with('@') {
        return Some(0);
    }
    // Hex: 0x1F / -0x1F
    let (neg, body) = match t.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, t),
    };
    let val = if let Some(hex) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()? as i64
    } else {
        body.parse::<i64>().ok()?
    };
    Some(if neg { -val } else { val })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simple_pair() {
        assert_eq!(parse_call_args("call void @f(i32 5, i32 7)"), vec![5, 7]);
    }

    #[test]
    fn negative_value() {
        assert_eq!(
            parse_call_args("call void @llvm.aie2p.acquire(i32 32, i32 -1)"),
            vec![32, -1]
        );
    }

    #[test]
    fn hex_value() {
        assert_eq!(parse_call_args("call void @f(i32 0x10, i32 0xff)"), vec![16, 255]);
    }

    #[test]
    fn event_single_arg() {
        assert_eq!(
            parse_call_args("call void @llvm.aie2p.event(i32 5)"),
            vec![5]
        );
    }

    #[test]
    fn with_ssa_assignment_prefix() {
        assert_eq!(
            parse_call_args("%r = call { i32, i32 } @llvm.aie2p.get.ss()"),
            Vec::<i64>::new()
        );
    }

    #[test]
    fn ssa_refs_resolve_to_zero() {
        // Peano may not emit these, but defensive: SSA operand → 0.
        assert_eq!(parse_call_args("call void @f(i32 %x, i32 7)"), vec![0, 7]);
    }

    #[test]
    fn null_undef_poison() {
        assert_eq!(parse_call_args("call void @f(ptr null, i32 undef, i32 poison)"),
                   vec![0, 0, 0]);
    }

    #[test]
    fn bool_literals() {
        assert_eq!(parse_call_args("call void @f(i1 true, i1 false)"), vec![1, 0]);
    }

    #[test]
    fn trailing_attributes_skipped() {
        assert_eq!(
            parse_call_args("call void @f(i32 noundef 42, i32 zeroext 7)"),
            vec![42, 7]
        );
    }

    #[test]
    fn empty_arg_list() {
        assert_eq!(parse_call_args("call void @f()"), Vec::<i64>::new());
    }

    #[test]
    fn missing_parens_returns_empty() {
        assert_eq!(parse_call_args("not a call"), Vec::<i64>::new());
    }

    #[test]
    fn put_ms_variant() {
        assert_eq!(
            parse_call_args("call void @llvm.aie2p.put.ms(i32 0, i32 42)"),
            vec![0, 42]
        );
    }
}
