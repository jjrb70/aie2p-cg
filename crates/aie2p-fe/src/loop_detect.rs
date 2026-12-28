//! Loop detection on LLVM-IR source text.
//!
//! Scans a `define` body for back-edges: a `br label %X` instruction whose
//! target label was already seen earlier in the function. When present it
//! returns a [`LoopInfo`] with the loop-body label, the preheader label
//! (the basic block whose terminator jumps forward into the loop body),
//! and a best-effort trip count parsed from any `icmp <N>` compare that
//! guards the back-edge.
//!
//! Streaming kernels often have no bounded trip count (infinite `br label`
//! self-loop); for those [`LoopInfo::count`] is `0`, which the ZOL
//! prologue encoder treats as the max-count placeholder a linker fills in.

/// Information about the first loop found in a function body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopInfo {
    pub preheader: String,
    pub body_label: String,
    pub count: u32,
}

/// Returns `Some(LoopInfo)` for the first back-edge found inside the first
/// `define` block. `None` when the function is straight-line.
pub fn detect_loop(ll_src: &str) -> Option<LoopInfo> {
    let body = find_define_body(ll_src)?;

    // Walk the function line by line, tracking label order, back-edges,
    // and the most recent icmp/const pair for a trip-count estimate.
    let mut seen_labels: Vec<String> = Vec::new();
    let mut last_icmp_const: Option<i64> = None;
    seen_labels.push("0".into()); // implicit entry block

    for line in body.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with(';') {
            continue;
        }
        if let Some(label) = parse_label(t) {
            seen_labels.push(label);
            continue;
        }
        if let Some(cmp_c) = parse_icmp_const(t) {
            last_icmp_const = Some(cmp_c);
            continue;
        }
        // Branches: `br label %X` or `br i1 %c, label %T, label %F`
        for tgt in parse_branch_targets(t) {
            if seen_labels.iter().any(|l| l == &tgt) {
                // Back-edge: `tgt` is the loop body label; `current_label`
                // is the block whose terminator closes the loop.
                let preheader = find_preheader(&seen_labels, &tgt)
                    .unwrap_or_else(|| "0".into());
                let count = last_icmp_const
                    .and_then(|v| u32::try_from(v).ok())
                    .unwrap_or(0);
                return Some(LoopInfo {
                    preheader,
                    body_label: tgt,
                    count,
                });
            }
        }
    }
    None
}

/// Return the body (between `{` and `}`) of the first `define` in `src`.
fn find_define_body(src: &str) -> Option<&str> {
    let def_idx = src.find("define ")?;
    let rest = &src[def_idx..];
    let open = rest.find('{')?;
    // Match braces to find the terminating one.
    let bytes = rest.as_bytes();
    let mut depth = 0i32;
    for (i, &b) in bytes.iter().enumerate().skip(open) {
        match b {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&rest[open + 1..i]);
                }
            }
            _ => {}
        }
    }
    None
}

/// `7:` or `loop.body:` at the start of a line.
fn parse_label(line: &str) -> Option<String> {
    let colon = line.find(':')?;
    let head = &line[..colon];
    // Labels are identifier-like; reject lines with instruction keywords.
    if head.is_empty() || head.contains(' ') || head.contains('=') {
        return None;
    }
    // Avoid confusing IR comments like `attributes #0 = {` — they lack a
    // colon at that position. All real BB labels start at column 0.
    Some(head.to_string())
}

/// Extract the integer constant from `icmp <pred> i32 %x, <N>` or
/// `icmp <pred> i32 <N>, %x`. Returns None when both operands are regs.
fn parse_icmp_const(line: &str) -> Option<i64> {
    let i = line.find("icmp ")?;
    let tail = &line[i + 5..];
    // Skip predicate and type tokens: `icmp <pred> <ty> <op>, <op>`.
    let parts: Vec<&str> = tail.split_whitespace().collect();
    if parts.len() < 4 {
        return None;
    }
    // operands start after 2 tokens (pred, ty)
    let ops_joined = parts[2..].join(" ");
    for tok in ops_joined.split(',') {
        let tok = tok.trim().trim_end_matches(|c: char| !c.is_ascii_digit() && c != '-');
        let tok = tok.trim_start_matches('#');
        if let Ok(v) = tok.parse::<i64>() {
            return Some(v);
        }
    }
    None
}

/// All labels referenced by a `br` instruction (unconditional or conditional).
fn parse_branch_targets(line: &str) -> Vec<String> {
    if !line.starts_with("br ") && !line.starts_with("br\t") {
        return Vec::new();
    }
    let mut out = Vec::new();
    for piece in line.split("label").skip(1) {
        let p = piece.trim_start();
        let p = p.trim_start_matches('%');
        let end = p
            .find(|c: char| c == ',' || c == ' ' || c == '\t' || c == ')')
            .unwrap_or(p.len());
        let name = &p[..end];
        if !name.is_empty() {
            out.push(name.to_string());
        }
    }
    out
}

/// Preheader = the label appearing immediately before the loop body in
/// program order. For a simple `entry -> %7 -> %7` self-loop that is the
/// entry block, conventionally `0` in Peano's numbering.
fn find_preheader(seen: &[String], body: &str) -> Option<String> {
    let idx = seen.iter().position(|l| l == body)?;
    if idx == 0 {
        Some("0".into())
    } else {
        Some(seen[idx - 1].clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_self_loop() {
        let ll = r#"
define void @core() {
  br label %7
7:
  br label %7
}
"#;
        let info = detect_loop(ll).expect("should detect loop");
        assert_eq!(info.body_label, "7");
        assert_eq!(info.count, 0); // no icmp => unbounded
    }

    #[test]
    fn detects_counted_loop_with_icmp() {
        let ll = r#"
define void @core() {
  br label %loop
loop:
  %c = icmp ult i32 %i, 128
  br i1 %c, label %loop, label %done
done:
  ret void
}
"#;
        let info = detect_loop(ll).expect("should detect loop");
        assert_eq!(info.body_label, "loop");
        assert_eq!(info.count, 128);
    }

    #[test]
    fn no_loop_in_straight_line() {
        let ll = r#"
define void @core() {
  %v = load i32, ptr @a
  store i32 %v, ptr @b
  ret void
}
"#;
        assert!(detect_loop(ll).is_none());
    }

    #[test]
    fn preheader_is_block_before_body() {
        let ll = r#"
define void @core() {
  br label %mid
mid:
  br label %body
body:
  br label %body
}
"#;
        let info = detect_loop(ll).expect("loop");
        assert_eq!(info.body_label, "body");
        assert_eq!(info.preheader, "mid");
    }

    #[test]
    fn real_matmul_streaming_loop_detected() {
        // Shape taken from aiec_design.mlir.prj/chesslinked_main_core_0_2.ll.
        let ll = r#"
define void @core_0_2() {
  %1 = alloca i32
  br label %7
7:
  call void @llvm.aie2p.acquire(i32 51, i32 -1)
  br label %7
}
"#;
        let info = detect_loop(ll).expect("streaming loop must be detected");
        assert_eq!(info.body_label, "7");
        assert_eq!(info.count, 0);
    }
}
