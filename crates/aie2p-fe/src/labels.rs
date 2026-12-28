//! Point #17: Multi-BB label tracker.
//!
//! Collects `label:` lines from LLVM-IR and the `br label %foo` /
//! `br i1 %c, label %yes, label %no` instructions. The parser emits
//! marker-nodes (`j <label>`, `jnz <label>`) so the scheduler keeps
//! control-flow operations in order.

use std::collections::HashMap;

#[derive(Debug, Default)]
pub struct Labels {
    /// Label name -> node index at which that label starts.
    pub label_pos: HashMap<String, u32>,
    /// (branch_node_index, target_label) pairs recorded for later reloc.
    pub pending: Vec<(u32, String)>,
}

impl Labels {
    pub fn parse(src: &str) -> Self {
        let mut l = Labels::default();
        let mut idx = 0u32;
        for raw in src.lines() {
            let line = raw.trim();
            if line.ends_with(':') && !line.contains(' ') {
                let name = line.trim_end_matches(':').trim_start_matches('%');
                l.label_pos.insert(name.to_string(), idx);
                continue;
            }
            if line.starts_with("br ") {
                // branch instructions: `br label %foo` or `br i1 %c, label %yes, label %no`
                for tok in line.split(',') {
                    if let Some(off) = tok.find("label %") {
                        let rest = &tok[off + "label %".len()..];
                        let name: String = rest.chars()
                            .take_while(|c| c.is_alphanumeric() || *c == '_' || *c == '.')
                            .collect();
                        if !name.is_empty() {
                            l.pending.push((idx, name));
                        }
                    }
                }
                idx += 1; // branch itself is one marker node
                continue;
            }
            // Skip labels, empty, comment; count instruction lines
            if line.is_empty() || line.starts_with(';') || line == "}" { continue; }
            idx += 1;
        }
        l
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_br_targets() {
        let src = r#"
define void @f() {
entry:
  br label %loop
loop:
  %x = add i32 0, 1
  br i1 %c, label %loop, label %done
done:
  ret void
}
"#;
        let l = Labels::parse(src);
        assert!(l.label_pos.contains_key("entry"));
        assert!(l.label_pos.contains_key("loop"));
        assert!(l.label_pos.contains_key("done"));
        assert!(!l.pending.is_empty());
    }
}
