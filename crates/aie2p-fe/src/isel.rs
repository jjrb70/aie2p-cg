//! Point #10: Runtime instruction-selection table.
//!
//! Loads `reference/isel_patterns.json` and exposes a pattern-matcher
//! that selects an AIE2P mnemonic for a given LLVM-IR right-hand side.

use serde::Deserialize;
use std::collections::HashMap;

#[derive(Debug, Clone, Deserialize)]
pub struct Pattern {
    pub ir: String,
    pub class: String,
    pub opcode: String,
    pub lanes: u32,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct IselTable {
    #[serde(default)]
    pub patterns: HashMap<String, Pattern>,
}

impl IselTable {
    pub fn load(path: &std::path::Path) -> Option<Self> {
        let s = std::fs::read_to_string(path).ok()?;
        let wrapper: serde_json::Value = serde_json::from_str(&s).ok()?;
        let patterns = wrapper.get("patterns")?;
        let table: HashMap<String, Pattern> = serde_json::from_value(patterns.clone()).ok()?;
        Some(IselTable { patterns: table })
    }

    /// Return the first pattern whose `ir` substring matches `rhs`.
    pub fn match_rhs(&self, rhs: &str) -> Option<&Pattern> {
        for p in self.patterns.values() {
            if rhs.contains(&p.ir) {
                return Some(p);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_and_match_vec_add() {
        let json = r#"{"patterns":{"add_v8i32":{"ir":"add <8 x i32>","class":"vec","opcode":"vadd.32","lanes":8}}}"#;
        let tmp = std::env::temp_dir().join("isel.json");
        std::fs::write(&tmp, json).unwrap();
        let t = IselTable::load(&tmp).unwrap();
        let m = t.match_rhs("add <8 x i32> %a, %b").unwrap();
        assert_eq!(m.opcode, "vadd.32");
    }
}
