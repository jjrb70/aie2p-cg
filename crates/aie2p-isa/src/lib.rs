use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

/// AIE2P VLIW slots, in the packet order Peano prints them:
///     nopa ; nopb ; nops ; nopx ; nopm ; nopv
/// When X and M are both idle the encoder may emit a combined `nopxm` to
/// shrink the packet, but logically they are two distinct slots.
/// Confirmed by disassembling real Peano objects under reference/.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Slot {
    A,
    B,
    S,
    X,
    M,
    V,
}

impl Slot {
    pub const ALL: [Slot; 6] = [Slot::A, Slot::B, Slot::S, Slot::X, Slot::M, Slot::V];
    pub const COUNT: usize = Self::ALL.len();
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RegBank {
    Scalar,
    Pointer,
    VecAM,
    VecBM,
    AccX,
    AccY,
    AccZ,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Operand {
    pub bank: RegBank,
    pub read: bool,
    pub write: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstrDesc {
    pub mnemonic: String,
    pub slot: Slot,
    pub latency: u8,
    pub operands: Vec<Operand>,
    /// Bitmask of resource units the instruction holds.
    pub resource_mask: u32,
    /// Little-endian encoding bits; bit N written into packet bit `base_bit + N`.
    pub encoding: Vec<EncodingField>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EncodingField {
    pub name: String,
    pub base_bit: u16,
    pub width: u8,
    pub value: Option<u64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct IsaTable {
    pub instrs: HashMap<String, InstrDesc>,
    /// Optional per-mnemonic 16-byte encoding fixtures reverse-engineered
    /// from Peano disassembly. When present, the encoder uses the fixture
    /// directly instead of OR-ing empty-packet with per-field bits.
    #[serde(default)]
    pub fixtures: HashMap<String, [u8; 16]>,
    /// Optional per-slot 16-byte ownership masks learned statistically from
    /// disassembly samples. A set bit means "this bit position belongs to
    /// the slot's encoding". Used when combining multiple slots in one
    /// packet to splice each fixture only into its own bits.
    #[serde(default)]
    pub slot_masks: HashMap<String, [u8; 16]>,
    /// Per-opcode operand-bit windows. A set bit position means "this is
    /// an operand bit, not opcode-invariant". Learned from samples that
    /// differ only in operands. User-supplied operand_bits are spliced
    /// into these windows at encode time.
    #[serde(default)]
    pub operand_masks: HashMap<String, [u8; 16]>,
    /// Pre-indexed library of observed `(mnem, args_text) -> operand_bits`
    /// tuples so the CLI can accept human args like "s0,r6" and splice the
    /// exact bits the Peano sample used for that register pair.
    #[serde(default)]
    pub operand_library: HashMap<String, HashMap<String, [u8; 16]>>,
    /// Per-opcode, per-operand-position, per-register-token bit patterns.
    /// Enables free register synthesis: compose operand bits from
    /// individual positions even when the exact combination was never
    /// observed. `register_encodings[mnem][position].tokens[regname]`.
    #[serde(default)]
    pub register_encodings: HashMap<String, Vec<RegisterPosition>>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RegisterPosition {
    pub tokens: HashMap<String, [u8; 16]>,
    pub bit_mask: [u8; 16],
}

#[derive(Debug, thiserror::Error)]
pub enum IsaError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
    #[error("mnemonic not found: {0}")]
    Missing(String),
}

impl IsaTable {
    pub fn load_json(path: &Path) -> Result<Self, IsaError> {
        let f = std::fs::File::open(path)?;
        Ok(serde_json::from_reader(f)?)
    }

    pub fn get(&self, mnem: &str) -> Result<&InstrDesc, IsaError> {
        self.instrs
            .get(mnem)
            .ok_or_else(|| IsaError::Missing(mnem.into()))
    }

    pub fn by_slot(&self, slot: Slot) -> impl Iterator<Item = &InstrDesc> {
        self.instrs.values().filter(move |d| d.slot == slot)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_all_covers_six() {
        assert_eq!(Slot::ALL.len(), 6);
        assert_eq!(Slot::COUNT, 6);
    }

    #[test]
    fn empty_table_rejects_unknown() {
        let t = IsaTable::default();
        assert!(t.get("nop").is_err());
    }
}
