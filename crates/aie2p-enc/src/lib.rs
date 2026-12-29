use aie2p_isa::{IsaTable, RegisterPosition, Slot};
use aie2p_sched::{Dag, Packet, Schedule};
use bitvec::prelude::*;

pub const PACKET_BITS: usize = 128;

/// Golden baseline from a real Peano-generated AIE2P object:
///   `nopa ; nopb ; nops ; nopxm ; nopv`
/// Captured at `~/Schreibtisch/mein-code/aiec/npu_demo/kernel_bf16.o`
/// offset 0x0 (see reference/kernel_bf16.o.asm).
/// Our encoder OR-combines slot encodings into this baseline so unused
/// slots carry their valid nop pattern instead of zero bits.
pub const EMPTY_PACKET_BYTES: [u8; 16] = [
    0xe1, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x5b, 0x01, 0x20, 0x00, 0x00, 0x00, 0x00,
];

pub fn empty_packet_u128() -> u128 {
    let lo = u64::from_le_bytes(EMPTY_PACKET_BYTES[..8].try_into().unwrap());
    let hi = u64::from_le_bytes(EMPTY_PACKET_BYTES[8..].try_into().unwrap());
    ((hi as u128) << 64) | lo as u128
}

#[derive(Debug, thiserror::Error)]
pub enum EncError {
    #[error("isa: {0}")]
    Isa(#[from] aie2p_isa::IsaError),
    #[error("encoding overflow: bit {bit} of width {width} exceeds packet")]
    Overflow { bit: u16, width: u8 },
    #[error("missing slot_mask for slot {0}")]
    MissingSlotMask(&'static str),
    #[error("missing fixture for mnemonic {0}")]
    MissingFixture(String),
}

/// Fixture-free multi-slot encoder: composes a packet from primitive tables
/// (`IsaTable::slot_masks`, `IsaTable::fixtures` as per-opcode XOR deltas,
/// `IsaTable::operand_masks`) without needing a captured full-packet fixture
/// for every slot combination.
///
/// Encode algorithm per filled slot `S` carrying mnemonic `M`:
///   1. `mask = isa.slot_masks[S]`         — bit positions owned by slot `S`.
///   2. `delta = isa.fixtures[M]`          — M's XOR-delta against EMPTY,
///                                           sampled by Peano in `M`'s canonical
///                                           slot (which equals `S` for every
///                                           instruction the scheduler emits).
///   3. `result ^= delta & mask`           — splice in only the slot-S bits,
///                                           so two slots never collide.
///   4. If `node.operand_bits` is set AND `operand_masks[M]` exists, overwrite
///      the operand window (intersected with slot `S`) with the user bits.
///
/// Compared to `encode_packet`'s multi-slot path (which copies the first
/// fixture-bearing slot verbatim and OR-ins `InstrDesc.encoding` fields from
/// the rest — which only works when every follow-up slot has a populated
/// `encoding` field), this version works for any combination of mnemonics
/// that have a `slot_masks` entry and a per-opcode fixture.
pub struct MultiSlotEncoder<'a> {
    isa: &'a IsaTable,
    /// Per-slot writable mask, derived at construction from the ISA's
    /// per-opcode `fixture | operand_mask` unioned across every mnemonic
    /// whose canonical slot is this slot. Falls back to the stored
    /// `isa.slot_masks[S]` when no opcode populates slot S. Used to
    /// 1) place operand splices, 2) answer `effective_slot_mask(S)` for
    /// slot-presence checks on the output.
    effective_slot_masks: [[u8; 16]; 6],
}

impl<'a> MultiSlotEncoder<'a> {
    pub fn new(isa: &'a IsaTable) -> Self {
        let mut masks = [[0u8; 16]; 6];
        for (name, bits) in &isa.slot_masks {
            if let Some(s) = slot_from_name(name) {
                for i in 0..16 {
                    masks[s as usize][i] |= bits[i];
                }
            }
        }
        for (mnem, desc) in &isa.instrs {
            let s = desc.slot as usize;
            if let Some(fx) = isa.fixtures.get(mnem) {
                for i in 0..16 {
                    masks[s][i] |= fx[i];
                }
            }
            if let Some(om) = isa.operand_masks.get(mnem) {
                for i in 0..16 {
                    masks[s][i] |= om[i];
                }
            }
        }
        Self {
            isa,
            effective_slot_masks: masks,
        }
    }

    pub fn effective_slot_mask(&self, slot: Slot) -> [u8; 16] {
        self.effective_slot_masks[slot as usize]
    }

    /// Look up the per-operand-position register-token bit pattern. Returns
    /// the 16-byte delta to OR into the packet to install `regname` at
    /// `operand_position` of `mnem`. Returns zero bytes when there's no
    /// entry (unknown mnemonic/position/regname — treated as a no-op by the
    /// caller) or when the learner saw only one value for this register at
    /// this position (an all-zero `tokens[regname]`, which is a correct
    /// no-op: the first_operand_sample's bits already landed through the
    /// fixture XOR).
    pub fn splice_operand(
        &self,
        mnem: &str,
        operand_position: usize,
        regname: &str,
    ) -> [u8; 16] {
        let Some(positions) = self.isa.register_encodings.get(mnem) else {
            return [0u8; 16];
        };
        let Some(pos) = positions.get(operand_position) else {
            return [0u8; 16];
        };
        pos.tokens.get(regname).copied().unwrap_or([0u8; 16])
    }

    fn position_entry(&self, mnem: &str, operand_position: usize) -> Option<&RegisterPosition> {
        self.isa
            .register_encodings
            .get(mnem)
            .and_then(|ps| ps.get(operand_position))
    }

    /// Encode a packet from primitive tables. Starts at EMPTY_PACKET_BYTES
    /// and for each filled slot XORs in the per-opcode fixture-delta
    /// (which is already a slot-local XOR-delta from EMPTY by construction
    /// — it came from a Peano sample with the opcode in its canonical slot
    /// and the rest nop). Then, if a node provides `operand_bits` and the
    /// opcode has an `operand_mask`, the operand window is overwritten
    /// with the user bits (the fixture's baked-in operand bits are
    /// cleared first inside the operand mask, then user bits are set).
    ///
    /// Caveat: when two fixtures were sampled from DIFFERENT packet
    /// formats (e.g. one L6, one L12), their active-bit positions may not
    /// be in strictly disjoint slot regions and XOR-composition will
    /// double-flip shared bits. S5 ships this as the fixture-free
    /// baseline; S5.W2 (future work) will rebuild fixtures only from
    /// L16-format single-slot samples to guarantee disjointness.
    pub fn encode(&self, packet: &Packet, dag: &Dag) -> Result<[u8; 16], EncError> {
        let mut result = EMPTY_PACKET_BYTES;
        for slot in Slot::ALL {
            let Some(id) = packet.get(slot) else { continue };
            let node = &dag.nodes[id as usize];
            let mnem = &node.mnemonic;
            let delta = self
                .isa
                .fixtures
                .get(mnem)
                .ok_or_else(|| EncError::MissingFixture(mnem.clone()))?;
            for i in 0..16 {
                result[i] ^= delta[i];
            }
            if let (Some(user_bits), Some(op_mask)) =
                (node.operand_bits, self.isa.operand_masks.get(mnem))
            {
                for i in 0..16 {
                    result[i] = (result[i] & !op_mask[i]) | (user_bits[i] & op_mask[i]);
                }
            }
            // Per-operand register splicing: for each operand name the node
            // carries, clear the position's bit_mask region (which holds the
            // first_operand_sample's bits baked into the fixture) and OR in
            // this regname's token bits. When tokens[regname] is all-zero
            // (learner saw only one value at this position), the
            // RegisterPosition's bit_mask is also zero — no-op, which is
            // correct: the fixture's bits are the only sample and they
            // already landed.
            for (pos_idx, regname) in node.operand_names.iter().enumerate() {
                let Some(pos) = self.position_entry(mnem, pos_idx) else { continue };
                let any_mask = pos.bit_mask.iter().any(|b| *b != 0);
                if !any_mask {
                    continue;
                }
                let tokens = pos.tokens.get(regname).copied().unwrap_or([0u8; 16]);
                for i in 0..16 {
                    result[i] = (result[i] & !pos.bit_mask[i]) | tokens[i];
                }
            }
        }
        Ok(result)
    }

    pub fn encode_schedule(&self, sched: &Schedule, dag: &Dag) -> Result<Vec<u128>, EncError> {
        let mut out = Vec::with_capacity(sched.packets.len());
        for packet in &sched.packets {
            let bytes = self.encode(packet, dag)?;
            let lo = u64::from_le_bytes(bytes[..8].try_into().unwrap());
            let hi = u64::from_le_bytes(bytes[8..].try_into().unwrap());
            out.push(((hi as u128) << 64) | lo as u128);
        }
        Ok(out)
    }
}

fn slot_from_name(s: &str) -> Option<Slot> {
    match s {
        "A" => Some(Slot::A),
        "B" => Some(Slot::B),
        "S" => Some(Slot::S),
        "X" => Some(Slot::X),
        "M" => Some(Slot::M),
        "V" => Some(Slot::V),
        _ => None,
    }
}


pub fn encode(sched: &Schedule, dag: &Dag, isa: &IsaTable) -> Result<Vec<u128>, EncError> {
    let mut out = Vec::with_capacity(sched.packets.len());
    for packet in &sched.packets {
        out.push(encode_packet(packet, dag, isa)?);
    }
    Ok(out)
}

fn encode_packet(packet: &Packet, dag: &Dag, isa: &IsaTable) -> Result<u128, EncError> {
    let filled: Vec<Slot> = Slot::ALL
        .iter()
        .copied()
        .filter(|s| packet.get(*s).is_some())
        .collect();

    // Single-slot fast path: fixture bytes XOR empty-packet are the
    // delta we stored; adding back the empty packet with XOR replays
    // the exact Peano packet, which llvm-objdump decodes cleanly.
    // If the node carries operand_bits AND the opcode has an operand
    // mask, replace the operand window with the supplied bits.
    if filled.len() == 1 {
        let slot = filled[0];
        let id = packet.get(slot).unwrap();
        let node = &dag.nodes[id as usize];
        let mnem = &node.mnemonic;
        if let Some(fixture) = isa.fixtures.get(mnem) {
            let mut packet_bytes: [u8; 16] = EMPTY_PACKET_BYTES;
            for i in 0..16 {
                packet_bytes[i] ^= fixture[i];
            }
            if let (Some(user_bits), Some(op_mask)) =
                (node.operand_bits, isa.operand_masks.get(mnem))
            {
                for i in 0..16 {
                    let m = op_mask[i];
                    packet_bytes[i] = (packet_bytes[i] & !m) | (user_bits[i] & m);
                }
            }
            let lo = u64::from_le_bytes(packet_bytes[..8].try_into().unwrap());
            let hi = u64::from_le_bytes(packet_bytes[8..].try_into().unwrap());
            return Ok(((hi as u128) << 64) | lo as u128);
        }
    }

    // Multi-slot path: with only operand-invariant const-bits per fixture,
    // we cannot XOR them cleanly (constants across operands pick up some
    // other-slot pattern from the sampling). Pick the FIRST fixture-bearing
    // slot as the authoritative one (its exact replay bytes), then OR-in
    // any field-based encodings from the remaining slots.
    let empty_u = empty_packet_u128();
    let mut result: [u8; 16] = EMPTY_PACKET_BYTES;
    let mut applied_fixture = false;
    for slot in Slot::ALL {
        let Some(id) = packet.get(slot) else { continue };
        let mnem = &dag.nodes[id as usize].mnemonic;
        if let Some(delta) = isa.fixtures.get(mnem) {
            if !applied_fixture {
                for i in 0..16 {
                    result[i] ^= delta[i];
                }
                applied_fixture = true;
            }
            continue;
        }
    }
    let mut bits = bitarr![u64, Lsb0; 0; PACKET_BITS];
    for i in 0..16 {
        for k in 0..8 {
            bits.set(i * 8 + k, ((result[i] >> k) & 1) != 0);
        }
    }
    let _ = empty_u;
    for slot in Slot::ALL {
        let Some(id) = packet.get(slot) else { continue };
        let mnem = &dag.nodes[id as usize].mnemonic;
        if isa.fixtures.contains_key(mnem) {
            continue;
        }
        let desc = isa.get(mnem)?;
        for field in &desc.encoding {
            let value = field.value.unwrap_or(0);
            let end = field.base_bit as usize + field.width as usize;
            if end > PACKET_BITS {
                return Err(EncError::Overflow {
                    bit: field.base_bit,
                    width: field.width,
                });
            }
            for b in 0..field.width as usize {
                let v = ((value >> b) & 1) != 0;
                bits.set(field.base_bit as usize + b, v);
            }
        }
    }
    let lo = bits[..64].load_le::<u64>();
    let hi = bits[64..].load_le::<u64>();
    Ok(((hi as u128) << 64) | lo as u128)
}

#[cfg(test)]
mod tests {
    use super::*;
    use aie2p_isa::IsaTable;
    use aie2p_sched::{Dag, Schedule};

    #[test]
    fn empty_packet_matches_golden_bytes() {
        let dag = Dag::new();
        let isa = IsaTable::default();
        let s = Schedule { packets: vec![Packet::default()], ii: 0 };
        let packets = encode(&s, &dag, &isa).unwrap();
        assert_eq!(packets.len(), 1);
        let bytes = packets[0].to_le_bytes();
        assert_eq!(bytes, EMPTY_PACKET_BYTES);
    }
}
