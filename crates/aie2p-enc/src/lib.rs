use aie2p_isa::{IsaTable, Slot};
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
