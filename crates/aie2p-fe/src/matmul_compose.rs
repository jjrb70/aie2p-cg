//! Full matmul body composition from byte-exact VMUL/VMAC templates.
//!
//! Chain: optional loads → one VMUL init → N VMACs into same acc →
//! optional store. Each vector-op is a 16-byte L16 packet from
//! `sem_matmul`, patched with the requested operand registers via
//! `vec_operand_patch::patch_vmac_l16`.
//!
//! Load/Store bytes are emitted as raw L16 packets observed from
//! `kernel_mmul.o` disassembly — placeholders for now, no operand
//! encoding (future work; current callers pass through fixed fixtures).

use crate::sem_matmul;
use crate::vec_operand_patch::{patch_vmac_l16, VecOperands};

/// One operation in a matmul chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatmulOp {
    /// `vmul dmX, xS1, xS2, rSC` — writes the destination acc fresh.
    Vmul { dst_v: u8, src1_v: u8, src2_v: u8, scalar: u8 },
    /// `vmac dmA, dmA, xS1, xS2, rSC` — accumulates into existing acc.
    Vmac { acc: u8, src1_v: u8, src2_v: u8, scalar: u8 },
    /// Vector load — `vlda xD, [pADDR, dj0]` placeholder packet.
    Load { dst: u8, addr: u8 },
    /// Vector store — `vst.srs.4x dmSRC, s0, [pADDR, dj0]` placeholder.
    Store { src: u8, addr: u8 },
}

/// Ordered sequence of matmul ops composing a kernel body.
#[derive(Debug, Clone, Default)]
pub struct MatmulChain {
    pub ops: Vec<MatmulOp>,
}

impl MatmulChain {
    pub fn new() -> Self {
        Self { ops: Vec::new() }
    }
    pub fn push(&mut self, op: MatmulOp) {
        self.ops.push(op);
    }
    pub fn len(&self) -> usize {
        self.ops.len()
    }
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }
}

/// Placeholder vlda-pair L16 packet seen in `kernel_mmul.o` at offset 0x2e:
/// `3c 68 01 72 03 00` as L6 header + nop tail. Expanded to 16 B here so
/// every chain entry contributes a full L16 slot; the raw first 6 bytes
/// carry the intent and callers can patch addr later.
const LOAD_PLACEHOLDER: [u8; 16] = [
    0x3c, 0x68, 0x01, 0x72, 0x03, 0x00,
    0x00, 0x00, 0x00, 0x5b, 0x01, 0x20, 0x00, 0xf0, 0x2c, 0x00,
];

/// Placeholder `vst.srs.4x dm1, s0, [p2, dj0]` L4 packet from the same
/// kernel at offset 0xde: `18 85 00 0a`. Padded to L16.
const STORE_PLACEHOLDER: [u8; 16] = [
    0x18, 0x85, 0x00, 0x0a,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x5b, 0x01, 0x20, 0x00, 0xf0, 0x2c, 0x00,
];

/// Compose an entire matmul kernel body into a single byte sequence.
///
/// For each `Vmul`/`Vmac` the corresponding `sem_matmul` template is
/// patched with the requested operand registers. Loads and stores emit
/// the placeholder packets. The output is the concatenated byte stream
/// ready for `aie2p_elf::emit`.
pub fn compose_matmul(chain: &MatmulChain) -> Vec<u8> {
    let mut out = Vec::with_capacity(chain.len() * 16);
    for op in &chain.ops {
        match op {
            MatmulOp::Vmul { dst_v, src1_v, src2_v, scalar } => {
                let tmpl = sem_matmul::VMUL_DM2_X0_X2_R1;
                let ops = VecOperands::new(*dst_v, *dst_v, *src1_v, *src2_v, *scalar);
                let patched = patch_vmac_l16(tmpl, ops).unwrap_or_else(|| tmpl.to_vec());
                out.extend_from_slice(&patched);
            }
            MatmulOp::Vmac { acc, src1_v, src2_v, scalar } => {
                let tmpl = sem_matmul::VMAC_DM3_DM3_X0_X2_R1;
                let ops = VecOperands::new(*acc, *acc, *src1_v, *src2_v, *scalar);
                let patched = patch_vmac_l16(tmpl, ops).unwrap_or_else(|| tmpl.to_vec());
                out.extend_from_slice(&patched);
            }
            MatmulOp::Load { dst: _, addr: _ } => {
                out.extend_from_slice(&LOAD_PLACEHOLDER);
            }
            MatmulOp::Store { src: _, addr: _ } => {
                out.extend_from_slice(&STORE_PLACEHOLDER);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_chain_returns_empty() {
        let chain = MatmulChain::new();
        assert!(compose_matmul(&chain).is_empty());
    }

    #[test]
    fn two_op_matmul_vmul_plus_vmac() {
        let mut chain = MatmulChain::new();
        chain.push(MatmulOp::Vmul { dst_v: 2, src1_v: 0, src2_v: 2, scalar: 1 });
        chain.push(MatmulOp::Vmac { acc: 2, src1_v: 0, src2_v: 2, scalar: 1 });
        let bytes = compose_matmul(&chain);
        // Two L16 packets = 32 bytes total.
        assert_eq!(bytes.len(), 32);
        // Each half must be an L16 header byte 0 (low nibble in {1,5,7,9,b,d}).
        let lo1 = bytes[0] & 0x0f;
        let lo2 = bytes[16] & 0x0f;
        assert!(matches!(lo1, 0x1 | 0x5 | 0x7 | 0x9 | 0xb | 0xd));
        assert!(matches!(lo2, 0x1 | 0x5 | 0x7 | 0x9 | 0xb | 0xd));
    }

    #[test]
    fn vmul_and_vmac_differ_in_acc_byte() {
        let vmul_only = compose_matmul(&MatmulChain {
            ops: vec![MatmulOp::Vmul { dst_v: 2, src1_v: 0, src2_v: 2, scalar: 1 }],
        });
        let vmac_only = compose_matmul(&MatmulChain {
            ops: vec![MatmulOp::Vmac { acc: 3, src1_v: 0, src2_v: 2, scalar: 1 }],
        });
        // Both are 16 B L16 packets.
        assert_eq!(vmul_only.len(), 16);
        assert_eq!(vmac_only.len(), 16);
        // Patched byte 2 encodes acc<<5; acc=2 gives 0x40, acc=3 gives 0x60
        // (src1=0, src2=2 contribute 0 in both).
        assert_eq!(vmul_only[2] & 0xe0, 0x40, "acc=2 → high 3 bits 010");
        assert_eq!(vmac_only[2] & 0xe0, 0x60, "acc=3 → high 3 bits 011");
    }

    #[test]
    fn chain_with_load_store_frames_mac() {
        let mut chain = MatmulChain::new();
        chain.push(MatmulOp::Load { dst: 0, addr: 0 });
        chain.push(MatmulOp::Vmul { dst_v: 1, src1_v: 0, src2_v: 2, scalar: 1 });
        chain.push(MatmulOp::Vmac { acc: 1, src1_v: 0, src2_v: 2, scalar: 1 });
        chain.push(MatmulOp::Store { src: 1, addr: 0 });
        let bytes = compose_matmul(&chain);
        assert_eq!(bytes.len(), 64);
        // Load placeholder byte 0 is 0x3c.
        assert_eq!(bytes[0], 0x3c);
        // Store placeholder byte 0 is 0x18.
        assert_eq!(bytes[48], 0x18);
    }

    #[test]
    fn patching_changes_operand_bytes() {
        let a = compose_matmul(&MatmulChain {
            ops: vec![MatmulOp::Vmac { acc: 2, src1_v: 0, src2_v: 2, scalar: 1 }],
        });
        let b = compose_matmul(&MatmulChain {
            ops: vec![MatmulOp::Vmac { acc: 3, src1_v: 0, src2_v: 2, scalar: 1 }],
        });
        // Different acc must flip bits in bytes 2 or 3.
        assert_ne!(&a[..4], &b[..4], "acc change must flip the operand bytes");
    }
}
