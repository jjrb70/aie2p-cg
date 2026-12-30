//! Pure-Rust emitter for AIE2P `.cdo` config-object binaries.
//!
//! The byte layout mirrors Xilinx `bootgen/cdo-driver/cdo_driver.c` (see
//! `cdoHeader`, `cdo_Write32`, `cdo_MaskWrite32`, `FileHeader`,
//! `configureHeader`, `insertNoOpCommand`).
//!
//! Naming caveat: The task spec labels opcode `0x0107` as "Write32" and
//! `0x0108` as "MaskWrite32", but Xilinx's `cdo_driver.h` has them the other
//! way around — `0x0107 = CDO_CMD_MASK_WRITE64` (4 payload words) and
//! `0x0108 = CDO_CMD_WRITE64` (3 payload words). The ground-truth fixtures
//! are byte-consistent with the Xilinx reading (cdo_init's 46 commands at
//! opcode `0x0108` carry 3 payload words each), so this crate follows
//! Xilinx:
//!   * [`CdoBuilder::write32`]        → opcode `0x0108` (3 payload words)
//!   * [`CdoBuilder::mask_write32`]   → opcode `0x0107` (4 payload words)

const CDO_HDR_NUM_WORDS: u32 = 0x0000_0004;
const CDO_HDR_IDENT: u32 = 0x004F_4443; // "CDO\0"
const CDO_HDR_VERSION: u32 = 0x0000_0200;

const CDO_CMD_MASK_WRITE64: u32 = 0x0000_0107;
const CDO_CMD_WRITE64: u32 = 0x0000_0108;
const CDO_CMD_NO_OPERATION: u32 = 0x0000_0111;

/// Streaming builder for an AIE-CDO binary.
///
/// `new()` seeds the body with the 1-word NOP that `mlir-aie`'s
/// `generateCDOBinary` emits right after `FileHeader` via
/// `insertNoOpCommand(4)`. `finish()` prepends the 5-word file header and
/// serialises the body as little-endian bytes.
pub struct CdoBuilder {
    body: Vec<u32>,
}

impl CdoBuilder {
    pub fn new() -> Self {
        // insertNoOpCommand(4) writes a single NoOp header word with LEN=0.
        let noop_hdr = (0u32 << 16) | CDO_CMD_NO_OPERATION;
        Self { body: vec![noop_hdr] }
    }

    /// 32-bit write at a 64-bit address — opcode `0x0108` (Xilinx
    /// `CDO_CMD_WRITE64`). Payload: Addr1 (high 32), Addr0 (low 32), Data.
    pub fn write32(&mut self, addr: u64, data: u32) -> &mut Self {
        let hdr = (3u32 << 16) | CDO_CMD_WRITE64;
        let addr1 = (addr >> 32) as u32;
        let addr0 = addr as u32;
        self.body.push(hdr);
        self.body.push(addr1);
        self.body.push(addr0);
        self.body.push(data);
        self
    }

    /// 32-bit masked write at a 64-bit address — opcode `0x0107` (Xilinx
    /// `CDO_CMD_MASK_WRITE64`). Payload: Addr1, Addr0, Mask, Data.
    pub fn mask_write32(&mut self, addr: u64, mask: u32, data: u32) -> &mut Self {
        let hdr = (4u32 << 16) | CDO_CMD_MASK_WRITE64;
        let addr1 = (addr >> 32) as u32;
        let addr0 = addr as u32;
        self.body.push(hdr);
        self.body.push(addr1);
        self.body.push(addr0);
        self.body.push(mask);
        self.body.push(data);
        self
    }

    pub fn finish(self) -> Vec<u8> {
        let cdo_length = self.body.len() as u32;
        let checksum = !(CDO_HDR_NUM_WORDS
            .wrapping_add(CDO_HDR_IDENT)
            .wrapping_add(CDO_HDR_VERSION)
            .wrapping_add(cdo_length));

        let total_words = 5 + self.body.len();
        let mut out = Vec::with_capacity(total_words * 4);
        for w in [
            CDO_HDR_NUM_WORDS,
            CDO_HDR_IDENT,
            CDO_HDR_VERSION,
            cdo_length,
            checksum,
        ] {
            out.extend_from_slice(&w.to_le_bytes());
        }
        for w in &self.body {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }
}

impl Default for CdoBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CDO_ENABLE: &[u8] = include_bytes!("../../aie2p-xclbin/fixtures/cdo_enable.bin");
    const CDO_ELFS: &[u8] = include_bytes!("../../aie2p-xclbin/fixtures/cdo_elfs.bin");
    const CDO_INIT: &[u8] = include_bytes!("../../aie2p-xclbin/fixtures/cdo_init.bin");

    // Header-only sanity check: the "checksum" at offset 0x10 is the inverted
    // sum of the four preceding header words (Xilinx cdo_driver.c :: `~(NumWords
    // + IdentWord + Version + CDOLength)`). This is a plain sum, NOT a CRC.
    #[test]
    fn fixture_checksums_are_inverted_header_sum() {
        for bin in [CDO_ENABLE, CDO_ELFS, CDO_INIT] {
            let w0 = u32::from_le_bytes(bin[0x00..0x04].try_into().unwrap());
            let w1 = u32::from_le_bytes(bin[0x04..0x08].try_into().unwrap());
            let w2 = u32::from_le_bytes(bin[0x08..0x0C].try_into().unwrap());
            let w3 = u32::from_le_bytes(bin[0x0C..0x10].try_into().unwrap());
            let stored = u32::from_le_bytes(bin[0x10..0x14].try_into().unwrap());
            let expected = !(w0.wrapping_add(w1).wrapping_add(w2).wrapping_add(w3));
            assert_eq!(stored, expected, "header checksum formula does not match");
        }
    }

    // cdo_enable encodes a single MaskWrite64 at addr=0x232000, mask=1, data=1
    // (Xilinx opcode 0x0107). The task spec's example call
    // `write32(0x100232000, 1)` is misread: 0x0107 is MASK_WRITE64, not a
    // bare Write, and the 8 bytes at file offset 0x1C..0x24 are Addr1=0,
    // Addr0=0x232000 — not an LE u64 of 0x100232000.
    #[test]
    fn cdo_enable_roundtrip() {
        let mut b = CdoBuilder::new();
        b.mask_write32(0x232000, 1, 1);
        let out = b.finish();
        assert_eq!(out, CDO_ENABLE);
    }

    // cdo_elfs is 9 MaskWrite64 commands against the lock/reset registers
    // in the shim/noc space (0x232000 + 0x21DE00..0x21DE18). All byte-exact.
    #[test]
    fn cdo_elfs_roundtrip() {
        let mut b = CdoBuilder::new();
        b.mask_write32(0x232000, 1, 0)
            .mask_write32(0x21de10, 2, 2)
            .mask_write32(0x21de18, 2, 2)
            .mask_write32(0x21de00, 2, 2)
            .mask_write32(0x21de08, 2, 2)
            .mask_write32(0x21de10, 2, 0)
            .mask_write32(0x21de18, 2, 0)
            .mask_write32(0x21de00, 2, 0)
            .mask_write32(0x21de08, 2, 0);
        let out = b.finish();
        assert_eq!(out, CDO_ELFS);
    }

    // Partial match: build the leading 48 opcode-0x107/0x108 commands of
    // cdo_init (everything before the first NOP + DMA_WRITE block at
    // cdo_init offset 0x32c) and compare the command body byte-for-byte.
    // The file header differs because full cdo_init has 296 body words vs.
    // the partial's 198, so we skip the first 20 bytes.
    #[test]
    fn cdo_init_prefix_roundtrip() {
        let mut b = CdoBuilder::new();
        // mask_write32 pair that resets 0x232000
        b.mask_write32(0x232000, 2, 2)
            .mask_write32(0x232000, 2, 0);
        // 16 write64 clearing 0x21f000..0x21f0f0
        for i in 0..16u64 {
            b.write32(0x21f000 + i * 0x10, 0);
        }
        // 6 write64 alternating pattern 0x21f000..0x21f050
        for (addr, data) in [
            (0x21f000, 2), (0x21f010, 0),
            (0x21f020, 2), (0x21f030, 0),
            (0x21f040, 2), (0x21f050, 0),
        ] {
            b.write32(addr as u64, data as u32);
        }
        // 24 write64 configuring the shim DMA BDs
        for (addr, data) in [
            (0x3f034u32, 0x8000_0005u32), (0x3f114, 0x8000_0000),
            (0x3f030, 0x8000_0009), (0x3f124, 0x8000_0000),
            (0x3f010, 0x8000_000e), (0x3f138, 0x8000_0000),
            (0x3f008, 0xc000_0045), (0x3f100, 0xc000_0000),
            (0x3f200, 0x0f1f_0135),
            (0x1b0030, 0x8000_0008), (0x1b0120, 0x8000_0000),
            (0x1b002c, 0x8000_0007), (0x1b011c, 0x8000_0000),
            (0x1b001c, 0x8000_000d), (0x1b0134, 0x8000_0000),
            (0x23f004, 0x8000_0006), (0x23f118, 0x8000_0000),
            (0x23f008, 0x8000_0005), (0x23f114, 0x8000_0000),
            (0x23f014, 0x8000_0001), (0x23f104, 0x8000_0000),
        ] {
            b.write32(addr as u64, data);
        }
        // Final three mask_write64s before the NOP/DMA section
        b.mask_write32(0x1f000, 0xc00, 0x400)
            .mask_write32(0x1f000, 0xc000, 0x4000)
            .mask_write32(0x1f004, 0x30, 0x10);

        let out = b.finish();
        // Compare the command body (after the 20-byte file header) against
        // the matching prefix in the fixture. Length of the partial body
        // equals the command-body range we reconstructed, i.e. cdo_init
        // bytes [0x14..0x32c].
        assert_eq!(&out[20..], &CDO_INIT[20..0x32c]);
    }

    // Full cdo_init round-trip blocked on opcode `0x0111` (NOP padding) and
    // `0x0105` (DMA_WRITE) which the builder does not emit yet. The last
    // 18 commands (indices 48..66 of a 66-command stream) exercise them.
    #[test]
    #[ignore = "needs insert_noop/dma_write support (opcodes 0x0111/0x0105)"]
    fn cdo_init_roundtrip() {
        // Would require: insert_noop_align(16), dma_write(addr, &[u32; 7])
        // and three closing mask_write32/write32 interleaves. Not fabricating
        // bytes — leaving this gap documented.
        let out = CdoBuilder::new().finish();
        assert_eq!(out, CDO_INIT);
    }
}
