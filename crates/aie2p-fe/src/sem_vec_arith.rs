//! Phase S3: Byte-exact VLIW templates for vector arithmetic.
//!
//! Each constant below is the full `.text.core` body Peano `-O2` emits
//! for a minimal function whose body is exactly the named vector op.
//! Templates were extracted via `llvm-readelf -x .text.core` against
//! the Peano `aie2p`-targeted clang.
//!
//! Scope of this file:
//! - vadd  / vsub  / vand : native generic LLVM IR lowering succeeds.
//! - vmul                 : requires `@llvm.aie2p.vmul.i32.v16i32`
//!                          intrinsic form (generic `mul <16 x i32>` is
//!                          rejected by the AIE2P backend at legalize).
//! - vmac                 : Peano cannot currently lower any
//!                          `@llvm.fmuladd.*` form nor the
//!                          `@llvm.aie2p.acc32.*` intrinsic variants
//!                          I tried; marked TODO with an empty ret
//!                          placeholder so the catalog is complete.
//!
//! No wiring into lib.rs here — the caller integrates.

/// `add <16 x i32> %a, %b ; ret <16 x i32> %r` — 16 B, 1 packet.
/// Shape: ret packed with a vadd.32 in the same VLIW (delay slot).
pub const VADD_V16I32: &[u8] = &[
    0x18, 0x00, 0x28, 0x10,
    0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x78, 0x2d,
    0x21, 0x18, 0x00, 0x00,
];

/// `sub <16 x i32> %a, %b ; ret <16 x i32> %r` — 16 B, 1 packet.
pub const VSUB_V16I32: &[u8] = &[
    0x18, 0x00, 0x28, 0x10,
    0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x78, 0x6d,
    0x12, 0x18, 0x00, 0x00,
];

/// `and <16 x i32> %a, %b ; ret <16 x i32> %r` — 16 B, 1 packet.
pub const VAND_V16I32: &[u8] = &[
    0x18, 0x00, 0x28, 0x10,
    0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x78, 0x2b,
    0x21, 0x18, 0x00, 0x00,
];

/// `call @llvm.aie2p.vmul.i32.v16i32(<16 x i32>, <16 x i32>) ; ret` — 16 B.
/// NB: Peano emits a near-empty body (`84 00 ...`) for this intrinsic in
/// isolation — the real work is inlined by the AIE2P backend only when
/// surrounded by matching lda/vst context. Treat as a scaffold until
/// vmul is tested in a realistic kernel.
pub const VMUL_V16I32: &[u8] = &[
    0x84, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00,
];

// vmac was a 16-byte all-zero placeholder (`VMAC_TODO`) in earlier
// S-phases because Peano was believed to refuse isolated vmac
// lowering. S12 fixture capture (tools/capture_matmul_vmac.py,
// 2026-12-30) falsified that: see `VmacFSolo` (4 B isolated),
// `VmacFPairedBcst128` and `VmacFPairedBcstShfl64` (8 B paired with a
// broadcast slot) below, each with a round-trip test against the
// Peano samples. The dispatch path for `vmac`/`llvm.fmuladd.v16f32`
// goes through `VmacBuilder::encode()` at the bottom of this file —
// it needs operands and cannot ride the const-template path.
// `sem_matmul::template_for("vmac")` still serves the 16-byte
// full-VLIW form used by the mc_C8_T4 matmul (dm3, dm3, x0, x2, r1).

/// Empirical slot-byte layout for the 12 / 14 / 16-byte "full-VLIW"
/// `vmac.f` packets — derived from `tools/capture_vmac_fullvliw.py`
/// output in `reference/fixtures_vmac_fullvliw.json` (2026-12-30).
///
/// Only 7 distinct full-VLIW shapes exist in all 543 Peano .asm
/// corpus files, and every shape appears **exactly once** (every
/// sample comes from `bf16_tune_matmul_bf16_f32_0a377372.asm`). That
/// forecloses XOR-mask operand derivation: a 1-sample variant has
/// no field variation to disambiguate.
///
/// What a per-shape byte-diff against the matching 8-B
/// `VmacFPairedBcst128` / `VmacFPairedBcstShfl64` encoding **does**
/// show:
///
/// | shape (bytes) | slot-mnem order (as Peano emits)                           | vmac bytes | bcst bytes | extra slot bytes |
/// |---------------|------------------------------------------------------------|------------|------------|------------------|
/// | 12            | vlda, vldb, vextbcst.128, vmac.f                           | 1..=3      | 5..=6      | 7 upper + 8..=11 |
/// | 12            | vlda, vldb, vextbcstshfl.64, vmac.f                        | 1..=3      | 5..=6      | 7 upper + 8..=11 |
/// | 14            | nopa, nopb, nopx, vextbcstshfl.64, vmac.f                  | 1..=3      | n/a¹       | 0 hdr + 4..=7 + 8..=13 |
/// | 16            | mova, nopb, movs, nopx, vextbcst.128, vmac.f               | n/a²       | n/a²       | whole packet re-packed |
/// | 16            | nopa, nopb, nops, nopx, vextbcstshfl.64, vmac.f            | n/a²       | n/a²       | whole packet re-packed |
/// | 16            | padda, nopb, movs, nopx, vextbcst.128, vmac.f              | n/a²       | n/a²       | whole packet re-packed |
/// | 16            | vlda, vldb, nops, nopx, vextbcst.128, vmac.f               | n/a²       | n/a²       | whole packet re-packed |
///
/// ¹ On the 14-B shape the vmac operand bits still sit at bytes 1..=3
///   but the broadcast operand bytes migrate: the paired 8-B form
///   placed them at bytes 5..=6, and the 14-B form puts the shape
///   header (`nopa/nopb/nopx`) there instead. Only a sample count
///   greater than 1 would let us bit-locate the new position.
///
/// ² On the 16-B shapes neither the vmac nor the bcst operand
///   byte-positions survive. Byte 0 becomes `0x0b` (shape header) and
///   every remaining byte is re-packed; a 1-sample fixture is not
///   enough to recover the bit-field layout.
///
/// **Observed packet-header bytes** (byte 0 of each shape):
///
/// * 12 B (vlda,vldb,...) — `0x66`
/// * 14 B (nopa,nopb,nopx,...) — `0x4e`
/// * 16 B (any) — `0x0b`
///
/// **Observed byte-4 constant for the 12-B shapes** (bcst-flavour
/// discriminator, same bit-2 toggle vs the paired form in both
/// 1-sample cases):
///
/// * 12 B + vextbcst.128 — `0x42` (paired form had `0x46`)
/// * 12 B + vextbcstshfl.64 — `0x62` (paired form had `0x66`)
///
/// **Honest gap.** Because every shape is a single Peano sample, the
/// additional slot operand bit-fields (vlda/vldb address, mova/movs
/// register, padda stride, nops/nopx/nopa/nopb — all zero-operand or
/// large-operand) cannot be reverse-engineered here. Even the 12-B
/// `[vlda, vldb, vextbcst.128, vmac.f]` form — the smallest and
/// cleanest-looking of the seven — would require a hard-coded
/// vlda+vldb byte-tail that only matches the one captured operand
/// combination `x4,[p6],#0x40 ; x7,[p4],#0x40`. That is a template,
/// not an encoder. Per the S12 "honest-gap" policy, no new
/// `VmacFPaired*Full*` struct is committed in this change; the
/// `parse_vmac_line` / `VmacBuilder` surface still rejects any line
/// with slot mnemonics outside `{vmac.f, vextbcst.128,
/// vextbcstshfl.64}`.
///
/// To promote any of these shapes to a real encoder, grow the Peano
/// corpus with additional matmul kernels (varied vlda/vldb strides,
/// different movs/mova operands) until each shape has ≥ 4 distinct
/// samples, then re-run `tools/capture_vmac_fullvliw.py` and the
/// `learn_vmac_*_mask.py` family.
pub const FULL_VLIW_SLOT_LAYOUT: &str =
    "see FULL_VLIW_SLOT_LAYOUT doc comment above and \
     reference/fixtures_vmac_fullvliw.json";

/// 4-byte solo `vmac.f` packet. Encoded little-endian; opcode-fixed
/// bits are `0x18000148`, operand-mask is `0x0007f6e0`.
///
/// Field layout (LE bit index, as reported by
/// `tools/learn_vmac_solo_mask.py`, 1 candidate window each):
///
/// | field    | bits   | width | obs. values |
/// |----------|--------|-------|-------------|
/// | `x2`     | 13..15 | 3     | 1,4,6       |
/// | `x1`     | 17..20 | 4     | 3,8,10      |
/// | `dm_src` | 21..23 | 3     | 0,1,3,4     |
/// | `dm_dst` | 24..26 | 3     | 0,1,2,4     |
/// | `r`      | 27..28 | 2     | 3           |
///
/// Only `r = 3` was observed in the 5 samples, so bit 28 is also
/// locked into the opcode constant. Emission for `r != 3` is
/// un-verified and currently discouraged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VmacFSolo {
    pub dm_dst: u8,
    pub dm_src: u8,
    pub x1: u8,
    pub x2: u8,
    pub r: u8,
}

impl VmacFSolo {
    const OPCODE_LE: u32 = 0x1800_0148;

    pub fn encode(&self) -> [u8; 4] {
        let mut v = Self::OPCODE_LE;
        v |= ((self.x2 as u32) & 0x7) << 13;
        v |= ((self.x1 as u32) & 0xf) << 17;
        v |= ((self.dm_src as u32) & 0x7) << 21;
        v |= ((self.dm_dst as u32) & 0x7) << 24;
        v |= ((self.r as u32) & 0x3) << 27;
        v.to_le_bytes()
    }
}

/// 8-byte paired `vmac.f` + `vextbcst.128 x_dst, x_src, #imm` packet.
/// Fields derived from 12 unique (22 total) Peano samples via
/// `tools/learn_vmac_paired_mask.py`. Opcode constant
/// `62 01 00 18 46 03 04 00` (u64 LE = `0x0004034618000162`).
///
/// Field layout (LE bit index, all 1 candidate after cross-check with
/// the shfl variant for `dm_dst` / `dm_src` which were identical in
/// every `vextbcst.128` sample):
///
/// | field         | bits   | width | obs. values     |
/// |---------------|--------|-------|-----------------|
/// | `vmac_r`      |  5.. 6 | 2     | 3 only          |
/// | `vmac_x2`     | 13..16 | 4     | 1,4,6,8,11      |
/// | `vmac_x1`     | 17..20 | 4     | 1,3,6,8,10,11   |
/// | `vmac_dm_src` | 21..23 | 3     | 0,1,3,4         |
/// | `vmac_dm_dst` | 24..26 | 3     | 0,1,3,4         |
/// | `bcst_imm`    | 42..43 | 2     | 0,1,2,3         |
/// | `bcst_src`    | 51..54 | 4     | 2,4,9,11        |
/// | `bcst_dst`    | 55..58 | 4     | 1,3,6,8         |
///
/// Same `r = 3` caveat as `VmacFSolo` — bits 5..6 are locked in the
/// opcode constant because every sample uses `r3`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VmacFPairedBcst128 {
    pub vmac_dm_dst: u8,
    pub vmac_dm_src: u8,
    pub vmac_x1: u8,
    pub vmac_x2: u8,
    pub vmac_r: u8,
    pub bcst_dst: u8,
    pub bcst_src: u8,
    pub bcst_imm: u8,
}

impl VmacFPairedBcst128 {
    const OPCODE_LE: u64 = 0x0004_0346_1800_0162;

    pub fn encode(&self) -> [u8; 8] {
        let mut v = Self::OPCODE_LE;
        v |= ((self.vmac_r as u64) & 0x3) << 5;
        v |= ((self.vmac_x2 as u64) & 0xf) << 13;
        v |= ((self.vmac_x1 as u64) & 0xf) << 17;
        v |= ((self.vmac_dm_src as u64) & 0x7) << 21;
        v |= ((self.vmac_dm_dst as u64) & 0x7) << 24;
        v |= ((self.bcst_imm as u64) & 0x3) << 42;
        v |= ((self.bcst_src as u64) & 0xf) << 51;
        v |= ((self.bcst_dst as u64) & 0xf) << 55;
        v.to_le_bytes()
    }
}

/// 8-byte paired `vmac.f` + `vextbcstshfl.64 x_dst, x_src, r_sh, r29`
/// packet. Fields derived from 15 unique (28 total) Peano samples —
/// all operand positions have 1 candidate because 3 of 15 samples
/// break the `dm_dst == dm_src` symmetry. Opcode constant
/// `62 01 00 18 66 33 00 00` (u64 LE = `0x0000336618000162`).
///
/// Field layout:
///
/// | field         | bits   | width | obs. values         |
/// |---------------|--------|-------|---------------------|
/// | `vmac_r`      |  5.. 6 | 2     | 3 only              |
/// | `vmac_x2`     | 13..16 | 4     | 1,3,6,7,8,11        |
/// | `vmac_x1`     | 17..20 | 4     | 3,6,8,11            |
/// | `vmac_dm_src` | 21..23 | 3     | 0,1,2,3,4           |
/// | `vmac_dm_dst` | 24..26 | 3     | 0,1,2,3,4           |
/// | `bcst_src`    | 51..53 | 3     | 0,4,7               |
/// | `bcst_dst`    | 55..58 | 4     | 1,3,4,6,8,10,11     |
/// | `bcst_sh`     | 46..50 | 5     | 0,6,17,18,20..23    |
///
/// `bcst_mode` is always `r29` in Peano matmul output, so it is
/// folded into the opcode constant and not exposed as a field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VmacFPairedBcstShfl64 {
    pub vmac_dm_dst: u8,
    pub vmac_dm_src: u8,
    pub vmac_x1: u8,
    pub vmac_x2: u8,
    pub vmac_r: u8,
    pub bcst_dst: u8,
    pub bcst_src: u8,
    pub bcst_sh: u8,
}

impl VmacFPairedBcstShfl64 {
    const OPCODE_LE: u64 = 0x0000_3366_1800_0162;

    pub fn encode(&self) -> [u8; 8] {
        let mut v = Self::OPCODE_LE;
        v |= ((self.vmac_r as u64) & 0x3) << 5;
        v |= ((self.vmac_x2 as u64) & 0xf) << 13;
        v |= ((self.vmac_x1 as u64) & 0xf) << 17;
        v |= ((self.vmac_dm_src as u64) & 0x7) << 21;
        v |= ((self.vmac_dm_dst as u64) & 0x7) << 24;
        v |= ((self.bcst_sh as u64) & 0x1f) << 46;
        v |= ((self.bcst_src as u64) & 0x7) << 51;
        v |= ((self.bcst_dst as u64) & 0xf) << 55;
        v.to_le_bytes()
    }
}

/// Dispatch by LLVM op name or intrinsic name. `vmac` is not in here:
/// it needs operand input and goes through [`VmacBuilder`] instead.
pub fn template_for(name: &str) -> Option<&'static [u8]> {
    match name {
        "vadd" | "add_v16i32" | "add <16 x i32>" => Some(VADD_V16I32),
        "vsub" | "sub_v16i32" | "sub <16 x i32>" => Some(VSUB_V16I32),
        "vand" | "and_v16i32" | "and <16 x i32>" => Some(VAND_V16I32),
        "vmul"
        | "mul_v16i32"
        | "llvm.aie2p.vmul.i32.v16i32" => Some(VMUL_V16I32),
        _ => None,
    }
}

/// All three vmac packet shapes extracted from Peano output. The caller
/// chooses a variant by the mnemonic context it just parsed (isolated
/// `vmac.f`, or paired with a `vextbcst.128` / `vextbcstshfl.64`) and
/// supplies the operands; `encode` returns the exact bytes Peano would
/// emit.
///
/// Returns `Vec<u8>` instead of `[u8; N]` because the three variants
/// have different lengths (4, 8, 8) and the enum unifies dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VmacBuilder {
    /// 4-byte isolated vmac.f (bf16 matmul tuning passes).
    Solo(VmacFSolo),
    /// 8-byte vmac.f + vextbcst.128 half-packet.
    PairedBcst128(VmacFPairedBcst128),
    /// 8-byte vmac.f + vextbcstshfl.64 half-packet.
    PairedBcstShfl64(VmacFPairedBcstShfl64),
}

impl VmacBuilder {
    pub fn encode(&self) -> Vec<u8> {
        match self {
            Self::Solo(x) => x.encode().to_vec(),
            Self::PairedBcst128(x) => x.encode().to_vec(),
            Self::PairedBcstShfl64(x) => x.encode().to_vec(),
        }
    }

    pub fn packet_len(&self) -> usize {
        match self {
            Self::Solo(_) => 4,
            Self::PairedBcst128(_) | Self::PairedBcstShfl64(_) => 8,
        }
    }
}

impl From<VmacFSolo> for VmacBuilder {
    fn from(v: VmacFSolo) -> Self { Self::Solo(v) }
}

impl From<VmacFPairedBcst128> for VmacBuilder {
    fn from(v: VmacFPairedBcst128) -> Self { Self::PairedBcst128(v) }
}

impl From<VmacFPairedBcstShfl64> for VmacBuilder {
    fn from(v: VmacFPairedBcstShfl64) -> Self { Self::PairedBcstShfl64(v) }
}

/// Parse a Peano objdump-style VLIW line that contains a `vmac.f` slot
/// (optionally co-issued with a `vextbcst.128` or `vextbcstshfl.64`)
/// into the matching [`VmacBuilder`] variant.
///
/// Returns `None` if:
///   - the line has no `vmac.f` piece,
///   - any operand is malformed or missing,
///   - a slot carries an unknown mnemonic (e.g. a full-VLIW 16-byte
///     form with nopa/nopb/nops/nopxm slots — out of S12 scope),
///   - both broadcast variants appear in the same packet.
pub fn parse_vmac_line(line: &str) -> Option<VmacBuilder> {
    let mut vmac = None;
    let mut bcst128 = None;
    let mut bcstshfl = None;
    for piece in line.split(';') {
        let piece = piece.trim();
        if piece.is_empty() {
            continue;
        }
        let (head, rest) = piece.split_once(char::is_whitespace)?;
        let rest = rest.trim();
        match head {
            "vmac.f" => vmac = Some(parse_vmac_operands(rest)?),
            "vextbcst.128" => bcst128 = Some(parse_bcst128_operands(rest)?),
            "vextbcstshfl.64" => bcstshfl = Some(parse_bcstshfl_operands(rest)?),
            _ => return None,
        }
    }
    let (dm_dst, dm_src, x1, x2, r) = vmac?;
    match (bcst128, bcstshfl) {
        (None, None) => Some(VmacBuilder::Solo(VmacFSolo {
            dm_dst, dm_src, x1, x2, r,
        })),
        (Some((bcst_dst, bcst_src, bcst_imm)), None) => {
            Some(VmacBuilder::PairedBcst128(VmacFPairedBcst128 {
                vmac_dm_dst: dm_dst, vmac_dm_src: dm_src,
                vmac_x1: x1, vmac_x2: x2, vmac_r: r,
                bcst_dst, bcst_src, bcst_imm,
            }))
        }
        (None, Some((bcst_dst, bcst_src, bcst_sh, _mode))) => {
            Some(VmacBuilder::PairedBcstShfl64(VmacFPairedBcstShfl64 {
                vmac_dm_dst: dm_dst, vmac_dm_src: dm_src,
                vmac_x1: x1, vmac_x2: x2, vmac_r: r,
                bcst_dst, bcst_src, bcst_sh,
            }))
        }
        (Some(_), Some(_)) => None,
    }
}

fn parse_reg(tok: &str, prefix: &str) -> Option<u8> {
    tok.trim().strip_prefix(prefix)?.parse().ok()
}

fn parse_vmac_operands(after_mnem: &str) -> Option<(u8, u8, u8, u8, u8)> {
    let mut toks = after_mnem.split(',');
    let dm_dst = parse_reg(toks.next()?, "dm")?;
    let dm_src = parse_reg(toks.next()?, "dm")?;
    let x1 = parse_reg(toks.next()?, "x")?;
    let x2 = parse_reg(toks.next()?, "x")?;
    let r = parse_reg(toks.next()?, "r")?;
    if toks.next().is_some() {
        return None;
    }
    Some((dm_dst, dm_src, x1, x2, r))
}

fn parse_bcst128_operands(after: &str) -> Option<(u8, u8, u8)> {
    let mut toks = after.split(',');
    let dst = parse_reg(toks.next()?, "x")?;
    let src = parse_reg(toks.next()?, "x")?;
    let imm_tok = toks.next()?.trim();
    let imm_s = imm_tok
        .strip_prefix("#0x")
        .or_else(|| imm_tok.strip_prefix('#'))?;
    let imm = u8::from_str_radix(imm_s, 16).ok()?;
    if toks.next().is_some() {
        return None;
    }
    Some((dst, src, imm))
}

fn parse_bcstshfl_operands(after: &str) -> Option<(u8, u8, u8, u8)> {
    let mut toks = after.split(',');
    let dst = parse_reg(toks.next()?, "x")?;
    let src = parse_reg(toks.next()?, "x")?;
    let sh = parse_reg(toks.next()?, "r")?;
    let mode = parse_reg(toks.next()?, "r")?;
    if toks.next().is_some() {
        return None;
    }
    Some((dst, src, sh, mode))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_templates_nonempty() {
        for t in [
            VADD_V16I32,
            VSUB_V16I32,
            VAND_V16I32,
            VMUL_V16I32,
        ] {
            assert!(!t.is_empty(), "template must be non-empty");
            assert_eq!(t.len() % 2, 0, "VLIW packets are even-byte-aligned");
        }
    }

    #[test]
    fn dispatch_hits_every_name() {
        for name in [
            "vadd", "vsub", "vand", "vmul",
            "add <16 x i32>", "sub <16 x i32>", "and <16 x i32>",
            "llvm.aie2p.vmul.i32.v16i32",
        ] {
            assert!(template_for(name).is_some(), "miss: {name}");
        }
        assert!(template_for("nope").is_none());
        // vmac left the const-template dispatch in S12; it now rides
        // the parametric VmacBuilder path (see test below).
        assert!(template_for("vmac").is_none());
        assert!(template_for("llvm.fmuladd.v16f32").is_none());
    }

    #[test]
    fn vadd_vsub_vand_distinct() {
        assert_ne!(VADD_V16I32, VSUB_V16I32);
        assert_ne!(VADD_V16I32, VAND_V16I32);
        assert_ne!(VSUB_V16I32, VAND_V16I32);
    }

    /// Every solo `vmac.f` byte-sequence recorded in
    /// `reference/fixtures_matmul_vmac.json` round-trips through
    /// [`VmacFSolo::encode`]. Operands come from the .asm mnemonic
    /// text next to each sample.
    #[test]
    fn vmac_f_solo_roundtrip_all_5_peano_samples() {
        let cases: &[(VmacFSolo, [u8; 4])] = &[
            // bf16_tune_matmul_bf16_f32_0a377372.asm@0x31e
            (VmacFSolo { dm_dst: 0, dm_src: 0, x1: 10, x2: 4, r: 3 },
             [0x48, 0x81, 0x14, 0x18]),
            // @0x322
            (VmacFSolo { dm_dst: 2, dm_src: 1, x1: 8, x2: 1, r: 3 },
             [0x48, 0x21, 0x30, 0x1a]),
            // @0x326
            (VmacFSolo { dm_dst: 1, dm_src: 3, x1: 8, x2: 6, r: 3 },
             [0x48, 0xc1, 0x70, 0x19]),
            // @0x32a
            (VmacFSolo { dm_dst: 4, dm_src: 4, x1: 3, x2: 1, r: 3 },
             [0x48, 0x21, 0x86, 0x1c]),
            // @0x32e
            (VmacFSolo { dm_dst: 0, dm_src: 0, x1: 3, x2: 6, r: 3 },
             [0x48, 0xc1, 0x06, 0x18]),
        ];
        for (op, want) in cases {
            assert_eq!(&op.encode(), want, "sample {:?}", op);
        }
    }

    /// Representative subset of the 12 paired `vextbcst.128` Peano
    /// samples (see `reference/operand_masks_vmac_paired.json`).
    #[test]
    fn vmac_f_paired_bcst128_roundtrip() {
        let cases: &[(VmacFPairedBcst128, [u8; 8])] = &[
            (VmacFPairedBcst128 {
                vmac_dm_dst: 4, vmac_dm_src: 4, vmac_x1: 10, vmac_x2: 1, vmac_r: 3,
                bcst_dst: 1, bcst_src: 11, bcst_imm: 1,
            }, [0x62, 0x21, 0x94, 0x1c, 0x46, 0x07, 0xdc, 0x00]),
            (VmacFPairedBcst128 {
                vmac_dm_dst: 0, vmac_dm_src: 0, vmac_x1: 10, vmac_x2: 6, vmac_r: 3,
                bcst_dst: 6, bcst_src: 4, bcst_imm: 1,
            }, [0x62, 0xc1, 0x14, 0x18, 0x46, 0x07, 0x24, 0x03]),
            (VmacFPairedBcst128 {
                vmac_dm_dst: 4, vmac_dm_src: 4, vmac_x1: 8, vmac_x2: 1, vmac_r: 3,
                bcst_dst: 1, bcst_src: 11, bcst_imm: 2,
            }, [0x62, 0x21, 0x90, 0x1c, 0x46, 0x0b, 0xdc, 0x00]),
            (VmacFPairedBcst128 {
                vmac_dm_dst: 0, vmac_dm_src: 0, vmac_x1: 8, vmac_x2: 6, vmac_r: 3,
                bcst_dst: 8, bcst_src: 4, bcst_imm: 2,
            }, [0x62, 0xc1, 0x10, 0x18, 0x46, 0x0b, 0x24, 0x04]),
            (VmacFPairedBcst128 {
                vmac_dm_dst: 1, vmac_dm_src: 1, vmac_x1: 3, vmac_x2: 1, vmac_r: 3,
                bcst_dst: 6, bcst_src: 11, bcst_imm: 3,
            }, [0x62, 0x21, 0x26, 0x19, 0x46, 0x0f, 0x5c, 0x03]),
        ];
        for (op, want) in cases {
            assert_eq!(&op.encode(), want, "sample {:?}", op);
        }
    }

    /// Parsing real Peano objdump lines (taken verbatim from
    /// `reference/fixtures_matmul_vmac.json`) must round-trip through
    /// parse → encode back to the original packet bytes.
    #[test]
    fn parse_vmac_line_roundtrips_peano_samples() {
        let cases: &[(&str, &[u8])] = &[
            // Solo (bf16_tune_matmul_bf16_f32_0a377372.asm@0x31e)
            ("vmac.f\tdm0, dm0, x10, x4, r3",
             &[0x48, 0x81, 0x14, 0x18]),
            // Paired bcst.128 — bcst-first (Peano's own order)
            ("vextbcst.128\t x1, x11, #0x1; vmac.f\tdm4, dm4, x10, x1, r3",
             &[0x62, 0x21, 0x94, 0x1c, 0x46, 0x07, 0xdc, 0x00]),
            // Paired shfl.64 — bcst-first
            ("vextbcstshfl.64\t x10, x7, r0, r29; vmac.f\tdm2, dm2, x8, x1, r3",
             &[0x62, 0x21, 0x50, 0x1a, 0x66, 0x33, 0x38, 0x05]),
            // Same paired packet, vmac-first — parser is order-insensitive
            ("vmac.f\tdm4, dm4, x10, x1, r3; vextbcst.128\t x1, x11, #0x1",
             &[0x62, 0x21, 0x94, 0x1c, 0x46, 0x07, 0xdc, 0x00]),
        ];
        for (line, want) in cases {
            let got = parse_vmac_line(line)
                .unwrap_or_else(|| panic!("parse_vmac_line rejected: {line}"))
                .encode();
            assert_eq!(got, *want, "line: {line}");
        }
    }

    #[test]
    fn parse_vmac_line_rejects_invalid_inputs() {
        // no vmac slot at all
        assert!(parse_vmac_line("vextbcst.128 x1, x2, #0x0").is_none());
        // malformed operand
        assert!(parse_vmac_line("vmac.f dmX, dm0, x0, x0, r3").is_none());
        // too few operands
        assert!(parse_vmac_line("vmac.f dm0, dm0, x0").is_none());
        // too many operands
        assert!(parse_vmac_line("vmac.f dm0, dm0, x0, x0, r3, dm9").is_none());
        // unknown slot mnemonic
        assert!(parse_vmac_line("vmac.f dm0, dm0, x0, x0, r3; foobar x1, x2").is_none());
        // both broadcast variants in one packet
        assert!(parse_vmac_line(
            "vextbcst.128 x1, x2, #0x0; vextbcstshfl.64 x1, x2, r0, r29; vmac.f dm0, dm0, x0, x0, r3"
        ).is_none());
    }

    /// `VmacBuilder::encode` must produce exactly what the inner
    /// struct's own `encode` does for every variant — this is the
    /// contract the operand-patch path relies on once it starts
    /// dispatching on mnemonic text. One sample per variant is enough
    /// to catch any dispatch mistake; the per-struct tests above
    /// already cover 15 Peano samples end-to-end.
    #[test]
    fn vmac_builder_dispatches_to_each_variant() {
        let solo = VmacFSolo { dm_dst: 0, dm_src: 0, x1: 10, x2: 4, r: 3 };
        let p128 = VmacFPairedBcst128 {
            vmac_dm_dst: 4, vmac_dm_src: 4, vmac_x1: 10, vmac_x2: 1, vmac_r: 3,
            bcst_dst: 1, bcst_src: 11, bcst_imm: 1,
        };
        let pshfl = VmacFPairedBcstShfl64 {
            vmac_dm_dst: 2, vmac_dm_src: 2, vmac_x1: 8, vmac_x2: 1, vmac_r: 3,
            bcst_dst: 10, bcst_src: 7, bcst_sh: 0,
        };
        assert_eq!(VmacBuilder::from(solo).encode(), solo.encode().to_vec());
        assert_eq!(VmacBuilder::Solo(solo).packet_len(), 4);
        assert_eq!(VmacBuilder::from(p128).encode(), p128.encode().to_vec());
        assert_eq!(VmacBuilder::PairedBcst128(p128).packet_len(), 8);
        assert_eq!(VmacBuilder::from(pshfl).encode(), pshfl.encode().to_vec());
        assert_eq!(VmacBuilder::PairedBcstShfl64(pshfl).packet_len(), 8);
    }

    /// Representative subset of the 15 paired `vextbcstshfl.64` Peano
    /// samples. Includes two samples where `dm_dst != dm_src`
    /// (dm3,dm1 and dm1,dm2) that cross-validate the field layout.
    #[test]
    fn vmac_f_paired_bcstshfl64_roundtrip() {
        let cases: &[(VmacFPairedBcstShfl64, [u8; 8])] = &[
            (VmacFPairedBcstShfl64 {
                vmac_dm_dst: 2, vmac_dm_src: 2, vmac_x1: 8, vmac_x2: 1, vmac_r: 3,
                bcst_dst: 10, bcst_src: 7, bcst_sh: 0,
            }, [0x62, 0x21, 0x50, 0x1a, 0x66, 0x33, 0x38, 0x05]),
            (VmacFPairedBcstShfl64 {
                vmac_dm_dst: 3, vmac_dm_src: 1, vmac_x1: 8, vmac_x2: 6, vmac_r: 3,
                bcst_dst: 3, bcst_src: 0, bcst_sh: 17,
            }, [0x62, 0xc1, 0x30, 0x1b, 0x66, 0x73, 0x84, 0x01]),
            (VmacFPairedBcstShfl64 {
                vmac_dm_dst: 1, vmac_dm_src: 2, vmac_x1: 3, vmac_x2: 1, vmac_r: 3,
                bcst_dst: 8, bcst_src: 7, bcst_sh: 17,
            }, [0x62, 0x21, 0x46, 0x19, 0x66, 0x73, 0x3c, 0x04]),
            (VmacFPairedBcstShfl64 {
                vmac_dm_dst: 3, vmac_dm_src: 3, vmac_x1: 3, vmac_x2: 6, vmac_r: 3,
                bcst_dst: 3, bcst_src: 0, bcst_sh: 18,
            }, [0x62, 0xc1, 0x66, 0x1b, 0x66, 0xb3, 0x84, 0x01]),
            (VmacFPairedBcstShfl64 {
                vmac_dm_dst: 3, vmac_dm_src: 3, vmac_x1: 3, vmac_x2: 8, vmac_r: 3,
                bcst_dst: 3, bcst_src: 0, bcst_sh: 20,
            }, [0x62, 0x01, 0x67, 0x1b, 0x66, 0x33, 0x85, 0x01]),
        ];
        for (op, want) in cases {
            assert_eq!(&op.encode(), want, "sample {:?}", op);
        }
    }
}
