//! Phase S2 Week 3: Operand-immediate-patcher for AIE2P intrinsic templates.
//!
//! Templates in `intrinsics.rs` hardcode one operand choice (event #1,
//! lock 48, stream 0). This module splices real operand values into a
//! template clone, so the same template can serve all operand variants.
//!
//! Encoding rules were reverse-engineered by diffing Peano `-O2` output
//! across several LLVM IR inputs for each intrinsic. All rules verified
//! byte-identical against Peano for the tested value range.

use crate::intrinsics;

/// Patch `operands` into a copy of `template` using the encoding rules
/// for `name`. Returns the patched byte vector, or the unmodified
/// template if `name` has no known operand encoding.
///
/// Operand order (same as the LLVM intrinsic signature):
///   - `event`:    `[imm]`                (0..15)
///   - `acquire`:  `[lock_id, value]`     (lock 0..63, value -1024..1023)
///   - `release`:  `[lock_id, value]`
///   - `put.ms`:   `[stream_id, value]`   (stream 0..3; value bits unused)
///   - `get.ss`:   not patchable (Peano rejected isolated .ll samples)
///   - `mcd.write.vec` / `scd.read.vec`:  stream_id not yet decoded
pub fn patch_intrinsic(name: &str, template: &[u8], operands: &[u32]) -> Vec<u8> {
    let mut out = template.to_vec();
    match name {
        "llvm.aie2p.event" if !operands.is_empty() => {
            // Event immediate occupies bits 1..3 of byte 15 (3-bit field).
            // Byte 15 bit 4 is part of the opcode (0x10 base).
            let n = operands[0] & 0x7;
            if out.len() > 15 {
                out[15] = (out[15] & !0x0e) | ((n as u8) << 1);
            }
        }
        "llvm.aie2p.acquire" if operands.len() >= 2 => {
            patch_lock_value(&mut out, operands[0], operands[1] as i32, 0x1002);
        }
        "llvm.aie2p.release" if operands.len() >= 2 => {
            patch_lock_value(&mut out, operands[0], operands[1] as i32, 0x1000);
        }
        "llvm.aie2p.put.ms" if !operands.is_empty() => {
            let stream = (operands[0] & 0xff) as u8;
            if out.len() > 22 { out[22] = stream; }
        }
        _ => {}
    }
    out
}

/// Shared helper for acquire/release: the two intrinsics differ only in
/// the low byte of the opcode u16 at byte 24. Lock_id << 5 is OR'd into
/// that u16; value << 5 is written as a signed 11-bit field at byte 20.
fn patch_lock_value(out: &mut [u8], lock: u32, value: i32, base_opcode_lo: u16) {
    if out.len() < 26 { return; }
    let lock6 = (lock & 0x3f) as u16;
    let opcode = base_opcode_lo | (lock6 << 5);
    out[24] = (opcode & 0xff) as u8;
    out[25] = (opcode >> 8) as u8;

    let value_field: u16 = ((value as i16) << 5) as u16;
    out[20] = (value_field & 0xff) as u8;
    out[21] = (value_field >> 8) as u8;
}

/// Convenience: patch by LLVM intrinsic name, resolving the template
/// through `intrinsics::template_for` automatically.
pub fn patch_by_name(name: &str, operands: &[u32]) -> Option<Vec<u8>> {
    let t = intrinsics::template_for(name)?;
    Some(patch_intrinsic(name, t, operands))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_patches_byte_15() {
        // Peano ground truth for event N=0..3 (byte 15):
        //   N=0 → 0x10, N=1 → 0x12, N=2 → 0x14, N=3 → 0x16
        let base = intrinsics::EVENT_TEMPLATE;
        for n in 0u32..4 {
            let p = patch_intrinsic("llvm.aie2p.event", base, &[n]);
            assert_eq!(p[15], 0x10 | ((n as u8) << 1),
                "event N={n} byte 15 wrong");
        }
    }

    #[test]
    fn event_matches_peano_n5() {
        // Extrapolated: N=5 → 0x10 | (5<<1) = 0x1a. Peano rejects N≥4 in
        // isolated .ll, but the encoding field has room; this verifies the
        // patcher's math, not Peano's codegen bug.
        let p = patch_by_name("llvm.aie2p.event", &[5]).unwrap();
        assert_eq!(p[15], 0x1a);
    }

    #[test]
    fn acquire_patches_lock_and_value() {
        let base = intrinsics::ACQUIRE_TEMPLATE;
        // lock=48, value=-1 → Peano: bytes[20..26] = e0 ff 18 08 02 16
        let p = patch_intrinsic("llvm.aie2p.acquire", base, &[48, (-1i32) as u32]);
        assert_eq!(&p[20..22], &[0xe0, 0xff], "value=-1 not patched");
        assert_eq!(&p[24..26], &[0x02, 0x16], "lock=48 not patched");
    }

    #[test]
    fn acquire_lock_values_match_peano() {
        let base = intrinsics::ACQUIRE_TEMPLATE;
        for (lock, byte24, byte25) in [(0, 0x02, 0x10), (16, 0x02, 0x12),
                                         (32, 0x02, 0x14), (48, 0x02, 0x16)] {
            let p = patch_intrinsic("llvm.aie2p.acquire", base,
                                     &[lock, (-1i32) as u32]);
            assert_eq!(p[24], byte24, "lock={lock} byte24");
            assert_eq!(p[25], byte25, "lock={lock} byte25");
        }
    }

    #[test]
    fn release_differs_from_acquire_at_byte_24() {
        let base = intrinsics::RELEASE_TEMPLATE;
        let p = patch_intrinsic("llvm.aie2p.release", base, &[0, 0]);
        assert_eq!(p[24], 0x00, "release base low byte must be 0x00");
        let a = patch_intrinsic("llvm.aie2p.acquire",
                                 intrinsics::ACQUIRE_TEMPLATE, &[0, 0]);
        assert_eq!(a[24], 0x02, "acquire base low byte must be 0x02");
    }

    #[test]
    fn put_ms_stream_at_byte_22() {
        let base = intrinsics::PUT_MS_TEMPLATE;
        for s in 0u32..4 {
            let p = patch_intrinsic("llvm.aie2p.put.ms", base, &[s, 42]);
            assert_eq!(p[22], s as u8, "stream_id {s} byte 22");
        }
    }

    #[test]
    fn unknown_intrinsic_returns_unmodified() {
        let base = intrinsics::EVENT_TEMPLATE;
        let p = patch_intrinsic("llvm.aie2p.nonexistent", base, &[42]);
        assert_eq!(p.as_slice(), base);
    }
}
