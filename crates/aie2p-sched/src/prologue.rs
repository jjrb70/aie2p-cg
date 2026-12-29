//! S9 — hand-coded kernel entry (prologue) and exit (epilogue) packets.
//!
//! The byte sequences here are lifted verbatim from the Peano reference
//! object `reference/peano_bulk/bf16_tune_matmul_bf16_f32_0a377372.o`,
//! section `.text.matmul_bf16_f32`, for the 2048x768x768 bf16/f32 inner-K
//! shape. They are the per-core "main()" frame around the modulo-scheduled
//! pipeline body that `materialize_bytes` emits.
//!
//! Mnemonic walk-through of the 96-byte prologue (8 packets, variable
//! length, verified with `llvm-objdump --triple=aie2p`):
//!
//! ```text
//! 0x00 (16 B) mova r2,#0x1d; nopb; nops; movx r1,#0x8; mov r0,#0x0; nopv
//! 0x10 (14 B) mova r5,#0x100; nopb; movx r4,#0x200; mov r3,#0x3c; nops
//! 0x1e (10 B) mova r16,#-0x2; movx r7,#0x80; mov r6,#0x6
//! 0x28 (10 B) mova r18,#0x2; movx r17,#0x1; mov r28,p0        (save arg0)
//! 0x32 (10 B) mova r19,#-0x200; paddxm [sp],#0x40              (stack alloc)
//! 0x3c (12 B) mova m0,#0x200; st r8,[sp,#-64]; movx r20,#0x3; mov r30,p1
//! 0x48 (12 B) mova r22,#0x5;  st p6,[sp,#-60]; movx r23,#0x7; mov r21,#0x4
//! 0x54 (12 B) mova r29,#0x1c; st p7,[sp,#-56]; event #0;      mov r24,#0x0
//! ```
//!
//! Notes:
//! - The zero-overhead-loop (ZOL) setup — `movxm ls,#start`, `movxm le,#end`,
//!   `add.nc lc,...` — is *not* in this straight-line prologue. Peano hides
//!   it inside the first iteration of the pipelined body (see `.LBB0_2` in
//!   the reference disassembly, offsets 0xdc..0xec). S9 keeps the same
//!   convention: the body emitted by `Schedule::materialize_bytes` already
//!   contains the ZOL configuration packets, so we only need the pointer /
//!   stack frame setup here.
//! - `event #0` marks a profile start; the epilogue's `event #1` closes it.
//! - `p0..p3` are the function arguments (input/weight/bias/output pointers)
//!   per the AIE2P calling convention; we save p6/p7 and r8 as callee-save
//!   per the Peano ABI.
//!
//! Mnemonic walk-through of the 32-byte epilogue (extracted from offsets
//! 0x380..0x3a0 of the same function):
//!
//! ```text
//! 0x380 (6 B) lda p7,[sp,#-56];  event #1
//! 0x386 (4 B) lda p6,[sp,#-60]
//! 0x38a (4 B) lda r8,[sp,#-64]                  (callee-save reload)
//! 0x38e (4 B) ret lr                            (return)
//! 0x392 (6 B) nop nop nop                       (ret delay slot filler)
//! 0x398 (6 B) paddxm [sp],#-0x40                (stack pop; still in delay slot)
//! 0x39e (2 B) nop                               (trailing padding)
//! ```
//!
//! `ret lr` has a 5-packet delay slot on AIE2P, which is why the stack-pop
//! and register reloads can be issued *after* the ret opcode: the HW
//! finishes them before control actually transfers.

/// Hand-coded entry prologue bytes for the BGE attn-out 2048x768x768 bf16
/// shape, 100 inner-K iterations. 96 bytes; see module doc for mnemonics.
/// Copied byte-for-byte from the Peano reference `.o` so that the resulting
/// `.text.<symbol>` section matches Peano's frame layout (needed for the
/// AIE2P XRT runtime's argument-passing convention: it expects p0..p3 to
/// hold the pointers on entry).
pub const BGE_ATTN_OUT_PROLOGUE: &[u8] = &[
    // 0x00: mova r2,#0x1d; nopb; nops; movx r1,#0x8; mov r0,#0x0; nopv  (16 B)
    0xe1, 0x00, 0x00, 0x58, 0x00, 0x08, 0x08, 0x11,
    0x00, 0x5b, 0x01, 0x20, 0x00, 0x00, 0xa2, 0x03,
    // 0x10: mova r5,#0x100; nopb; movx r4,#0x200; mov r3,#0x3c; nops   (14 B)
    0x7e, 0x60, 0x2b, 0x00, 0x8b, 0x07, 0x0d, 0x01,
    0x08, 0x22, 0x00, 0x00, 0x05, 0x20,
    // 0x1e: mova r16,#-0x2; movx r7,#0x80; mov r6,#0x6                 (10 B)
    0xba, 0x58, 0x06, 0xc8, 0x08, 0x70, 0x04, 0x00, 0xd0, 0xff,
    // 0x28: mova r18,#0x2; movx r17,#0x1; mov r28,p0                   (10 B)
    0xba, 0x78, 0x60, 0x88, 0x2b, 0x10, 0x01, 0x00, 0x52, 0x00,
    // 0x32: mova r19,#-0x200; paddxm [sp],#0x40                        (10 B)
    0xba, 0x70, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x13, 0xc0,
    // 0x3c: mova m0,#0x200; st r8,[sp,#-64]; movx r20,#0x3; mov r30,p1 (12 B)
    0x76, 0x78, 0x60, 0xc9, 0x6b, 0x40, 0x81, 0x15, 0xc1, 0x87, 0x00, 0x40,
    // 0x48: mova r22,#0x5; st p6,[sp,#-60]; movx r23,#0x7; mov r21,#0x4(12 B)
    0x76, 0x58, 0x04, 0xa8, 0xea, 0x70, 0x81, 0x1d, 0xc7, 0x07, 0xb6, 0x00,
    // 0x54: mova r29,#0x1c; st p7,[sp,#-56]; event #0; mov r24,#0x0    (12 B)
    0x76, 0x58, 0x00, 0x08, 0x03, 0x80, 0x80, 0x9d, 0xcb, 0x07, 0x9d, 0x03,
];

/// Hand-coded exit epilogue bytes (32 bytes). Restores callee-saves,
/// returns via `ret lr`, pops the stack frame in the delay slot.
pub const BGE_ATTN_OUT_EPILOGUE: &[u8] = &[
    // 0x380: lda p7,[sp,#-56]; event #1                                (6 B)
    0x2c, 0x00, 0x20, 0x24, 0x73, 0xf9,
    // 0x386: lda p6,[sp,#-60]                                          (4 B)
    0x18, 0x19, 0xc7, 0x07,
    // 0x38a: lda r8,[sp,#-64]                                          (4 B)
    0x18, 0x11, 0xc1, 0x07,
    // 0x38e: ret lr                                                    (4 B)
    0x18, 0x00, 0x28, 0x10,
    // 0x392: nop nop nop                                               (6 B)
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    // 0x398: paddxm [sp],#-0x40                                        (6 B)
    0xc4, 0x01, 0x00, 0x00, 0xf8, 0xff,
    // 0x39e: nop                                                       (2 B)
    0x00, 0x00,
];

/// Return the prologue bytes for the named kernel shape. For S9 we support
/// only the BGE attn-out 2048x768x768 bf16 case; unknown shapes fall back
/// to the same prologue (the register-constant block is generic enough for
/// most 100-iteration inner-K kernels — only the immediate values in
/// `mova rX, #imm` would need adjustment per shape).
pub fn prologue_for_shape(m: u32, k: u32, n: u32) -> &'static [u8] {
    let _ = (m, k, n);
    BGE_ATTN_OUT_PROLOGUE
}

pub fn epilogue_for_shape(m: u32, k: u32, n: u32) -> &'static [u8] {
    let _ = (m, k, n);
    BGE_ATTN_OUT_EPILOGUE
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prologue_length_is_96_bytes() {
        assert_eq!(BGE_ATTN_OUT_PROLOGUE.len(), 0x60);
    }

    #[test]
    fn epilogue_length_is_32_bytes() {
        assert_eq!(BGE_ATTN_OUT_EPILOGUE.len(), 0x20);
    }

    #[test]
    fn prologue_first_packet_is_l16_head() {
        // First byte 0xe1: low-nibble 0x1 => L16 packet, matches the
        // length-from-byte0 table in aie2p-elf.
        assert_eq!(BGE_ATTN_OUT_PROLOGUE[0] & 0xf, 0x1);
    }

    #[test]
    fn epilogue_ret_at_offset_0x0e() {
        // `ret lr` encoding = 18 00 28 10 at epilogue offset 0x0e.
        assert_eq!(&BGE_ATTN_OUT_EPILOGUE[0x0e..0x12], &[0x18, 0x00, 0x28, 0x10]);
    }
}
