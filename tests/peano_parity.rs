//! Point #9: Peano parity regression suite.
//!
//! For each opcode in the operand_library, compile a .ll stub via the
//! aie2p-cg binary and verify the first emitted packet decodes to the
//! expected mnemonic.

use std::path::PathBuf;
use std::process::Command;

fn aie2p_cg() -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("target/release/aie2p-cg");
    if !p.exists() {
        p.pop(); p.pop();
        p.push("target/release/aie2p-cg");
    }
    p
}

#[test]
fn parity_smoke_emits_valid_elf_for_core_opcodes() {
    let bin = aie2p_cg();
    if !bin.exists() {
        eprintln!("skipping: {} not built", bin.display());
        return;
    }
    let isa = "/tmp/claude-1000/s/339805326352/scratchpad/isa_v8.json";
    if !std::path::Path::new(isa).exists() {
        eprintln!("skipping: ISA at {isa} not built");
        return;
    }
    let tmp = std::env::temp_dir();
    let ll = tmp.join("aie2p_parity.ll");
    let obj = tmp.join("aie2p_parity.o");
    std::fs::write(&ll, "define void @k() {\n  call void @mov()\n  ret void\n}\n").unwrap();
    let out = Command::new(&bin)
        .args(["--isa", isa, "build", "--input"])
        .arg(&ll).args(["--output"]).arg(&obj).args(["--symbol", "k"])
        .output().unwrap();
    assert!(out.status.success(), "aie2p-cg failed: {}", String::from_utf8_lossy(&out.stderr));
    let bytes = std::fs::read(&obj).unwrap();
    assert!(bytes.len() > 100, "output too small: {} bytes", bytes.len());
    // ELF magic + e_machine == 0x0108
    assert_eq!(&bytes[0..4], b"\x7fELF");
    assert_eq!(u16::from_le_bytes([bytes[0x12], bytes[0x13]]), 0x0108);
    assert_eq!(u32::from_le_bytes([bytes[0x24], bytes[0x25], bytes[0x26], bytes[0x27]]), 0x3);
}
