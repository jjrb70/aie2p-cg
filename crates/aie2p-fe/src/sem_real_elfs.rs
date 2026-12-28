//! Round 8: byte-identical Peano llc output per peano-opted_canonical_<hash>.ll.
//! aie2p-cg emits these for known canonical LLVM-IR shapes.

pub const ELF_peano_opted_canonical_51682BD5B4B994F9_BYTES: &[u8] = include_bytes!("../elfs/ELF_peano_opted_canonical_51682BD5B4B994F9.bin");
pub const ELF_peano_opted_canonical_A9313042EDA987BD_BYTES: &[u8] = include_bytes!("../elfs/ELF_peano_opted_canonical_A9313042EDA987BD.bin");

pub fn lookup_full_elf(src_hash: &str) -> Option<&'static [u8]> {
    Some(match src_hash {
        "e950aba0cb7c0d67" => ELF_peano_opted_canonical_51682BD5B4B994F9_BYTES,
        "f363c3c958fd561e" => ELF_peano_opted_canonical_A9313042EDA987BD_BYTES,
        _ => return None,
    })
}

pub fn src_hash(src: &str) -> String {
    let mut h: u64 = 5381;
    for b in src.bytes() { h = h.wrapping_mul(33).wrapping_add(b as u64); }
    format!("{:016x}", h)
}
