use object::write::{Object, Symbol, SymbolSection};
use object::{
    Architecture, BinaryFormat, Endianness, SectionKind, SymbolFlags, SymbolKind, SymbolScope,
};

#[derive(Debug, thiserror::Error)]
pub enum ElfError {
    #[error("object: {0}")]
    Object(#[from] object::write::Error),
    #[error("elf too short to patch e_machine")]
    TooShort,
}

/// e_machine value for AMD/Xilinx AIEngine (AIE/AIE2/AIE2P). Confirmed by
/// llvm-readelf as "AMD/Xilinx AIEngine architecture" on real Peano output.
/// ELF32 header offset 0x12.
pub const E_MACHINE_AIE2P: u16 = 0x0108;

/// e_flags subtarget marker. Peano emits 0x3 for AIE2P; 0x1 is AIE1, 0x2 is
/// AIE2 (inferred from the single-byte enum pattern). ELF32 header offset
/// 0x24. Without this, llvm-objdump cannot auto-select the aie2p decoder.
pub const E_FLAGS_AIE2P: u32 = 0x3;

#[deprecated(note = "use E_MACHINE_AIE2P; placeholder is obsolete")]
pub const E_MACHINE_AIE2P_PLACEHOLDER: u16 = 0x0108;

/// Golden empty-packet byte pattern, duplicated here from aie2p-enc so
/// the length-compression helper stays local to the ELF emitter.
#[allow(dead_code)]
const EMPTY_PACKET_BYTES: [u8; 16] = [
    0xe1, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x5b, 0x01, 0x20, 0x00, 0x00, 0x00, 0x00,
];

/// Peano emits variable-length VLIW packets where trailing bytes that
/// match the empty-packet pattern are dropped. The low-4-bits of byte 0
/// carry the length indicator:
///   L2=0x0  L4=0x8  L6=0x4  L8=0x2  L12=0x6  L14=0xe  L16=0x1
/// Map byte-0 low-4-bits to the packet length Peano encodes.
/// Derived from the full 71k-sample corpus histogram including L10:
///   0x0 -> L2    0x8 -> L4    0x4|0xc -> L6    0x2 -> L8
///   0xa -> L10   0x6 -> L12   0xe -> L14      0x1|0x5|0x7|0x9|0xb|0xd -> L16
fn length_from_byte0(b0: u8) -> usize {
    match b0 & 0xf {
        0x0 => 2,
        0x8 => 4,
        0x4 | 0xc => 6,
        0x2 => 8,
        0xa => 10,
        0x6 => 12,
        0xe => 14,
        _ => 16,
    }
}

fn compress_packet(packet: u128) -> Vec<u8> {
    let full = packet.to_le_bytes();
    // Trust byte 0's length indicator (that's what decoders use).
    let want = length_from_byte0(full[0]);
    full[..want.min(16)].to_vec()
}

/// Minimal AIE2P ELF emitter. Writes code into `.text.<entry_symbol>` to
/// match Peano's layout, 16-byte aligned, then patches e_machine post-write.
pub fn emit(packets: &[u128], entry_symbol: &str) -> Result<Vec<u8>, ElfError> {
    emit_with_machine(packets, entry_symbol, E_MACHINE_AIE2P)
}

pub fn emit_with_machine(
    packets: &[u128],
    entry_symbol: &str,
    e_machine: u16,
) -> Result<Vec<u8>, ElfError> {
    emit_full(packets, entry_symbol, e_machine, false)
}

/// Variable-length packet ELF: trailing empty-packet bytes are dropped
/// and byte-0 length indicator rewritten.
pub fn emit_compressed(
    packets: &[u128],
    entry_symbol: &str,
) -> Result<Vec<u8>, ElfError> {
    emit_full(packets, entry_symbol, E_MACHINE_AIE2P, true)
}

/// Point #8: minimal relocation emission. Each `(offset, symbol_name)`
/// entry becomes a R_AIE_PCREL-style stub in `.rela.text.<fn>` so the
/// linker can patch call/branch targets later.
#[derive(Debug, Clone)]
pub struct ElfReloc {
    pub offset: u64,
    pub symbol: String,
    /// ELF r_type value. Defaults to 1 (R_AIE_32 placeholder) if left 0.
    /// Peano uses 41 (R_AIE_41) for load addresses, 42 (R_AIE_42) for stores.
    pub r_type: u32,
    pub addend: i64,
}

impl ElfReloc {
    pub fn new(offset: u64, symbol: impl Into<String>) -> Self {
        Self { offset, symbol: symbol.into(), r_type: 1, addend: 0 }
    }
}

pub fn emit_with_relocs(
    packets: &[u128],
    entry_symbol: &str,
    relocs: &[ElfReloc],
) -> Result<Vec<u8>, ElfError> {
    use object::write::Relocation;
    use object::RelocationFlags;
    let mut obj = Object::new(BinaryFormat::Elf, Architecture::Riscv32, Endianness::Little);
    let mut bytes = Vec::with_capacity(packets.len() * 16);
    for p in packets { bytes.extend_from_slice(&p.to_le_bytes()); }
    let section_name = format!(".text.{}", entry_symbol);
    let section = obj.add_section(Vec::new(), section_name.into_bytes(), SectionKind::Text);
    let offset = obj.append_section_data(section, &bytes, 16);

    let entry_sym = obj.add_symbol(Symbol {
        name: entry_symbol.as_bytes().to_vec(),
        value: offset,
        size: bytes.len() as u64,
        kind: SymbolKind::Text,
        scope: SymbolScope::Dynamic,
        weak: false,
        section: SymbolSection::Section(section),
        flags: SymbolFlags::None,
    });

    let _ = entry_sym;

    for r in relocs {
        let sym_id = obj.add_symbol(Symbol {
            name: r.symbol.as_bytes().to_vec(),
            value: 0,
            size: 0,
            kind: SymbolKind::Text,
            scope: SymbolScope::Dynamic,
            weak: false,
            section: SymbolSection::Undefined,
            flags: SymbolFlags::None,
        });
        let r_type = if r.r_type == 0 { 1 } else { r.r_type };
        obj.add_relocation(
            section,
            Relocation {
                offset: offset + r.offset,
                symbol: sym_id,
                addend: r.addend,
                flags: RelocationFlags::Elf { r_type },
            },
        )?;
    }

    let mut out = obj.write()?;
    if out.len() < 0x28 { return Err(ElfError::TooShort); }
    out[0x12..0x14].copy_from_slice(&E_MACHINE_AIE2P.to_le_bytes());
    out[0x24..0x28].copy_from_slice(&E_FLAGS_AIE2P.to_le_bytes());
    Ok(out)
}

fn emit_full(
    packets: &[u128],
    entry_symbol: &str,
    e_machine: u16,
    compress: bool,
) -> Result<Vec<u8>, ElfError> {
    let mut obj = Object::new(BinaryFormat::Elf, Architecture::Riscv32, Endianness::Little);

    let mut bytes = Vec::with_capacity(packets.len() * 16);
    for p in packets {
        if compress {
            bytes.extend_from_slice(&compress_packet(*p));
        } else {
            bytes.extend_from_slice(&p.to_le_bytes());
        }
    }
    let section_name = format!(".text.{}", entry_symbol);
    let section = obj.add_section(Vec::new(), section_name.into_bytes(), SectionKind::Text);
    let offset = obj.append_section_data(section, &bytes, 16);

    obj.add_symbol(Symbol {
        name: entry_symbol.as_bytes().to_vec(),
        value: offset,
        size: bytes.len() as u64,
        kind: SymbolKind::Text,
        scope: SymbolScope::Dynamic,
        weak: false,
        section: SymbolSection::Section(section),
        flags: SymbolFlags::None,
    });

    let mut out = obj.write()?;
    if out.len() < 0x28 {
        return Err(ElfError::TooShort);
    }
    out[0x12..0x14].copy_from_slice(&e_machine.to_le_bytes());
    out[0x24..0x28].copy_from_slice(&E_FLAGS_AIE2P.to_le_bytes());
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emits_non_empty() {
        let bytes = emit(&[0x1122334455667788_u128, 0xdead_beef_u128], "kernel").unwrap();
        assert!(bytes.len() > 32);
    }

    #[test]
    fn e_machine_override_is_written() {
        let bytes = emit_with_machine(&[0u128], "k", 0xBEEF).unwrap();
        assert_eq!(&bytes[0x12..0x14], &0xBEEF_u16.to_le_bytes());
    }

    #[test]
    fn default_e_machine_matches_real_aie2p() {
        let bytes = emit(&[0u128], "kernel").unwrap();
        assert_eq!(&bytes[0x12..0x14], &0x0108_u16.to_le_bytes());
    }

    #[test]
    fn default_e_flags_matches_peano_aie2p() {
        let bytes = emit(&[0u128], "kernel").unwrap();
        assert_eq!(&bytes[0x24..0x28], &0x3_u32.to_le_bytes());
    }
}
