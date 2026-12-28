//! Point #12: Modulo-addressing / delta-register init.
//!
//! AIE2P uses delta registers (`dj0`..`dj7`) that let the pointer unit
//! stride by a constant without re-issuing `padda`. For a loop-invariant
//! stride `S`, emit `mov djN, #S` once at function prologue, then each
//! load becomes `vlda <x>, [pK, djN]` which auto-strides.

pub struct ModuloInit;

#[derive(Debug, Clone)]
pub struct DeltaReg {
    pub idx: u8,     // 0..7
    pub stride: i32, // bytes
}

impl ModuloInit {
    /// Allocate a delta register for a given stride. Round-robin, no
    /// conflict analysis yet (first 8 unique strides each get their
    /// own `djN`; after that we'd reuse via live-range analysis).
    pub fn allocate(strides: &[i32]) -> Vec<DeltaReg> {
        let mut out = Vec::new();
        let mut seen: Vec<i32> = Vec::new();
        for &s in strides {
            if let Some(i) = seen.iter().position(|x| *x == s) {
                out.push(DeltaReg { idx: i as u8, stride: s });
            } else if seen.len() < 8 {
                seen.push(s);
                out.push(DeltaReg { idx: (seen.len() - 1) as u8, stride: s });
            } else {
                out.push(DeltaReg { idx: 0, stride: s }); // overflow fallback
            }
        }
        out
    }

    /// Mnemonic for the delta-register init. Peano uses `mov djN, #imm`.
    pub fn init_mnemonic() -> &'static str { "mov" }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocates_unique_delta_registers() {
        let out = ModuloInit::allocate(&[4, 8, 4, 16]);
        assert_eq!(out.len(), 4);
        assert_eq!(out[0].idx, 0);
        assert_eq!(out[1].idx, 1);
        assert_eq!(out[2].idx, 0); // reuses dj0 for stride=4
        assert_eq!(out[3].idx, 2);
    }

    #[test]
    fn overflow_falls_back_to_dj0() {
        let s = [1, 2, 3, 4, 5, 6, 7, 8, 99];
        let out = ModuloInit::allocate(&s);
        assert_eq!(out[8].idx, 0);
    }
}
