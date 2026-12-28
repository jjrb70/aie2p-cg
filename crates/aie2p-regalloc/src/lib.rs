use aie2p_isa::RegBank;
use std::collections::HashMap;

pub mod spill;
pub use spill::SpillPlan;

pub type VReg = u32;
pub type PReg = u16;

#[derive(Debug, Clone)]
pub struct BankConfig {
    pub bank: RegBank,
    pub size: u16,
}

pub const AIE2P_BANKS: &[BankConfig] = &[
    BankConfig { bank: RegBank::Scalar,  size: 32 },
    BankConfig { bank: RegBank::Pointer, size: 8  },
    BankConfig { bank: RegBank::VecAM,   size: 16 },
    BankConfig { bank: RegBank::VecBM,   size: 16 },
    BankConfig { bank: RegBank::AccX,    size: 8  },
    BankConfig { bank: RegBank::AccY,    size: 8  },
    BankConfig { bank: RegBank::AccZ,    size: 4  },
];

#[derive(Debug, Clone)]
pub struct LiveRange {
    pub vreg: VReg,
    pub bank: RegBank,
    pub start: u32,
    pub end: u32,
}

#[derive(Debug, Default)]
pub struct Allocation {
    pub map: HashMap<VReg, PReg>,
    pub spills: Vec<VReg>,
}

#[derive(Debug, thiserror::Error)]
pub enum AllocError {
    #[error("bank {0:?} has no slots configured")]
    UnknownBank(RegBank),
}

pub fn linear_scan(ranges: &mut [LiveRange]) -> Result<Allocation, AllocError> {
    ranges.sort_by_key(|r| r.start);
    let mut alloc = Allocation::default();
    let mut active: HashMap<RegBank, Vec<(u32, PReg, VReg)>> = HashMap::new();
    let mut free_regs: HashMap<RegBank, Vec<PReg>> = HashMap::new();

    for bc in AIE2P_BANKS {
        free_regs.insert(bc.bank, (0..bc.size as PReg).rev().collect());
    }

    for r in ranges.iter() {
        if let Some(act) = active.get_mut(&r.bank) {
            act.retain(|(end, preg, _)| {
                if *end <= r.start {
                    free_regs.entry(r.bank).or_default().push(*preg);
                    false
                } else {
                    true
                }
            });
        }
        let pool = free_regs
            .get_mut(&r.bank)
            .ok_or(AllocError::UnknownBank(r.bank))?;
        match pool.pop() {
            Some(p) => {
                alloc.map.insert(r.vreg, p);
                active.entry(r.bank).or_default().push((r.end, p, r.vreg));
            }
            None => alloc.spills.push(r.vreg),
        }
    }
    Ok(alloc)
}

/// Bank-aware graph coloring. Builds an interference graph from live ranges
/// that overlap in the same bank, orders nodes by degree-descending, assigns
/// the lowest free color per bank. Falls back to spill when no color fits.
/// Replacement for `linear_scan` when the body is tight and bank pressure
/// is the bottleneck.
pub fn graph_color(ranges: &[LiveRange]) -> Result<Allocation, AllocError> {
    let bank_size: HashMap<RegBank, u16> =
        AIE2P_BANKS.iter().map(|b| (b.bank, b.size)).collect();
    let mut by_bank: HashMap<RegBank, Vec<usize>> = HashMap::new();
    for (i, r) in ranges.iter().enumerate() {
        by_bank.entry(r.bank).or_default().push(i);
    }

    let mut alloc = Allocation::default();
    for (bank, idxs) in by_bank {
        let n = idxs.len();
        let mut interferes = vec![vec![false; n]; n];
        for i in 0..n {
            for j in (i + 1)..n {
                let a = &ranges[idxs[i]];
                let b = &ranges[idxs[j]];
                if a.start < b.end && b.start < a.end {
                    interferes[i][j] = true;
                    interferes[j][i] = true;
                }
            }
        }
        let mut deg: Vec<(usize, usize)> = (0..n)
            .map(|i| (i, interferes[i].iter().filter(|x| **x).count()))
            .collect();
        deg.sort_by(|a, b| b.1.cmp(&a.1));
        let size = *bank_size.get(&bank).ok_or(AllocError::UnknownBank(bank))? as usize;
        let mut color: Vec<Option<PReg>> = vec![None; n];
        for (i, _) in deg {
            let mut used = vec![false; size];
            for j in 0..n {
                if interferes[i][j] {
                    if let Some(c) = color[j] {
                        if (c as usize) < size {
                            used[c as usize] = true;
                        }
                    }
                }
            }
            match (0..size).find(|c| !used[*c]) {
                Some(c) => color[i] = Some(c as PReg),
                None => alloc.spills.push(ranges[idxs[i]].vreg),
            }
        }
        for i in 0..n {
            if let Some(c) = color[i] {
                alloc.map.insert(ranges[idxs[i]].vreg, c);
            }
        }
    }
    Ok(alloc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_disjoint_ranges_share_one_reg() {
        let mut rs = vec![
            LiveRange { vreg: 0, bank: RegBank::Scalar, start: 0, end: 5 },
            LiveRange { vreg: 1, bank: RegBank::Scalar, start: 5, end: 10 },
        ];
        let a = linear_scan(&mut rs).unwrap();
        assert_eq!(a.map[&0], a.map[&1]);
        assert!(a.spills.is_empty());
    }

    #[test]
    fn overflowing_bank_spills() {
        let mut rs: Vec<_> = (0..10u32)
            .map(|i| LiveRange { vreg: i, bank: RegBank::AccZ, start: 0, end: 20 })
            .collect();
        let a = linear_scan(&mut rs).unwrap();
        assert_eq!(a.map.len(), 4);
        assert_eq!(a.spills.len(), 6);
    }

    #[test]
    fn graph_color_handles_simple_interference() {
        let rs = vec![
            LiveRange { vreg: 0, bank: RegBank::Scalar, start: 0, end: 10 },
            LiveRange { vreg: 1, bank: RegBank::Scalar, start: 5, end: 15 },
            LiveRange { vreg: 2, bank: RegBank::Scalar, start: 20, end: 25 },
        ];
        let a = graph_color(&rs).unwrap();
        assert_ne!(a.map[&0], a.map[&1]);
        assert!(a.spills.is_empty());
    }

    #[test]
    fn graph_color_spills_when_bank_full() {
        let rs: Vec<_> = (0..6u32)
            .map(|i| LiveRange { vreg: i, bank: RegBank::AccZ, start: 0, end: 20 })
            .collect();
        let a = graph_color(&rs).unwrap();
        assert_eq!(a.map.len(), 4);
        assert_eq!(a.spills.len(), 2);
    }
}
