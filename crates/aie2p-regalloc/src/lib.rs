use aie2p_isa::RegBank;
use aie2p_sched::Dag;
use std::collections::HashMap;

pub mod spill;
pub use spill::SpillPlan;

pub type VReg = u32;
pub type PReg = u16;

/// Map an AIE2P mnemonic to the register bank its RESULT lands in.
///
/// Encodes the S2/S3 rule set lifted from the Peano oracle .asm and
/// `real_isa_subset` slot assignments:
///
/// * `vlda*`                               → VecAM
/// * `vldb*`, `vshuffle*`, `vextbcst*`     → VecBM
/// * `vmac*`, `vmul*` (accumulator chain)  → AccX / AccY / AccZ, picked
///                                           by `chain_index % 3` so an
///                                           unrolled kernel spreads its
///                                           chains across all 3 Acc
///                                           banks. Callers that have no
///                                           chain id pass `0`.
/// * `padda`, `padds`                      → Pointer
/// * `add.nc`, `movxm`, `mov`              → Scalar
/// * `vst`                                 → Scalar (read-only; no def)
///
/// Unknown mnemonics default to Scalar, which is the safest fallback
/// (largest bank, 32 regs). Prefer tagging the Dag node directly over
/// relying on this default.
pub fn bank_from_defop(mnem: &str, chain_index: usize) -> RegBank {
    // Prefix matching keeps the table short while still catching the
    // bf16 variants (vmac.f, vmac.bf, vldb.w, vshuffle.r, …).
    if mnem.starts_with("vlda") {
        return RegBank::VecAM;
    }
    if mnem.starts_with("vldb") || mnem.starts_with("vshuffle") || mnem.starts_with("vextbcst") {
        return RegBank::VecBM;
    }
    if mnem.starts_with("vmac") || mnem.starts_with("vmul") {
        // 3 Acc banks on AIE2P; a 4th chain folds back to AccX (see
        // the task note: no AccW variant exists, folding is cheaper
        // than adding a bank the hardware does not have).
        return match chain_index % 3 {
            0 => RegBank::AccX,
            1 => RegBank::AccY,
            _ => RegBank::AccZ,
        };
    }
    if mnem.starts_with("padda") || mnem.starts_with("padds") {
        return RegBank::Pointer;
    }
    if mnem == "vst" || mnem.starts_with("vst.") {
        // vst has no def — caller should skip; we return Scalar so the
        // default isn't a panic. A banked walker that respects defs
        // (`infer_live_ranges_banked`) skips vst entirely.
        return RegBank::Scalar;
    }
    // add.nc / movxm / mov / nop / jump / default
    RegBank::Scalar
}

/// Walk a `Dag` and emit one `LiveRange` per node, tagged with the bank
/// the node's result lands in. The range starts at the node's own
/// index and ends at the last node that reads it (+1), so a value that
/// is never read lives for exactly one cycle.
///
/// Chain id is derived from the node's own `bank` hint when present
/// (fed by the DAG builder — e.g. the bge_attn_out_bf16 kernel sets
/// `AccX/Y/Z` per chain), otherwise falls back to the node index so
/// `bank_from_defop` spreads sequential macs across the 3 Acc banks.
pub fn infer_live_ranges_banked(dag: &Dag) -> Vec<LiveRange> {
    let n = dag.nodes.len();
    let mut last_use: HashMap<u32, u32> = HashMap::new();
    for (i, node) in dag.nodes.iter().enumerate() {
        for r in &node.reads {
            last_use.insert(*r, i as u32);
        }
    }
    let mut out = Vec::with_capacity(n);
    for (i, node) in dag.nodes.iter().enumerate() {
        // Prefer the bank the DAG builder has already assigned. That
        // way kernels that spread chains across AccX/AccY/AccZ don't
        // have to encode the chain id back into the mnemonic.
        let bank = node
            .bank
            .unwrap_or_else(|| bank_from_defop(&node.mnemonic, i));
        out.push(LiveRange {
            vreg: node.id,
            bank,
            start: i as u32,
            end: last_use.get(&node.id).copied().unwrap_or(i as u32) + 1,
        });
    }
    out
}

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

    #[test]
    fn bank_from_defop_covers_core_mnemonics() {
        assert_eq!(bank_from_defop("vlda",     0), RegBank::VecAM);
        assert_eq!(bank_from_defop("vlda.3d",  0), RegBank::VecAM);
        assert_eq!(bank_from_defop("vldb",     0), RegBank::VecBM);
        assert_eq!(bank_from_defop("vldb.w",   0), RegBank::VecBM);
        assert_eq!(bank_from_defop("vshuffle", 0), RegBank::VecBM);
        assert_eq!(bank_from_defop("vextbcst.128", 0), RegBank::VecBM);
        assert_eq!(bank_from_defop("padda",    0), RegBank::Pointer);
        assert_eq!(bank_from_defop("padds",    0), RegBank::Pointer);
        assert_eq!(bank_from_defop("add.nc",   0), RegBank::Scalar);
        assert_eq!(bank_from_defop("movxm",    0), RegBank::Scalar);
        assert_eq!(bank_from_defop("mov",      0), RegBank::Scalar);
        // Chain spread for vmac*: 0→AccX, 1→AccY, 2→AccZ, 3→AccX (fold).
        assert_eq!(bank_from_defop("vmac.f",   0), RegBank::AccX);
        assert_eq!(bank_from_defop("vmac.f",   1), RegBank::AccY);
        assert_eq!(bank_from_defop("vmac.f",   2), RegBank::AccZ);
        assert_eq!(bank_from_defop("vmac.f",   3), RegBank::AccX);
        assert_eq!(bank_from_defop("vmul",     0), RegBank::AccX);
    }

    #[test]
    fn infer_live_ranges_banked_honours_dag_hint() {
        let mut d = Dag::new();
        let a = d.push("vlda", vec![]);
        d.set_bank(a, RegBank::VecAM);
        let b = d.push("vldb", vec![]);
        d.set_bank(b, RegBank::VecBM);
        let m = d.push("vmac.f", vec![a, b]);
        d.set_bank(m, RegBank::AccY);  // deliberate override, not AccX

        let ranges = infer_live_ranges_banked(&d);
        assert_eq!(ranges.len(), 3);
        assert_eq!(ranges[0].bank, RegBank::VecAM);
        assert_eq!(ranges[1].bank, RegBank::VecBM);
        assert_eq!(ranges[2].bank, RegBank::AccY,
                   "set_bank hint on DAG wins over bank_from_defop default");
        // vlda is read by the mac → live until node index 2, end = 3.
        assert_eq!(ranges[0].start, 0);
        assert_eq!(ranges[0].end, 3);
    }

    #[test]
    fn infer_live_ranges_banked_falls_back_to_mnemonic() {
        let mut d = Dag::new();
        d.push("vlda", vec![]);     // no set_bank → use default
        d.push("padda", vec![]);
        let ranges = infer_live_ranges_banked(&d);
        assert_eq!(ranges[0].bank, RegBank::VecAM);
        assert_eq!(ranges[1].bank, RegBank::Pointer);
    }
}
