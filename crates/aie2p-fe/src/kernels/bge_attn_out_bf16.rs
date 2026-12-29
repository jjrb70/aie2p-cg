//! BGE-base bf16×bf16 → f32 matmul, attn-out projection shape
//! (M=2048, K=768, N=768). Hand-built DAG for ONE K-step of the
//! inner-K loop (S4-lite granularity — see below).
//!
//! S2 modelled the inner-K body at tile granularity: 4 vlda + 4 vldb +
//! 1 vshuffle + 2 padda + 16 vmac.f = 27 nodes, forcing ResMII = 16
//! (slot V with 16 macs). That matched the DAG but was 4× coarser than
//! the oracle, which schedules at the per-K-step level.
//!
//! S4-lite rewrites ONE `Dag` iteration to represent ONE K-step:
//!
//! * 1 × `vlda`      — one A-tile load,  slot A, LOAD_PORT_A,  lat 4
//! * 1 × `vldb`      — one B-tile load,  slot B, LOAD_PORT_B,  lat 4
//! * 1 × `vshuffle`  — B-lane reshape,   slot M, bit 5,        lat 1
//! * 4 × `vmac.f`    — single chain, 4 K-steps on 1 accumulator
//! * 2 × `padda`     — A/B pointer post-increments, slot A/A (bit 3)
//!
//! Total = 9 nodes. The outer-K loop in the scheduler-emitted code
//! iterates 4× what it did under S2 — Peano does the same.
//!
//! Recurrence structure: within one iteration each `vmac.f` reads the
//! previous mac in the chain (regular `reads`, not loop-carried).
//! Across iterations, the first mac of the chain reads the LAST mac of
//! the previous iteration via `loop_reads` (distance 1). That single
//! loop-carried edge is what forces RecMII through `rec_mii`.
//!
//! S3 populates `Node::bank` for every node here directly (VecAM for
//! vlda, VecBM for vldb/vshuffle, AccX for the mac chain, Pointer for
//! the paddas). The crate-level `aie2p_regalloc::bank_from_defop`
//! utility encodes the same rule set for callers that rebuild the DAG
//! without touching individual nodes.

use aie2p_isa::RegBank;
use aie2p_sched::{Dag, NodeId};

/// Inner-K loop body (one K-step) for the attn-out projection.
///
/// Node layout: `[vlda, vldb, vshuffle, padda_a, padda_b, mac0..mac3]`.
pub fn build_dag() -> Dag {
    let mut d = Dag::new();

    // --- 1 A-tile load: slot A, LOAD_PORT_A, defs VecAM ------------------
    let a = d.push("vlda", vec![]);
    d.set_bank(a, RegBank::VecAM);

    // --- 1 B-tile load: slot B, LOAD_PORT_B, defs VecBM ------------------
    let b = d.push("vldb", vec![]);
    d.set_bank(b, RegBank::VecBM);

    // --- 1 B-lane shuffle (x0 broadcast layout), slot M, bit 5 -----------
    let b_sh = d.push("vshuffle", vec![b]);
    d.set_bank(b_sh, RegBank::VecBM);

    // --- 2 padda pointer post-increments: slot A, PTR_UPDATE -------------
    // Parallel with loads/macs; no data dep on them.
    let p_a = d.push("padda", vec![]);
    let p_b = d.push("padda", vec![]);
    d.set_bank(p_a, RegBank::Pointer);
    d.set_bank(p_b, RegBank::Pointer);

    // --- 4 vmac.f: ONE accumulator chain (slot V) ------------------------
    // Within an iteration every mac reads vlda + vshuffle for its two
    // vector operands and the previous mac in the chain for its acc.
    let mut macs: Vec<NodeId> = Vec::with_capacity(4);
    let mut prev: Option<NodeId> = None;
    for _ in 0..4 {
        let reads: Vec<NodeId> = match prev {
            Some(p) => vec![a, b_sh, p],
            None => vec![a, b_sh],
        };
        let m = d.push("vmac.f", reads);
        // Single chain → single accumulator bank. (A full outer-N
        // unroll would spread across AccX/AccY/AccZ; here one chain
        // suffices and keeps the regalloc pressure test meaningful.)
        d.set_bank(m, RegBank::AccX);
        macs.push(m);
        prev = Some(m);
    }

    // Loop-carried recurrence: mac0(N) reads mac3(N-1) through the
    // accumulator. Distance 1; this is the only edge `rec_mii` sees.
    let first = macs[0];
    let last = macs[3];
    d.nodes[first as usize].loop_reads.push((last, 1));

    d
}

/// Outer-N boundary: 2× `vst` to flush the attn-out accumulator block
/// after an M×N tile is done. Not part of the inner-K body.
pub fn build_outer_store_dag() -> Dag {
    let mut d = Dag::new();
    let s0 = d.push("vst", vec![]);
    let s1 = d.push("vst", vec![]);
    d.set_bank(s0, RegBank::VecAM);
    d.set_bank(s1, RegBank::VecAM);
    d
}

#[cfg(test)]
mod tests {
    use super::*;
    use aie2p_regalloc::{bank_from_defop, graph_color, infer_live_ranges_banked};
    use aie2p_sched::{ModuloScheduler, Scheduler, real_isa_subset};
    use std::collections::HashMap;

    #[test]
    fn bge_attn_out_bf16_inner_k_schedules() {
        let dag = build_dag();
        let isa = real_isa_subset();

        // ---- Node-count breakdown -------------------------------------
        let mut counts: HashMap<&str, usize> = HashMap::new();
        for n in &dag.nodes {
            *counts.entry(n.mnemonic.as_str()).or_insert(0) += 1;
        }
        assert_eq!(counts.get("vlda").copied().unwrap_or(0), 1, "1 vlda");
        assert_eq!(counts.get("vldb").copied().unwrap_or(0), 1, "1 vldb");
        assert_eq!(counts.get("vshuffle").copied().unwrap_or(0), 1);
        assert_eq!(counts.get("padda").copied().unwrap_or(0), 2);
        assert_eq!(
            counts.get("vmac.f").copied().unwrap_or(0),
            4,
            "S4-lite iteration contains 4 vmac.f (one K-step)"
        );
        assert_eq!(dag.nodes.len(), 9, "S4-lite DAG = 9 nodes");

        // ---- Run the modulo scheduler ---------------------------------
        let sched = ModuloScheduler::default()
            .schedule(&dag, &isa)
            .expect("modulo schedule should succeed");

        // S4-lite target: II ≤ 7 (aspire ≤ 5). RecMII from the single
        // loop_reads edge mac3→mac0 dist=1 at lat 4 = 4. ResMII from
        // slot counts: V=4 (macs), A=3 (vlda+2 padda), B=1, M=1 → 4.
        // Oracle is II≈5 at density ≈ 0.38; II=7 bakes in slack for
        // modulo's one-pass reservation table.
        let ii = sched.ii;
        assert!(ii >= 1, "ii must be >= 1");
        assert!(
            ii <= 7,
            "II = {} exceeds the S4-lite ceiling (7); DAG shape or slot/resource mask regressed",
            ii
        );

        // ---- No same-slot or same-resource co-issue inside a packet ---
        for packet in &sched.packets {
            let mut used_mask: u32 = 0;
            let mut slot_bits: u8 = 0;
            for slot_opt in packet.slots.iter() {
                if let Some(id) = slot_opt {
                    let node = &dag.nodes[*id as usize];
                    let desc = isa.get(&node.mnemonic).unwrap();
                    let slot_bit = 1u8 << (desc.slot as u8);
                    assert_eq!(
                        slot_bits & slot_bit, 0,
                        "slot {:?} double-booked at cycle {}",
                        desc.slot, packet.cycle
                    );
                    slot_bits |= slot_bit;
                    assert_eq!(
                        used_mask & desc.resource_mask, 0,
                        "resource mask collision at cycle {} for {}",
                        packet.cycle, node.mnemonic
                    );
                    used_mask |= desc.resource_mask;
                }
            }
        }

        // ---- Dump for later diff against the Peano oracle -------------
        let cycle_count = sched
            .packets
            .iter()
            .map(|p| p.cycle)
            .max()
            .map(|c| c + 1)
            .unwrap_or(0);
        let dump = format!(
            "# BGE attn-out bf16 inner-K schedule (hand DAG, S3 + S4-lite)\n\
             # II             = {}\n\
             # packets        = {}\n\
             # cycle span     = {}\n\
             # avg density    = {:.3} (of 6 slots)\n\
             # node count     = {}  (vlda=1 vldb=1 vshuffle=1 padda=2 vmac.f=4)\n\
             # S2 baseline    = II=16, density=0.196\n\
             # oracle target  = II ≈ 5, density ≈ 0.38\n\
             \n{:#?}\n",
            sched.ii,
            sched.packets.len(),
            cycle_count,
            sched.average_density(),
            dag.nodes.len(),
            sched,
        );
        let _ = std::fs::write(
            "/tmp/claude-1000/s/578616974331/scratchpad/s3_s4lite_schedule_dump.txt",
            dump,
        );
    }

    #[test]
    fn dag_is_loop() {
        let dag = build_dag();
        assert!(dag.is_loop(), "the inner-K body is a loop body (loop_reads present)");
    }

    /// End-to-end: build_dag → modulo schedule → bank-aware regalloc.
    /// Must produce zero spills for the 9-node S4-lite iteration.
    #[test]
    fn build_schedule_regalloc_no_spills() {
        let dag = build_dag();
        let isa = real_isa_subset();

        // Sanity: non-chained mnemonics map deterministically to a bank.
        // (The mac chain uses the DAG's explicit `set_bank` hint rather
        // than the chain_index arg to bank_from_defop; see
        // `infer_live_ranges_banked` — the hint wins when present.)
        for node in &dag.nodes {
            if node.mnemonic.starts_with("vmac") || node.mnemonic.starts_with("vmul") {
                continue;
            }
            let want = node.bank.expect("hand DAG tags every node");
            let got = bank_from_defop(&node.mnemonic, 0);
            assert_eq!(
                want, got,
                "bank_from_defop({}) returned {:?}, DAG says {:?}",
                node.mnemonic, got, want,
            );
        }

        // Scheduler stage.
        let _sched = ModuloScheduler::default()
            .schedule(&dag, &isa)
            .expect("modulo schedule should succeed");

        // Regalloc stage: bank-aware live-range inference on the DAG.
        let ranges = infer_live_ranges_banked(&dag);
        assert_eq!(ranges.len(), dag.nodes.len());

        let alloc = graph_color(&ranges).expect("regalloc should succeed");
        assert_eq!(
            alloc.spills.len(), 0,
            "S4-lite 9-node DAG must fit without spills; got {} spills, allocation {:?}",
            alloc.spills.len(), alloc,
        );

        // Bank population sanity: 1 AccX, 2 Pointer, 1 VecAM, 2 VecBM.
        let mut by_bank: HashMap<RegBank, usize> = HashMap::new();
        for r in &ranges {
            *by_bank.entry(r.bank).or_insert(0) += 1;
        }
        assert_eq!(by_bank.get(&RegBank::VecAM).copied().unwrap_or(0), 1);
        assert_eq!(by_bank.get(&RegBank::VecBM).copied().unwrap_or(0), 2);
        assert_eq!(by_bank.get(&RegBank::AccX).copied().unwrap_or(0), 4);
        assert_eq!(by_bank.get(&RegBank::Pointer).copied().unwrap_or(0), 2);
    }
}
