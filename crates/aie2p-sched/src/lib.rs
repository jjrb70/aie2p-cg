use aie2p_isa::{InstrDesc, IsaTable, RegBank, Slot};
use std::collections::HashMap;

pub mod prologue;

pub type NodeId = u32;

#[derive(Debug, Clone)]
pub struct Node {
    pub id: NodeId,
    pub mnemonic: String,
    pub reads: Vec<NodeId>,
    /// Loop-carried dependencies: `(producer, distance)` where distance is in
    /// iterations. A non-empty list marks this DAG as a loop body.
    pub loop_reads: Vec<(NodeId, u32)>,
    /// Optional 16-byte operand-bit override. Non-zero bits here are spliced
    /// into the opcode's operand_mask at encode time.
    pub operand_bits: Option<[u8; 16]>,
    /// Per-operand-position register tokens (e.g. `["bmll1", "x0", "dm2"]`).
    /// Consumed by the encoder's `splice_operand` to overlay per-register bit
    /// patterns from `IsaTable::register_encodings` on top of the fixture.
    pub operand_names: Vec<String>,
    /// Register bank the node's result lands in. Populated by S3 live-range
    /// analysis; hand-built DAGs may leave this `None` as a TODO.
    pub bank: Option<RegBank>,
}

#[derive(Debug, Clone)]
pub struct Dag {
    pub nodes: Vec<Node>,
}

impl Dag {
    pub fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    pub fn push(&mut self, mnemonic: &str, reads: Vec<NodeId>) -> NodeId {
        self.push_full(mnemonic, reads, vec![])
    }

    pub fn push_full(
        &mut self,
        mnemonic: &str,
        reads: Vec<NodeId>,
        loop_reads: Vec<(NodeId, u32)>,
    ) -> NodeId {
        let id = self.nodes.len() as NodeId;
        self.nodes.push(Node {
            id,
            mnemonic: mnemonic.into(),
            reads,
            loop_reads,
            operand_bits: None,
            operand_names: Vec::new(),
            bank: None,
        });
        id
    }

    pub fn set_operand_bits(&mut self, id: NodeId, bits: [u8; 16]) {
        self.nodes[id as usize].operand_bits = Some(bits);
    }

    pub fn set_operand_names(&mut self, id: NodeId, names: Vec<String>) {
        self.nodes[id as usize].operand_names = names;
    }

    pub fn set_bank(&mut self, id: NodeId, bank: RegBank) {
        self.nodes[id as usize].bank = Some(bank);
    }

    pub fn is_loop(&self) -> bool {
        self.nodes.iter().any(|n| !n.loop_reads.is_empty())
    }
}

impl Default for Dag {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone, Default)]
pub struct Packet {
    pub cycle: u32,
    pub slots: [Option<NodeId>; Slot::COUNT],
}

impl Packet {
    pub fn set(&mut self, slot: Slot, id: NodeId) {
        self.slots[slot as usize] = Some(id);
    }

    pub fn get(&self, slot: Slot) -> Option<NodeId> {
        self.slots[slot as usize]
    }

    pub fn density(&self) -> f32 {
        let filled = self.slots.iter().filter(|s| s.is_some()).count();
        filled as f32 / Slot::COUNT as f32
    }
}

#[derive(Debug, Clone, Default)]
pub struct Schedule {
    pub packets: Vec<Packet>,
    /// Initiation interval. 0 for the non-modulo list scheduler.
    pub ii: u32,
}

impl Schedule {
    pub fn average_density(&self) -> f32 {
        if self.packets.is_empty() {
            return 0.0;
        }
        let sum: f32 = self.packets.iter().map(Packet::density).sum();
        sum / self.packets.len() as f32
    }

    /// Steady-state kernel-body density: unique nodes placed, over
    /// `ii * Slot::COUNT` slot-cycles. This is the pipeline throughput
    /// number — the fraction of the II * 6 slot-matrix that is live
    /// once the pipeline is full. For a list schedule (ii == 0) falls
    /// back to `average_density()`.
    pub fn steady_state_density(&self) -> f32 {
        if self.ii == 0 {
            return self.average_density();
        }
        let filled: u32 = self
            .packets
            .iter()
            .map(|p| p.slots.iter().filter(|s| s.is_some()).count() as u32)
            .sum();
        filled as f32 / (self.ii * Slot::COUNT as u32) as f32
    }

    /// Number of software-pipeline stages = `max(cycle / ii) + 1`.
    /// Returns 0 for an empty schedule, 1 if `ii == 0` (list sched).
    pub fn stage_count(&self) -> u32 {
        if self.packets.is_empty() {
            return 0;
        }
        if self.ii == 0 {
            return 1;
        }
        let max_cycle = self
            .packets
            .iter()
            .flat_map(|p| p.slots.iter().filter_map(|s| s.map(|_| p.cycle)))
            .max()
            .unwrap_or(0);
        max_cycle / self.ii + 1
    }

    /// Emit prologue + K * II kernel body + epilogue packets.
    ///
    /// For a software-pipelined loop with S stages and II=N, a run of K
    /// iterations takes `(S-1) + K + (S-1)` stage-passes of II cycles
    /// each — the first S-1 fill the pipeline, the next K run at full
    /// throughput, the last S-1 drain it. Within one stage-pass each
    /// pipeline stage's instructions appear at their MRT row.
    ///
    /// * Prologue pass `p` (0..S-1): row `r` contains nodes placed at
    ///   `(stage, r)` with `stage <= p` — upper stages aren't live yet.
    /// * Steady state: every row contains all nodes placed in it.
    /// * Epilogue pass `p` (0..S-1): row `r` contains nodes with
    ///   `stage > p` — lower stages have finished.
    ///
    /// Returns exactly `(S-1)*II + iteration_count*II + (S-1)*II` packets.
    pub fn materialize_pipeline(&self, iteration_count: u32) -> Vec<Packet> {
        if self.packets.is_empty() || self.ii == 0 {
            return self.packets.clone();
        }
        let ii = self.ii;
        let stages = self.stage_count();

        // Index: row -> Vec<(stage, NodeId, Slot)>
        let mut by_row: Vec<Vec<(u32, NodeId, Slot)>> = vec![Vec::new(); ii as usize];
        for p in &self.packets {
            let row = (p.cycle % ii) as usize;
            let stage = p.cycle / ii;
            for (slot_idx, maybe_id) in p.slots.iter().enumerate() {
                if let Some(id) = maybe_id {
                    by_row[row].push((stage, *id, Slot::ALL[slot_idx]));
                }
            }
        }

        let total_packets =
            (stages.saturating_sub(1) * ii + iteration_count * ii + stages.saturating_sub(1) * ii)
                as usize;
        let mut out: Vec<Packet> = Vec::with_capacity(total_packets);

        let emit = |out: &mut Vec<Packet>, cycle: u32, filter: &dyn Fn(u32) -> bool, row: usize| {
            let mut pkt = Packet { cycle, slots: Default::default() };
            for (stage, id, slot) in &by_row[row] {
                if filter(*stage) {
                    pkt.set(*slot, *id);
                }
            }
            out.push(pkt);
        };

        let mut global = 0u32;
        // Prologue: S-1 passes, pass p keeps stages <= p.
        for p in 0..stages.saturating_sub(1) {
            for r in 0..ii as usize {
                emit(&mut out, global, &|s| s <= p, r);
                global += 1;
            }
        }
        // Steady state: K passes, every stage live.
        for _ in 0..iteration_count {
            for r in 0..ii as usize {
                emit(&mut out, global, &|_| true, r);
                global += 1;
            }
        }
        // Epilogue: S-1 passes, pass p keeps stages > p.
        for p in 0..stages.saturating_sub(1) {
            for r in 0..ii as usize {
                emit(&mut out, global, &|s| s > p, r);
                global += 1;
            }
        }

        out
    }

    /// S7: byte-serialise a pipelined iteration run. Walks
    /// `materialize_pipeline(iter_count)` and asks `encode_packet` for 16
    /// bytes per cycle, concatenating in cycle order. Caller supplies the
    /// encoder as a closure to keep `aie2p-sched` free of the `aie2p-enc`
    /// dependency (enc already depends on sched; a direct edge here would
    /// cycle the workspace). The canonical driver in `aie2p-cg` wires it
    /// up as `|pkt| encoder.encode(pkt, dag).unwrap_or(EMPTY_PACKET)`.
    ///
    /// Byte count is exactly `materialize_pipeline(iter_count).len() * 16`.
    pub fn materialize_bytes<F>(&self, iteration_count: u32, mut encode_packet: F) -> Vec<u8>
    where
        F: FnMut(&Packet) -> [u8; 16],
    {
        let packets = self.materialize_pipeline(iteration_count);
        let mut out = Vec::with_capacity(packets.len() * 16);
        for p in &packets {
            out.extend_from_slice(&encode_packet(p));
        }
        out
    }

    /// S8: emit relocation records for a pipelined iteration run.
    ///
    /// Walks `materialize_pipeline(iteration_count)` in the same order
    /// `materialize_bytes` does, and for every scheduled node whose
    /// mnemonic names a bank-memory operand (`padda`, `vlda`, `vldb`,
    /// `vst`), emits one `(byte_offset, R_AIE_41, symbol_name)` record.
    ///
    /// Symbol source: `Node::operand_names[0]` when populated, else a
    /// mnemonic-derived fallback so the emitted `.o` carries real
    /// external references without demanding every DAG builder be
    /// updated at once (`vlda` → `bmll<i>`, `vldb` → `bmlh<i>`,
    /// `padda`/`vst` → `p<i>`, with `i` cycling by `NodeId`).
    ///
    /// Reloc offset layout: `packet_index * 16 + slot_index`. That is
    /// NOT the true byte position of the operand encoding within the
    /// packet (S9 refines it with per-mnemonic operand bit-ranges); it
    /// is only chosen so (a) all relocs land inside the `.text` extent
    /// and (b) two relocs from the same packet get distinct offsets,
    /// which `llvm-readobj -r` requires to render both.
    pub fn materialize_relocs(
        &self,
        iteration_count: u32,
        dag: &Dag,
    ) -> Vec<(u64, u32, String)> {
        let packets = self.materialize_pipeline(iteration_count);
        let mut out = Vec::new();
        for (pkt_idx, pkt) in packets.iter().enumerate() {
            for (slot_idx, maybe_id) in pkt.slots.iter().enumerate() {
                let Some(id) = *maybe_id else { continue };
                let node = &dag.nodes[id as usize];
                let Some(sym) = bank_reloc_symbol(&node.mnemonic, node, id) else {
                    continue;
                };
                let offset = (pkt_idx as u64) * 16 + slot_idx as u64;
                out.push((offset, R_AIE_41, sym));
            }
        }
        out
    }
}

/// AIE ELF `R_AIE_41` relocation type. Peano uses this family (41/42/43)
/// for ZOL start/end labels in practice; aie2p-cg picks `_41` as the
/// first-pass sentinel for bank-pointer operand references until S9+
/// widens the reloc kind table. See the S8 report for the mismatch.
pub const R_AIE_41: u32 = 41;

fn bank_reloc_symbol(mnem: &str, node: &Node, id: NodeId) -> Option<String> {
    let suffix = (id as usize) & 0x7;
    let fallback = match mnem {
        "padda" | "vst" => Some(format!("p{}", suffix)),
        "vlda" => Some(format!("bmll{}", (suffix & 0x3) + 1)),
        "vldb" => Some(format!("bmlh{}", (suffix & 0x3) + 1)),
        _ => None,
    }?;
    // Prefer an explicit operand name when the DAG builder has set one;
    // regnames that look like bank pointers (`p0..p7`, `bmll*`, `bmlh*`)
    // flow straight through, anything else falls back so we still emit
    // a stable symbol per the first-pass rule.
    let explicit = node.operand_names.iter().find(|n| is_bank_regname(n));
    Some(explicit.cloned().unwrap_or(fallback))
}

fn is_bank_regname(name: &str) -> bool {
    if let Some(rest) = name.strip_prefix('p') {
        return rest.chars().all(|c| c.is_ascii_digit()) && !rest.is_empty();
    }
    if let Some(rest) = name.strip_prefix("bmll").or_else(|| name.strip_prefix("bmlh")) {
        return rest.chars().all(|c| c.is_ascii_digit()) && !rest.is_empty();
    }
    false
}

/// Minimal ISA subset sufficient to schedule the S2 BGE attn-out inner-K
/// tile (vlda / vldb / vmac.f / vshuffle / padda / vst). Bits must stay in
/// sync with `tools/populate_resource_mask.py` — same mapping as the full
/// `isa.json`: bit 0 LOAD_PORT_A, bit 1 LOAD_PORT_B, bit 3 PTR_UPDATE,
/// bit 4 MAC_PIPE, bit 5 SHUFFLE, bit 2 STORE_PORT.
pub fn real_isa_subset() -> IsaTable {
    use aie2p_isa::InstrDesc;
    let mut t = IsaTable::default();
    // Slots re-calibrated from the Peano oracle .LBB0_2/.LBB0_3 (S1.5):
    // packet 0x1b0 is a full 6-slot long-format print whose canonical
    // order is `A; B; S; X; M; V`. It reads
    //   `vlda; vldb; nops; nopx; vextbcst.128; vmac.f`
    // so vmac.f lands in slot V (not B) and shuffle/broadcast lands in
    // slot M (not A). vmac and vmac.f therefore share slot V; the
    // MAC_PIPE bit continues to enforce the shared-pipe hazard.
    for (mnem, slot, mask, lat) in [
        ("vlda",     Slot::A, 0b0000_0001u32, 4),
        ("vldb",     Slot::B, 0b0000_0010u32, 4),
        ("vmac",     Slot::V, 0b0001_0000u32, 4),
        ("vmac.f",   Slot::V, 0b0001_0000u32, 4),
        ("padda",    Slot::A, 0b0000_1000u32, 1),
        ("padds",    Slot::S, 0b0000_1000u32, 1),
        ("vshuffle", Slot::M, 0b0010_0000u32, 1),
        ("vst",      Slot::S, 0b0000_0100u32, 2),
    ] {
        t.instrs.insert(
            mnem.into(),
            InstrDesc {
                mnemonic: mnem.into(),
                slot,
                latency: lat,
                operands: vec![],
                resource_mask: mask,
                encoding: vec![],
            },
        );
    }
    t
}

#[derive(Debug, thiserror::Error)]
pub enum SchedError {
    #[error("isa lookup: {0}")]
    Isa(#[from] aie2p_isa::IsaError),
    #[error("cyclic dag")]
    Cyclic,
    #[error("modulo scheduling failed, tried up to II={tried_up_to}")]
    ModuloFailed { tried_up_to: u32 },
}

pub trait Scheduler {
    fn schedule(&self, dag: &Dag, isa: &IsaTable) -> Result<Schedule, SchedError>;
}

pub struct ListScheduler;

impl Scheduler for ListScheduler {
    fn schedule(&self, dag: &Dag, isa: &IsaTable) -> Result<Schedule, SchedError> {
        let order = topo_order(dag)?;
        let mut ready_cycle: HashMap<NodeId, u32> = HashMap::new();
        let mut sched = Schedule::default();
        let mut by_cycle: HashMap<u32, Packet> = HashMap::new();
        let mut used_resources: HashMap<u32, u32> = HashMap::new();

        for id in order {
            let node = &dag.nodes[id as usize];
            let desc: &InstrDesc = isa.get(&node.mnemonic)?;
            let earliest = node
                .reads
                .iter()
                .map(|r| ready_cycle.get(r).copied().unwrap_or(0))
                .max()
                .unwrap_or(0);

            let mut cycle = earliest;
            loop {
                let packet = by_cycle.entry(cycle).or_insert_with(|| Packet {
                    cycle,
                    slots: Default::default(),
                });
                let used = used_resources.entry(cycle).or_insert(0);
                if packet.get(desc.slot).is_none() && (*used & desc.resource_mask) == 0 {
                    packet.set(desc.slot, id);
                    *used |= desc.resource_mask;
                    ready_cycle.insert(id, cycle + desc.latency as u32);
                    break;
                }
                cycle += 1;
            }
        }

        let mut cycles: Vec<_> = by_cycle.into_values().collect();
        cycles.sort_by_key(|p| p.cycle);
        sched.packets = cycles;
        Ok(sched)
    }
}

/// Swing Modulo Scheduler for single-block loop bodies.
/// Starts at `MII = max(ResMII, RecMII)` and bumps II until a feasible
/// placement exists. Only models slot and resource-mask conflicts; register
/// pressure is a separate pass (regalloc).
pub struct ModuloScheduler {
    pub max_ii: u32,
}

impl Default for ModuloScheduler {
    fn default() -> Self {
        Self { max_ii: 64 }
    }
}

impl ModuloScheduler {
    pub fn compute_mii(&self, dag: &Dag, isa: &IsaTable) -> Result<u32, SchedError> {
        let mut counts = [0u32; Slot::COUNT];
        for node in &dag.nodes {
            let d = isa.get(&node.mnemonic)?;
            counts[d.slot as usize] += 1;
        }
        let res_mii = *counts.iter().max().unwrap_or(&1);
        let rec_mii = rec_mii(dag, isa)?;
        Ok(res_mii.max(rec_mii).max(1))
    }
}

impl Scheduler for ModuloScheduler {
    fn schedule(&self, dag: &Dag, isa: &IsaTable) -> Result<Schedule, SchedError> {
        let mii = self.compute_mii(dag, isa)?;
        for ii in mii..=self.max_ii {
            if let Some(mut s) = try_modulo(dag, isa, ii)? {
                s.ii = ii;
                return Ok(s);
            }
        }
        Err(SchedError::ModuloFailed { tried_up_to: self.max_ii })
    }
}

/// Latency-weighted longest path from each node to any sink.
/// Node's own latency is included in its own height. Used as the Swing-ms
/// priority: longer-path nodes schedule first so their critical chain
/// locks in before cheaper filler competes for the same slot.
pub fn height(dag: &Dag, isa: &IsaTable) -> HashMap<NodeId, u32> {
    let mut succ: Vec<Vec<NodeId>> = vec![Vec::new(); dag.nodes.len()];
    for node in &dag.nodes {
        for r in &node.reads {
            succ[*r as usize].push(node.id);
        }
    }
    let mut h: HashMap<NodeId, u32> = HashMap::new();
    // Reverse topo via Kahn on indegree (succ-counted).
    let order = match topo_order(dag) {
        Ok(o) => o,
        Err(_) => return h,
    };
    for id in order.iter().rev() {
        let node = &dag.nodes[*id as usize];
        let lat = isa.get(&node.mnemonic).map(|d| d.latency as u32).unwrap_or(0);
        let mut max_child = 0u32;
        for s in &succ[*id as usize] {
            max_child = max_child.max(h.get(s).copied().unwrap_or(0));
        }
        h.insert(*id, lat + max_child);
    }
    h
}

fn try_modulo(dag: &Dag, isa: &IsaTable, ii: u32) -> Result<Option<Schedule>, SchedError> {
    // Swing-ms priority: height desc, then whole-DAG slot pressure desc,
    // then NodeId for determinism.
    let heights = height(dag, isa);
    let mut slot_pop = [0u32; Slot::COUNT];
    for node in &dag.nodes {
        if let Ok(d) = isa.get(&node.mnemonic) {
            slot_pop[d.slot as usize] += 1;
        }
    }
    let prio = |id: NodeId| -> (u32, u32, i64) {
        let h = heights.get(&id).copied().unwrap_or(0);
        let p = isa
            .get(&dag.nodes[id as usize].mnemonic)
            .map(|d| slot_pop[d.slot as usize])
            .unwrap_or(0);
        // Negate id so smaller ids win the tiebreak when sorted desc.
        (h, p, -(id as i64))
    };

    // Priority-weighted topo walk: always pop the highest-priority ready node.
    let n = dag.nodes.len();
    let mut indeg = vec![0u32; n];
    let mut succ: Vec<Vec<NodeId>> = vec![Vec::new(); n];
    for node in &dag.nodes {
        for r in &node.reads {
            indeg[node.id as usize] += 1;
            succ[*r as usize].push(node.id);
        }
    }
    let mut ready: Vec<NodeId> = (0..n as NodeId).filter(|i| indeg[*i as usize] == 0).collect();

    let mut mrt: HashMap<u32, (u8, u32)> = HashMap::new();
    let mut placed: HashMap<NodeId, u32> = HashMap::new();

    while !ready.is_empty() {
        // Sort ascending by priority; pop() pulls the highest.
        ready.sort_by(|a, b| prio(*a).cmp(&prio(*b)));
        let id = ready.pop().unwrap();
        let node = &dag.nodes[id as usize];
        let desc = isa.get(&node.mnemonic)?;
        let earliest = node
            .reads
            .iter()
            .map(|r| {
                placed
                    .get(r)
                    .copied()
                    .map(|c| c + isa.get(&dag.nodes[*r as usize].mnemonic).unwrap().latency as u32)
                    .unwrap_or(0)
            })
            .max()
            .unwrap_or(0);

        // Swing placement window = [earliest, earliest+ii). Scan rows and
        // pick the first slot+resource-conflict-free cycle. (The late
        // bound from already-placed succs is unreachable here because the
        // priority walk places nodes in topo order within a priority
        // class — no succ is placed before a predecessor.)
        let mut chosen: Option<u32> = None;
        for c in earliest..earliest + ii {
            let row = c % ii;
            let (used_slots, used_res) = mrt.get(&row).copied().unwrap_or((0, 0));
            let slot_bit = 1u8 << (desc.slot as u8);
            if used_slots & slot_bit == 0 && used_res & desc.resource_mask == 0 {
                mrt.insert(row, (used_slots | slot_bit, used_res | desc.resource_mask));
                placed.insert(id, c);
                chosen = Some(c);
                break;
            }
        }
        if chosen.is_none() {
            return Ok(None);
        }

        for s in &succ[id as usize] {
            indeg[*s as usize] -= 1;
            if indeg[*s as usize] == 0 {
                ready.push(*s);
            }
        }
    }

    if placed.len() != n {
        return Ok(None);
    }

    let mut by_cycle: HashMap<u32, Packet> = HashMap::new();
    for (id, c) in &placed {
        let desc = isa.get(&dag.nodes[*id as usize].mnemonic)?;
        let packet = by_cycle
            .entry(*c)
            .or_insert_with(|| Packet { cycle: *c, slots: Default::default() });
        packet.set(desc.slot, *id);
    }
    let mut packets: Vec<_> = by_cycle.into_values().collect();
    packets.sort_by_key(|p| p.cycle);
    Ok(Some(Schedule { packets, ii: 0 }))
}

fn rec_mii(dag: &Dag, isa: &IsaTable) -> Result<u32, SchedError> {
    let mut best = 1u32;
    for n in &dag.nodes {
        for (prod, dist) in &n.loop_reads {
            if *dist == 0 {
                continue;
            }
            let lat = isa.get(&dag.nodes[*prod as usize].mnemonic)?.latency as u32;
            best = best.max((lat + *dist - 1) / *dist);
        }
    }
    Ok(best)
}

fn topo_order(dag: &Dag) -> Result<Vec<NodeId>, SchedError> {
    let n = dag.nodes.len();
    let mut indeg = vec![0u32; n];
    let mut succ: Vec<Vec<NodeId>> = vec![Vec::new(); n];
    for node in &dag.nodes {
        for r in &node.reads {
            indeg[node.id as usize] += 1;
            succ[*r as usize].push(node.id);
        }
    }
    let mut queue: Vec<NodeId> = (0..n as NodeId).filter(|i| indeg[*i as usize] == 0).collect();
    let mut out = Vec::with_capacity(n);
    while let Some(i) = queue.pop() {
        out.push(i);
        for s in &succ[i as usize] {
            indeg[*s as usize] -= 1;
            if indeg[*s as usize] == 0 {
                queue.push(*s);
            }
        }
    }
    if out.len() != n {
        return Err(SchedError::Cyclic);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use aie2p_isa::{InstrDesc, Slot};

    fn fake_isa() -> IsaTable {
        let mut t = IsaTable::default();
        for (mnem, slot) in [
            ("add", Slot::S),
            ("ld", Slot::B),
            ("vmul", Slot::X),
            ("mac", Slot::M),
        ] {
            t.instrs.insert(
                mnem.into(),
                InstrDesc {
                    mnemonic: mnem.into(),
                    slot,
                    latency: 1,
                    operands: vec![],
                    resource_mask: 0,
                    encoding: vec![],
                },
            );
        }
        t
    }

    #[test]
    fn four_independent_ops_pack_one_cycle() {
        let mut dag = Dag::new();
        dag.push("add", vec![]);
        dag.push("ld", vec![]);
        dag.push("vmul", vec![]);
        dag.push("mac", vec![]);
        let s = ListScheduler.schedule(&dag, &fake_isa()).unwrap();
        assert_eq!(s.packets.len(), 1);
        // 4 of 6 slots filled on real AIE2P.
        assert!((s.average_density() - 4.0 / 6.0).abs() < 1e-6);
    }

    #[test]
    fn dependency_forces_two_cycles() {
        let mut dag = Dag::new();
        let a = dag.push("add", vec![]);
        dag.push("add", vec![a]);
        let s = ListScheduler.schedule(&dag, &fake_isa()).unwrap();
        assert_eq!(s.packets.len(), 2);
    }

    #[test]
    fn modulo_packs_four_independent_into_ii_one() {
        let mut dag = Dag::new();
        dag.push("add", vec![]);
        dag.push("ld", vec![]);
        dag.push("vmul", vec![]);
        dag.push("mac", vec![]);
        let m = ModuloScheduler::default();
        let mii = m.compute_mii(&dag, &fake_isa()).unwrap();
        assert_eq!(mii, 1);
        let s = m.schedule(&dag, &fake_isa()).unwrap();
        assert_eq!(s.packets.len(), 1);
    }

    #[test]
    fn packet_density_scales_to_six_slots() {
        let mut p = Packet::default();
        p.set(Slot::S, 0);
        p.set(Slot::B, 1);
        p.set(Slot::X, 2);
        assert!((p.density() - 0.5).abs() < 1e-6); // 3/6
    }

    #[test]
    fn modulo_two_same_slot_needs_ii_two() {
        let mut dag = Dag::new();
        dag.push("add", vec![]);
        dag.push("add", vec![]);
        let m = ModuloScheduler::default();
        assert_eq!(m.compute_mii(&dag, &fake_isa()).unwrap(), 2);
        let s = m.schedule(&dag, &fake_isa()).unwrap();
        assert_eq!(s.packets.len(), 2);
    }

    /// ISA populated by `tools/populate_resource_mask.py`: bit 0 = LOAD_PORT_A,
    /// bit 1 = LOAD_PORT_B, bit 4 = MAC_PIPE. The bits here must stay in sync
    /// with that script; see its docstring for the full table.
    fn real_isa() -> IsaTable {
        let mut t = IsaTable::default();
        for (mnem, slot, mask, lat) in [
            ("vlda",   Slot::A, 0b0000_0001u32, 4),
            ("vldb",   Slot::B, 0b0000_0010u32, 4),
            ("vmac",   Slot::V, 0b0001_0000u32, 4),
            ("vmac.f", Slot::V, 0b0001_0000u32, 4),
        ] {
            t.instrs.insert(
                mnem.into(),
                InstrDesc {
                    mnemonic: mnem.into(),
                    slot,
                    latency: lat,
                    operands: vec![],
                    resource_mask: mask,
                    encoding: vec![],
                },
            );
        }
        t
    }

    #[test]
    fn two_vlda_cannot_pack_same_cycle() {
        let mut dag = Dag::new();
        dag.push("vlda", vec![]);
        dag.push("vlda", vec![]);
        let s = ListScheduler.schedule(&dag, &real_isa()).unwrap();
        // Both want slot A AND LOAD_PORT_A — distinct cycles mandatory.
        assert_eq!(s.packets.len(), 2);
    }

    #[test]
    fn vlda_plus_vldb_pack_same_cycle() {
        let mut dag = Dag::new();
        dag.push("vlda", vec![]);
        dag.push("vldb", vec![]);
        let s = ListScheduler.schedule(&dag, &real_isa()).unwrap();
        // Different slot + different load port — must pack in one packet.
        assert_eq!(s.packets.len(), 1);
    }

    #[test]
    fn height_is_lat_weighted_longest_path() {
        // Chain a→b→c with latencies 1,1,1. Heights: c=1, b=2, a=3.
        let mut dag = Dag::new();
        let a = dag.push("add", vec![]);
        let b = dag.push("add", vec![a]);
        let c = dag.push("add", vec![b]);
        let h = height(&dag, &fake_isa());
        assert_eq!(h[&a], 3);
        assert_eq!(h[&b], 2);
        assert_eq!(h[&c], 1);
    }

    #[test]
    fn stage_count_and_steady_state_density() {
        // Build a toy schedule with 2 packets across 2 stages at II=2.
        let mut p0 = Packet { cycle: 0, slots: Default::default() };
        p0.set(Slot::A, 0);
        let mut p1 = Packet { cycle: 2, slots: Default::default() };
        p1.set(Slot::B, 1);
        let s = Schedule { packets: vec![p0, p1], ii: 2 };
        assert_eq!(s.stage_count(), 2);
        // 2 nodes in ii*6 = 12 slot-cycles.
        assert!((s.steady_state_density() - 2.0 / 12.0).abs() < 1e-6);
    }

    #[test]
    fn materialize_pipeline_single_stage_identity() {
        // All nodes in one stage (cycle < ii). Prologue and epilogue
        // collapse to zero; steady state has K * II packets.
        let mut p0 = Packet { cycle: 0, slots: Default::default() };
        p0.set(Slot::A, 0);
        let mut p1 = Packet { cycle: 1, slots: Default::default() };
        p1.set(Slot::B, 1);
        let s = Schedule { packets: vec![p0, p1], ii: 2 };
        let out = s.materialize_pipeline(100);
        assert_eq!(s.stage_count(), 1);
        assert_eq!(out.len(), 100 * 2);
        // Every even cycle has slot A filled, odd has slot B.
        assert!(out[0].slots[Slot::A as usize].is_some());
        assert!(out[1].slots[Slot::B as usize].is_some());
    }

    #[test]
    fn materialize_pipeline_multi_stage_shape() {
        // Two-stage schedule at II=2: cycles 0, 1 (stage 0) and cycle 3 (stage 1).
        let mut p0 = Packet { cycle: 0, slots: Default::default() };
        p0.set(Slot::A, 0);
        let mut p1 = Packet { cycle: 1, slots: Default::default() };
        p1.set(Slot::B, 1);
        let mut p2 = Packet { cycle: 3, slots: Default::default() };
        p2.set(Slot::V, 2);
        let s = Schedule { packets: vec![p0, p1, p2], ii: 2 };
        assert_eq!(s.stage_count(), 2);
        // Prologue = (S-1)*II = 2, steady = K*II = 200, epilogue = 2.
        let out = s.materialize_pipeline(100);
        assert_eq!(out.len(), 2 + 200 + 2);
    }

    #[test]
    fn materialize_bytes_length_equals_packets_times_sixteen() {
        let mut p0 = Packet { cycle: 0, slots: Default::default() };
        p0.set(Slot::A, 0);
        let mut p1 = Packet { cycle: 1, slots: Default::default() };
        p1.set(Slot::B, 1);
        let s = Schedule { packets: vec![p0, p1], ii: 2 };
        // Dummy encoder: each packet turns into 16 bytes filled with its
        // `cycle` number so we can both check the length and verify we
        // called the closure once per emitted packet.
        let bytes = s.materialize_bytes(10, |p| [p.cycle as u8; 16]);
        assert_eq!(bytes.len(), s.materialize_pipeline(10).len() * 16);
        // Byte 0 of cycle N is N (mod 256).
        for (i, chunk) in bytes.chunks_exact(16).enumerate() {
            assert_eq!(chunk[0] as usize, i & 0xff);
        }
    }

    #[test]
    fn materialize_relocs_covers_bank_ops_only() {
        // 3-node DAG: vlda + vldb + add. Only the first two are bank-ops.
        let mut dag = Dag::new();
        dag.push("vlda", vec![]);
        dag.push("vldb", vec![]);
        dag.push("add", vec![]);
        let mut isa = real_isa();
        isa.instrs.insert(
            "add".into(),
            InstrDesc {
                mnemonic: "add".into(),
                slot: Slot::S,
                latency: 1,
                operands: vec![],
                resource_mask: 0,
                encoding: vec![],
            },
        );
        let sched = ListScheduler.schedule(&dag, &isa).unwrap();
        let relocs = sched.materialize_relocs(1, &dag);
        assert_eq!(relocs.len(), 2, "exactly one reloc per bank op");
        let syms: Vec<_> = relocs.iter().map(|(_, _, s)| s.as_str()).collect();
        // node 0 (vlda, id=0) → bmll1; node 1 (vldb, id=1) → bmlh2.
        assert!(syms.contains(&"bmll1"), "got {:?}", syms);
        assert!(syms.contains(&"bmlh2"), "got {:?}", syms);
        for (_, r_type, _) in &relocs {
            assert_eq!(*r_type, R_AIE_41);
        }
    }

    #[test]
    fn materialize_relocs_scales_with_iterations() {
        // Pipelined schedule: K iterations should amplify reloc count.
        let mut dag = Dag::new();
        dag.push("vlda", vec![]);
        dag.push("vldb", vec![]);
        let m = ModuloScheduler::default();
        let sched = m.schedule(&dag, &real_isa()).unwrap();
        let r1 = sched.materialize_relocs(1, &dag).len();
        let r100 = sched.materialize_relocs(100, &dag).len();
        assert!(r100 > r1);
    }

    #[test]
    fn is_bank_regname_accepts_canonical_forms() {
        assert!(is_bank_regname("p0"));
        assert!(is_bank_regname("p7"));
        assert!(is_bank_regname("bmll1"));
        assert!(is_bank_regname("bmlh4"));
        assert!(!is_bank_regname("m0"));
        assert!(!is_bank_regname("x3"));
        assert!(!is_bank_regname("p"));
        assert!(!is_bank_regname(""));
    }

    #[test]
    fn mac_pipe_shared_across_slots_blocks_coissue() {
        // Post-S1.5: vmac and vmac.f both land in slot V (shared V-slot
        // MAC pipe on AIE2P). The scheduler's slot check alone blocks
        // co-issue; the MAC_PIPE bit remains as the across-slot guard
        // for future ops (e.g. vmul in slot M) that would otherwise
        // steal the pipe.
        let mut dag = Dag::new();
        dag.push("vmac", vec![]);
        dag.push("vmac.f", vec![]);
        let s = ListScheduler.schedule(&dag, &real_isa()).unwrap();
        assert_eq!(s.packets.len(), 2);
    }
}
