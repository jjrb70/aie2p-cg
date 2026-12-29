use aie2p_isa::{InstrDesc, IsaTable, RegBank, Slot};
use std::collections::HashMap;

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

fn try_modulo(dag: &Dag, isa: &IsaTable, ii: u32) -> Result<Option<Schedule>, SchedError> {
    let order = topo_order(dag)?;
    let mut mrt: HashMap<u32, (u8, u32)> = HashMap::new();
    let mut placed: HashMap<NodeId, u32> = HashMap::new();

    for id in order {
        let node = &dag.nodes[id as usize];
        let desc = isa.get(&node.mnemonic)?;
        let earliest = node
            .reads
            .iter()
            .map(|r| placed.get(r).copied().map(|c| c + isa.get(&dag.nodes[*r as usize].mnemonic).unwrap().latency as u32).unwrap_or(0))
            .max()
            .unwrap_or(0);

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
    }

    let mut by_cycle: HashMap<u32, Packet> = HashMap::new();
    for (id, c) in &placed {
        let desc = isa.get(&dag.nodes[*id as usize].mnemonic)?;
        let packet = by_cycle.entry(*c).or_insert_with(|| Packet { cycle: *c, slots: Default::default() });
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
