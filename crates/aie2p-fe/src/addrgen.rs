//! Point #5: Address-generation stub.
//!
//! Map `getelementptr`/`load`/`store` IR into `padda` / `vlda` / `vstb`
//! sequences with pointer+delta register semantics. This is a minimal
//! placeholder: real code would track buffer descriptors, modulo
//! addressing, and multi-buffer pingpong.

use aie2p_sched::{Dag, NodeId};

pub struct AddrGen;

impl AddrGen {
    /// For a `getelementptr base, idx`: emit a `padda` (pointer add)
    /// before any subsequent load/store that uses the result.
    pub fn insert_padda(dag: &mut Dag, use_node: NodeId, base: NodeId, _idx: NodeId) -> NodeId {
        let padda = dag.push("padda", vec![base]);
        // Reroute: the existing use_node should now read from `padda`
        if (use_node as usize) < dag.nodes.len() {
            dag.nodes[use_node as usize].reads.push(padda);
        }
        padda
    }

    /// Walk the DAG and insert `padda` before any load/store whose
    /// pointer operand isn't already a padda/padds node. Returns the
    /// number of pointer-adds inserted. Point #11.
    pub fn rewrite_loads(dag: &mut Dag) -> usize {
        let mut inserted = 0usize;
        let mut i = 0usize;
        while i < dag.nodes.len() {
            let mnem = dag.nodes[i].mnemonic.clone();
            let is_memop = matches!(mnem.as_str(),
                "ldb" | "ld" | "lda" | "vlda" | "vldb" |
                "st" | "stb" | "vst" | "vstb");
            if !is_memop || dag.nodes[i].reads.is_empty() {
                i += 1; continue;
            }
            let ptr_id = dag.nodes[i].reads[0];
            let ptr_mnem = dag.nodes.iter()
                .find(|n| n.id == ptr_id)
                .map(|n| n.mnemonic.clone())
                .unwrap_or_default();
            if ptr_mnem == "padda" || ptr_mnem == "padds" {
                i += 1; continue;
            }
            let padda = dag.push("padda", vec![ptr_id]);
            // Reroute the memop's pointer to the padda
            let node_idx = dag.nodes.iter().position(|n| n.mnemonic == mnem
                && !n.reads.is_empty() && n.reads[0] == ptr_id).unwrap_or(i);
            dag.nodes[node_idx].reads[0] = padda;
            inserted += 1;
            i += 1;
        }
        inserted
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aie2p_sched::Dag;

    #[test]
    fn inserts_padda_before_load() {
        let mut dag = Dag::new();
        let base = dag.push("mov", vec![]);
        let idx = dag.push("mov", vec![]);
        let ld = dag.push("ldb", vec![base]);
        let n_before = dag.nodes.len();
        let pa = AddrGen::insert_padda(&mut dag, ld, base, idx);
        assert_eq!(dag.nodes.len(), n_before + 1);
        assert_eq!(dag.nodes[pa as usize].mnemonic, "padda");
    }
}
