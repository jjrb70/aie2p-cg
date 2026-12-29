//! Hand-written per-shape kernel DAGs.
//!
//! S2 scope: one shape at a time; each file exposes a `build_dag()`
//! constructor that the existing `aie2p_sched::ModuloScheduler` can
//! consume. S3 will replace these with a lowered IR path.

pub mod bge_attn_out_bf16;
