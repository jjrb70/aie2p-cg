//! aie2p-xclbin — wrap an AIE2P `.o` + NPU instruction stream into an
//! XRT-loadable `.xclbin` (axlf) container.
//!
//! The axlf format (`xclbin2\0` magic, UUID, variable-count
//! `axlf_section_header` records, section payloads at header-declared
//! offsets) is non-trivial to emit by hand. XRT ships `xclbinutil`,
//! which accepts individual section files via repeated `--add-section`
//! and emits a well-formed axlf. The PDI payload referenced by
//! AIE_PARTITION is itself a Xilinx binary built by `bootgen` from a
//! BIF + CDO (Configuration Data Object) bins.
//!
//! The crate shells out to both tools instead of re-implementing them:
//!
//! * bootgen → `main.pdi`  (BIF with CDO list → signed PDI)
//! * xclbinutil → final `.xclbin` (seven sections glued together)
//!
//! S10 scope: produce a structurally valid xclbin that `xclbinutil
//! --info` parses, with the seven sections every mlir-aie-produced
//! xclbin for AIE2P carries. Real NPU load (signed PDI, matching
//! platform UUID, live-enough CDO) is outside S10.

use anyhow::{bail, Context, Result};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Reference CDO bins copied from a known-good mlir-aie build. The
/// three bins together form the PDI payload for a minimum AIE2P
/// partition (`init` programs tiles, `elfs` carries per-core ELF
/// images, `enable` releases the cores).
const CDO_INIT: &[u8] = include_bytes!("../fixtures/cdo_init.bin");
const CDO_ENABLE: &[u8] = include_bytes!("../fixtures/cdo_enable.bin");
const CDO_ELFS: &[u8] = include_bytes!("../fixtures/cdo_elfs.bin");

/// Describes which NPU columns the generated partition owns.
#[derive(Clone, Debug)]
pub struct PartitionSpec {
    /// Number of consecutive columns the kernel occupies (AIE2P: 1..=8).
    pub column_width: u32,
    /// Column offsets at which the kernel may start.
    pub start_columns: Vec<u32>,
    /// DPU kernel id (as embedded in IP_LAYOUT.m_kernel_id). 0x901 is
    /// the mlir-aie default.
    pub kernel_id: u32,
}

impl Default for PartitionSpec {
    fn default() -> Self {
        Self { column_width: 8, start_columns: vec![0], kernel_id: 0x901 }
    }
}

/// Pack a single-core AIE2P ELF plus its NPU instruction stream into
/// an xclbin. `xclbinutil` and `bootgen` must be on `$PATH` (or
/// discoverable through the standard mlir-aie venv path).
pub fn pack_xclbin(
    elf: &[u8],
    npu_insts: &[u8],
    partition: &PartitionSpec,
) -> Result<Vec<u8>> {
    let scratch = tempdir()?;
    pack_xclbin_in(elf, npu_insts, partition, &scratch)
}

/// Same as [`pack_xclbin`] but drops all intermediates inside `work`
/// so a caller can inspect them.
pub fn pack_xclbin_in(
    elf: &[u8],
    npu_insts: &[u8],
    partition: &PartitionSpec,
    work: &Path,
) -> Result<Vec<u8>> {
    fs::create_dir_all(work).with_context(|| work.display().to_string())?;

    // 1) Drop the user's .o so bootgen's BIF can reference it (the
    //    reference CDO already embeds a core ELF; we keep ours
    //    alongside as documentation of the input).
    fs::write(work.join("input.o"), elf)?;
    fs::write(work.join("insts.bin"), npu_insts)?;

    // 2) Write the three CDO bins and a BIF that points at them.
    let cdo_dir = work.join("cdo");
    fs::create_dir_all(&cdo_dir)?;
    let cdo_elfs_path = cdo_dir.join("aie_cdo_elfs.bin");
    let cdo_init_path = cdo_dir.join("aie_cdo_init.bin");
    let cdo_enable_path = cdo_dir.join("aie_cdo_enable.bin");
    fs::write(&cdo_elfs_path, CDO_ELFS)?;
    fs::write(&cdo_init_path, CDO_INIT)?;
    fs::write(&cdo_enable_path, CDO_ENABLE)?;

    let bif = format!(
        "all:\n{{\n  id_code = 0x14ca8093\n  extended_id_code = 0x01\n  metaheader\n  {{\n    revoke_id = 0\n  }}\n  image\n  {{\n    name=aie_image, id=0x1c000000\n    {{ type=cdo\n      file=\"{elfs}\"\n      file=\"{init}\"\n      file=\"{enable}\"\n    }}\n  }}\n}}\n",
        elfs = cdo_elfs_path.display(),
        init = cdo_init_path.display(),
        enable = cdo_enable_path.display(),
    );
    let bif_path = work.join("main.bif");
    fs::write(&bif_path, bif)?;

    // 3) Run bootgen → main.pdi.
    let pdi_path = work.join("main.pdi");
    let bootgen = find_tool("bootgen")?;
    let out = Command::new(&bootgen)
        .args(["-arch", "versal", "-image"])
        .arg(&bif_path)
        .arg("-o")
        .arg(&pdi_path)
        .arg("-w")
        .output()
        .with_context(|| format!("spawn {}", bootgen.display()))?;
    if !out.status.success() {
        bail!(
            "bootgen failed: {}\nstdout: {}",
            String::from_utf8_lossy(&out.stderr),
            String::from_utf8_lossy(&out.stdout)
        );
    }
    if !pdi_path.exists() {
        bail!("bootgen reported success but {} is missing", pdi_path.display());
    }

    // 4) Write the six JSON / one XML section files xclbinutil
    //    consumes. The partition JSON references the PDI by absolute
    //    path so xclbinutil can embed its bytes.
    let mem_topology = include_str!("sections/mem_topology.json");
    let ip_layout = ip_layout_json(partition.kernel_id);
    let connectivity = include_str!("sections/connectivity.json");
    let group_connectivity = include_str!("sections/group_connectivity.json");
    let group_topology = include_str!("sections/group_topology.json");
    let embedded_metadata = include_str!("sections/embedded_metadata.xml");
    let aie_partition = aie_partition_json(partition, &pdi_path);

    let mem_path = write_section(work, "mem_topology.json", mem_topology)?;
    let ip_path = write_section(work, "ip_layout.json", &ip_layout)?;
    let conn_path = write_section(work, "connectivity.json", connectivity)?;
    let gconn_path = write_section(work, "group_connectivity.json", group_connectivity)?;
    let gtop_path = write_section(work, "group_topology.json", group_topology)?;
    let meta_path = write_section(work, "embedded_metadata.xml", embedded_metadata)?;
    let aie_path = write_section(work, "aie_partition.json", &aie_partition)?;

    // 5) Compose the xclbin with xclbinutil.
    let xclbin_path = work.join("out.xclbin");
    let xclbinutil = find_tool("xclbinutil")?;
    let out = Command::new(&xclbinutil)
        .args([
            "--add-section",
        ])
        .arg(format!("MEM_TOPOLOGY:JSON:{}", mem_path.display()))
        .arg("--add-section")
        .arg(format!("IP_LAYOUT:JSON:{}", ip_path.display()))
        .arg("--add-section")
        .arg(format!("CONNECTIVITY:JSON:{}", conn_path.display()))
        .arg("--add-section")
        .arg(format!("GROUP_CONNECTIVITY:JSON:{}", gconn_path.display()))
        .arg("--add-section")
        .arg(format!("GROUP_TOPOLOGY:JSON:{}", gtop_path.display()))
        .arg("--add-section")
        .arg(format!("EMBEDDED_METADATA:RAW:{}", meta_path.display()))
        .arg("--add-section")
        .arg(format!("AIE_PARTITION:JSON:{}", aie_path.display()))
        .arg("--force")
        .arg("--output")
        .arg(&xclbin_path)
        .output()
        .with_context(|| format!("spawn {}", xclbinutil.display()))?;
    if !out.status.success() {
        bail!(
            "xclbinutil failed: {}\nstdout: {}",
            String::from_utf8_lossy(&out.stderr),
            String::from_utf8_lossy(&out.stdout)
        );
    }
    fs::read(&xclbin_path).with_context(|| xclbin_path.display().to_string())
}

fn ip_layout_json(kernel_id: u32) -> String {
    format!(
        "{{\n  \"ip_layout\": {{\n    \"m_count\": \"1\",\n    \"m_ip_data\": [\n      {{\n        \"m_type\": \"IP_PS_KERNEL\",\n        \"m_subtype\": \"DPU\",\n        \"m_functional\": \"DPU\",\n        \"m_kernel_id\": \"{:#x}\",\n        \"m_base_address\": \"not_used\",\n        \"m_name\": \"MLIR_AIE:MLIRAIE\"\n      }}\n    ]\n  }}\n}}\n",
        kernel_id
    )
}

fn aie_partition_json(spec: &PartitionSpec, pdi_path: &Path) -> String {
    let starts: Vec<String> =
        spec.start_columns.iter().map(|c| c.to_string()).collect();
    format!(
        "{{\n  \"aie_partition\": {{\n    \"name\": \"QoS\",\n    \"operations_per_cycle\": \"2048\",\n    \"inference_fingerprint\": \"23423\",\n    \"pre_post_fingerprint\": \"12345\",\n    \"partition\": {{\n      \"column_width\": {},\n      \"start_columns\": [{}]\n    }},\n    \"PDIs\": [\n      {{\n        \"uuid\": \"fc63291c-96ee-450b-aada-9e48b71113cf\",\n        \"file_name\": \"{}\",\n        \"cdo_groups\": [\n          {{\n            \"name\": \"DPU\",\n            \"type\": \"PRIMARY\",\n            \"pdi_id\": \"0x01\",\n            \"dpu_kernel_ids\": [\"{:#x}\"],\n            \"pre_cdo_groups\": [\"0xC1\"]\n          }}\n        ]\n      }}\n    ]\n  }}\n}}\n",
        spec.column_width,
        starts.join(", "),
        pdi_path.display(),
        spec.kernel_id,
    )
}

fn write_section(work: &Path, name: &str, body: &str) -> Result<PathBuf> {
    let p = work.join(name);
    fs::write(&p, body)?;
    Ok(p)
}

fn find_tool(name: &str) -> Result<PathBuf> {
    if let Ok(path) = std::env::var(format!("AIE2P_XCLBIN_{}", name.to_uppercase())) {
        return Ok(PathBuf::from(path));
    }
    let candidates = [
        PathBuf::from(format!("/usr/bin/{name}")),
        PathBuf::from(format!("/usr/local/bin/{name}")),
        PathBuf::from(format!(
            "{}/.venvs/mlir-aie/bin/{name}",
            std::env::var("HOME").unwrap_or_default()
        )),
        PathBuf::from(format!(
            "{}/.venvs/mlir-aie/lib/python3.13/site-packages/mlir_aie/bin/{name}",
            std::env::var("HOME").unwrap_or_default()
        )),
    ];
    for c in &candidates {
        if c.is_file() {
            return Ok(c.clone());
        }
    }
    bail!("{} not found on $PATH or in known mlir-aie venv paths", name);
}

fn tempdir() -> Result<PathBuf> {
    let base = std::env::temp_dir();
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let p = base.join(format!("aie2p-xclbin-{}", nonce));
    fs::create_dir_all(&p)?;
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ip_layout_json_contains_kernel_id() {
        let s = ip_layout_json(0x901);
        assert!(s.contains("0x901"), "{s}");
        assert!(s.contains("IP_PS_KERNEL"));
    }

    #[test]
    fn aie_partition_json_contains_pdi_ref() {
        let spec = PartitionSpec::default();
        let s = aie_partition_json(&spec, Path::new("/tmp/example.pdi"));
        assert!(s.contains("/tmp/example.pdi"));
        assert!(s.contains("\"column_width\": 8"));
        assert!(s.contains("\"start_columns\": [0]"));
    }
}
