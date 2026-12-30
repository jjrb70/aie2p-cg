//! S12 end-to-end byte-parity check for `semantic_vmac_build`.
//!
//! Walks every `vmac.f` line in a real Peano objdump (`.asm`) and
//! asserts that the bytes `semantic_vmac_build` produces are the same
//! bytes the matching `.o` file holds at that offset. This is the
//! first integration test that drives the full parse → build → encode
//! chain against ground truth outside the hand-written per-struct
//! round-trip tests. Full-VLIW slots (nopa/nopb/vlda/vldb/mova/padda
//! co-issued with vmac) are expected to fall out of the parser — the
//! test tolerates those misses and asserts a minimum hit count that
//! the three recognised shapes (solo, paired-bcst.128, paired-shfl.64)
//! collectively cover for this kernel.
//!
//! **Note on CI/fresh clones:** `reference/peano_asm/` and
//! `reference/peano_bulk/` are `.gitignore`d (they are large
//! Peano-dump archives kept out of the repo). When they are absent,
//! both tests skip with an `eprintln!` message instead of failing, so
//! this file is safe to run on a bare checkout.

use aie2p_fe::semantic_vmac_build;
use std::fs;
use std::path::PathBuf;

/// ELF32 `.text.*` section file offset, or 0 if no such section.
/// Mirrors `tools/capture_fixtures.py::find_text_offset`.
fn find_text_offset(data: &[u8]) -> usize {
    if data.len() < 52 || &data[..4] != b"\x7fELF" {
        return 0;
    }
    let u32_at = |o: usize| u32::from_le_bytes(data[o..o + 4].try_into().unwrap());
    let u16_at = |o: usize| u16::from_le_bytes(data[o..o + 2].try_into().unwrap());
    let e_shoff = u32_at(32) as usize;
    let e_shentsize = u16_at(46) as usize;
    let e_shnum = u16_at(48) as usize;
    let e_shstrndx = u16_at(50) as usize;
    if e_shoff == 0 || e_shnum == 0 {
        return 0;
    }
    let sh = |i: usize| {
        let o = e_shoff + i * e_shentsize;
        let sh_name = u32_at(o) as usize;
        let sh_offset = u32_at(o + 16) as usize;
        let sh_size = u32_at(o + 20) as usize;
        (sh_name, sh_offset, sh_size)
    };
    let (_, strtab_off, strtab_size) = sh(e_shstrndx);
    let strtab = &data[strtab_off..strtab_off + strtab_size];
    for i in 0..e_shnum {
        let (name_off, off, _sz) = sh(i);
        let end = strtab[name_off..]
            .iter()
            .position(|&b| b == 0)
            .map(|p| name_off + p)
            .unwrap_or(strtab.len());
        let name = &strtab[name_off..end];
        if name.starts_with(b".text") {
            return off;
        }
    }
    0
}

/// Parse one objdump body line into `(file_offset, bytes, mnem_text)`
/// or `None` for header/section/blank lines. The grammar is the same
/// one `tools/capture_matmul_vmac.py` consumes.
fn parse_asm_line(line: &str) -> Option<(usize, Vec<u8>, &str)> {
    let colon = line.find(':')?;
    let off_str = line[..colon].trim();
    let off = usize::from_str_radix(off_str, 16).ok()?;
    let mut rest = line[colon + 1..].trim_start();
    let mut bytes = Vec::new();
    loop {
        let tok_end = rest.find(char::is_whitespace).unwrap_or(rest.len());
        let tok = &rest[..tok_end];
        if tok.len() == 2 && tok.chars().all(|c| c.is_ascii_hexdigit()) {
            bytes.push(u8::from_str_radix(tok, 16).ok()?);
            rest = rest[tok_end..].trim_start();
        } else {
            break;
        }
    }
    if bytes.is_empty() {
        return None;
    }
    if rest.starts_with('<') || rest.starts_with('.') {
        return None;
    }
    Some((off, bytes, rest))
}

fn reference_path(rel: &str) -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("../..");
    p.push(rel);
    p
}

#[test]
fn vmac_lines_in_bf16_tune_asm_match_object_bytes() {
    let asm_path = reference_path(
        "reference/peano_asm/bf16_tune_matmul_bf16_f32_0a377372.asm",
    );
    let obj_path = reference_path(
        "reference/peano_bulk/bf16_tune_matmul_bf16_f32_0a377372.o",
    );
    let Ok(asm) = fs::read_to_string(&asm_path) else {
        eprintln!(
            "vmac_lines_in_bf16_tune_asm_match_object_bytes: skipping — \
             {} not present (reference/peano_asm/ is .gitignored)",
            asm_path.display()
        );
        return;
    };
    let Ok(obj) = fs::read(&obj_path) else {
        eprintln!(
            "vmac_lines_in_bf16_tune_asm_match_object_bytes: skipping — \
             {} not present",
            obj_path.display()
        );
        return;
    };
    let text_off = find_text_offset(&obj);
    assert!(text_off > 0, ".text section not found in {}", obj_path.display());

    let mut tried = 0usize;
    let mut hit = 0usize;
    let mut skipped_unparsed = 0usize;
    for line in asm.lines() {
        let Some((off, bytes, mnem_text)) = parse_asm_line(line) else { continue };
        if !mnem_text.contains("vmac.f") {
            continue;
        }
        tried += 1;
        let Some(built) = semantic_vmac_build(mnem_text) else {
            // Full-VLIW shapes (12..16 B with extra slots) are not
            // yet in the three recognised variants — expected skip.
            skipped_unparsed += 1;
            continue;
        };
        assert_eq!(built.len(), bytes.len(), "size mismatch at {off:#x}: {mnem_text}");
        assert_eq!(
            built, bytes,
            "byte mismatch at {off:#x}: {mnem_text}",
        );
        let want = &obj[text_off + off..text_off + off + bytes.len()];
        assert_eq!(
            want, bytes,
            "asm vs .o disagree at {off:#x} (asm {bytes:02x?} vs obj {want:02x?})",
        );
        hit += 1;
    }
    assert!(
        hit >= 40,
        "only {hit}/{tried} vmac lines matched (skipped={skipped_unparsed})",
    );
    eprintln!(
        "vmac bytes-parity: hit={hit} tried={tried} skipped_unparsed={skipped_unparsed}",
    );
}

/// Corpus-wide sweep: every `.asm` in `reference/peano_asm/` with a
/// matching `.o` in `reference/peano_bulk/` is walked for vmac.f
/// lines. Each parse-able line is routed through `semantic_vmac_build`
/// and compared against the .o section bytes. The sweep reports the
/// aggregate hit rate — a regression here says the parametric vmac
/// path broke on a shape the fixture file didn't exercise.
#[test]
fn vmac_corpus_sweep_matches_object_bytes() {
    let asm_dir = reference_path("reference/peano_asm");
    let obj_dir = reference_path("reference/peano_bulk");
    let Ok(dir_iter) = fs::read_dir(&asm_dir) else {
        eprintln!(
            "vmac_corpus_sweep_matches_object_bytes: skipping — {} not present \
             (reference/peano_asm/ is .gitignored)",
            asm_dir.display()
        );
        return;
    };
    let entries: Vec<_> = dir_iter
        .filter_map(Result::ok)
        .filter(|e| e.path().extension().map_or(false, |x| x == "asm"))
        .collect();
    assert!(
        entries.len() >= 100,
        "expected ~500 asm files, found {}",
        entries.len()
    );

    let mut files_with_vmac = 0usize;
    let mut files_with_matching_obj = 0usize;
    let mut tried = 0usize;
    let mut hit = 0usize;
    let mut skipped_unparsed = 0usize;
    let mut mismatches = Vec::new();

    for entry in entries {
        let asm_path = entry.path();
        let stem = asm_path.file_stem().unwrap().to_string_lossy().into_owned();
        let obj_path = obj_dir.join(format!("{stem}.o"));
        let Ok(asm) = fs::read_to_string(&asm_path) else { continue };
        if !asm.contains("vmac.f") {
            continue;
        }
        files_with_vmac += 1;
        let Ok(obj) = fs::read(&obj_path) else { continue };
        let text_off = find_text_offset(&obj);
        if text_off == 0 {
            continue;
        }
        files_with_matching_obj += 1;
        for line in asm.lines() {
            let Some((off, bytes, mnem_text)) = parse_asm_line(line) else { continue };
            if !mnem_text.contains("vmac.f") {
                continue;
            }
            tried += 1;
            let Some(built) = semantic_vmac_build(mnem_text) else {
                skipped_unparsed += 1;
                continue;
            };
            let want_end = text_off + off + bytes.len();
            if want_end > obj.len() {
                mismatches.push(format!(
                    "{stem}@{off:#x}: offset past .o size",
                ));
                continue;
            }
            let want = &obj[text_off + off..want_end];
            if built != bytes || want != bytes {
                mismatches.push(format!(
                    "{stem}@{off:#x}: built={built:02x?} asm={bytes:02x?} obj={want:02x?} mnem={mnem_text}",
                ));
                continue;
            }
            hit += 1;
        }
    }

    eprintln!(
        "vmac corpus sweep: files_with_vmac={files_with_vmac} \
         files_with_matching_obj={files_with_matching_obj} \
         tried={tried} hit={hit} skipped_unparsed={skipped_unparsed} \
         mismatches={}",
        mismatches.len()
    );
    for m in mismatches.iter().take(5) {
        eprintln!("  mismatch: {m}");
    }

    assert!(
        mismatches.is_empty(),
        "vmac corpus sweep found {} mismatch(es); first: {}",
        mismatches.len(),
        mismatches.first().map(String::as_str).unwrap_or(""),
    );
    assert!(
        hit >= 40,
        "corpus sweep only matched {hit}/{tried} vmac lines",
    );
}
