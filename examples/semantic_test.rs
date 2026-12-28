use aie2p_fe::semantic_template;

fn main() {
    let samples = [
        ("llvm.aie2p.event", "intrinsic"),
        ("llvm.aie2p.acquire", "intrinsic"),
        ("br_unconditional", "control"),
        ("icmp_eq", "control"),
        ("select", "control"),
        ("zext_i16_i32", "conv"),
        ("fadd", "fp"),
        ("fmul", "fp"),
        ("fma", "fp"),
        ("gep_offset", "mem"),
        ("alloca_i32", "mem"),
        ("load_i8", "mem"),
        ("sub", "scalar"),
        ("mul", "scalar"),
        ("shl", "scalar"),
        ("vadd", "vec"),
        ("vsub", "vec"),
        ("vand", "vec"),
    ];
    let mut hits = 0;
    let mut misses = Vec::new();
    for (key, fam) in &samples {
        match semantic_template(key) {
            Some(bytes) => {
                hits += 1;
                println!("  [{}] {:<32} {:>3} bytes ✓", fam, key, bytes.len());
            }
            None => {
                misses.push((key.to_string(), fam.to_string()));
                println!("  [{}] {:<32}   MISS", fam, key);
            }
        }
    }
    println!();
    println!("Total: {}/{} semantics resolved via unified lookup", hits, samples.len());
}
