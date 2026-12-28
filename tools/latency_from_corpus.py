#!/usr/bin/env python3
"""Point #5 (datengetrieben): Infer per-opcode latency by measuring the
cycle-distance in Peano output between a producer and its consumer.

For every packet in the 543-file corpus we walk the slot ops and track
each defined register's next-use offset. The distribution of per-opcode
"min observed def-to-use distance" is a good proxy for the compiler's
latency model, since Peano wouldn't schedule a use earlier than the
producer's real latency allows.
"""
from __future__ import annotations
import json
import re
from collections import defaultdict
from pathlib import Path

LINE_RE = re.compile(r"^\s*([0-9a-f]+):\s+((?:[0-9a-f]{2}\s+)+)\s*(.*)$")
REG_RE = re.compile(r"\b([rwpxmsdj][0-9a-f]+|lc|ls|le|sp)\b")


def main() -> int:
    asm_dir = Path("reference/peano_asm")
    if not asm_dir.exists():
        print(f"no corpus at {asm_dir}"); return 2

    # (opcode, defined_reg) -> cycle; walk forward packets.
    opcode_to_min_lat: dict[str, int] = {}
    opcode_to_latsamples: dict[str, list[int]] = defaultdict(list)

    for asm in sorted(asm_dir.glob("*.asm")):
        # Build cycle -> [(mnem, dsts, srcs)]
        cycles: list[list[tuple[str, list[str], list[str]]]] = []
        for line in asm.read_text(errors="replace").splitlines():
            m = LINE_RE.match(line)
            if not m: continue
            asm_text = m.group(3).strip()
            ops: list[tuple[str, list[str], list[str]]] = []
            for part in asm_text.split(";"):
                part = part.strip()
                if not part: continue
                tokens = part.split(None, 1)
                head = tokens[0]
                if head.startswith("nop"): continue
                rest = tokens[1] if len(tokens) > 1 else ""
                regs = REG_RE.findall(rest)
                # Heuristic: first register is destination, rest sources
                dst = [regs[0]] if regs else []
                src = regs[1:] if len(regs) > 1 else []
                ops.append((head, dst, src))
            cycles.append(ops)

        # For each definition, find earliest consumer
        for ci, pkt in enumerate(cycles):
            for mnem, dst, _ in pkt:
                if not dst: continue
                d = dst[0]
                # Look forward for use of `d`
                for cj in range(ci + 1, min(ci + 20, len(cycles))):
                    for _, _, srcs in cycles[cj]:
                        if d in srcs:
                            gap = cj - ci
                            opcode_to_latsamples[mnem].append(gap)
                            if mnem not in opcode_to_min_lat or opcode_to_min_lat[mnem] > gap:
                                opcode_to_min_lat[mnem] = gap
                            break
                    else:
                        continue
                    break

    # Combine with heuristic model
    out = {}
    for mnem, samples in opcode_to_latsamples.items():
        samples.sort()
        # p10 of distribution is a robust min-observed-latency
        p10 = samples[max(0, len(samples) // 10 - 1)]
        out[mnem] = {
            "latency_p10": p10,
            "latency_min": min(samples),
            "latency_median": samples[len(samples) // 2],
            "samples": len(samples),
        }

    Path("reference/latencies_corpus.json").write_text(
        json.dumps(out, indent=2, sort_keys=True))
    print(f"wrote reference/latencies_corpus.json with {len(out)} opcodes")
    print("Top 10 by sample count:")
    for m in sorted(out, key=lambda k: -out[k]["samples"])[:10]:
        v = out[m]
        print(f"  {m:<14s} p10={v['latency_p10']:>2} median={v['latency_median']:>2} min={v['latency_min']:>2} n={v['samples']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
