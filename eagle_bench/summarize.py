"""Print one table row per compare.py report (e.g. a sweep over num_speculative_tokens)."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main(paths: list[str]) -> None:
    rows = []
    for p in paths:
        r = json.loads(Path(p).read_text())
        a = r["acceptance"] or {}
        d = r["distribution"] or {}
        rows.append((
            r["eagle_config"]["mode"], r["eagle_config"]["num_spec_tokens"],
            r["speed"]["throughput_speedup"], r["speed"]["eagle_tok_per_s"],
            a.get("acceptance_rate"), a.get("mean_acceptance_length"),
            r["greedy_equivalence"]["exact_match_rate"], d.get("tvd_ratio_vs_noise_floor"),
        ))
    rows.sort(key=lambda x: (x[0], x[1]))
    fmt = lambda v, f: "n/a" if v is None else format(v, f)
    print(f"{'method':<7} {'k':>2} {'speedup':>8} {'tok/s':>7} {'accept':>7} {'acc.len':>7} {'greedy=':>8} {'TVD/floor':>9}")
    for m, k, sp, tps, ar, al, gm, tr in rows:
        print(f"{m:<7} {k:>2} {sp:>7.2f}x {tps:>7.1f} {fmt(ar, '>7.1%')} {fmt(al, '>7.2f')} "
              f"{gm:>8.1%} {fmt(tr, '>9.2f')}")


if __name__ == "__main__":
    main(sys.argv[1:])
