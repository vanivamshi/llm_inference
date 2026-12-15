"""Compare a baseline run with an EAGLE run.

Reports
  * speedup         - output tokens/s (EAGLE / baseline) and paired per-request latency ratio
  * acceptance      - draft-token acceptance rate, mean acceptance length, per-position rates
  * greedy match    - with temperature 0 the outputs should match the baseline token for token
                      (except where bf16 numerics shift with batch shape)
  * distribution    - with temperature > 0, per-(prompt, position) token histograms of EAGLE vs
                      baseline are compared with total variation distance and chi-square tests.
                      A second baseline run with another seed gives the noise floor: if EAGLE is
                      lossless, base-vs-EAGLE must look like base-vs-base.

Example
  python -m eagle_bench.compare --baseline results/baseline.json --eagle results/eagle_k3.json \
      --baseline-ref results/baseline_ref.json --report results/report_k3.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------- speed / acceptance
def speedup(base: dict, spec: dict) -> dict:
    bl, sl = base["latency"], spec["latency"]
    base_tps = bl["total_output_tokens"] / bl["total_wall_s"]
    spec_tps = sl["total_output_tokens"] / sl["total_wall_s"]
    out = {
        "baseline_tok_per_s": base_tps,
        "eagle_tok_per_s": spec_tps,
        "throughput_speedup": spec_tps / base_tps,
        "baseline_wall_s": bl["total_wall_s"],
        "eagle_wall_s": sl["total_wall_s"],
    }
    # Paired per-request ratio (meaningful at batch size 1, where each batch is one request).
    if base["config"]["batch_size"] == 1 and spec["config"]["batch_size"] == 1:
        ratios = [
            (rb["batch_latency_s"] / rb["num_output_tokens"]) / (rs["batch_latency_s"] / rs["num_output_tokens"])
            for rb, rs in zip(bl["requests"], sl["requests"])
            if rb["num_output_tokens"] and rs["num_output_tokens"]
        ]
        out["per_request_speedup_median"] = float(np.median(ratios))
        out["per_request_speedup_p10_p90"] = [float(np.percentile(ratios, 10)), float(np.percentile(ratios, 90))]
    return out


def acceptance(spec: dict) -> dict | None:
    m = spec["latency"].get("spec_metrics")
    if not m or not m["vllm:spec_decode_num_drafts"]:
        return None
    drafts = m["vllm:spec_decode_num_drafts"]
    proposed = m["vllm:spec_decode_num_draft_tokens"]
    accepted = m["vllm:spec_decode_num_accepted_tokens"]
    per_pos = m.get("vllm:spec_decode_num_accepted_tokens_per_pos") or []
    return {
        "num_drafts": drafts,
        "draft_tokens": proposed,
        "accepted_tokens": accepted,
        "acceptance_rate": accepted / proposed,
        # tokens emitted per target forward pass: accepted drafts + 1 token from the target itself
        "mean_acceptance_length": 1 + accepted / drafts,
        "per_position_acceptance": [a / drafts for a in per_pos],
    }


# --------------------------------------------------------------------------- greedy equivalence
def greedy_match(base: dict, spec: dict) -> dict:
    exact, prefix_fracs, first_div = 0, [], []
    pairs = list(zip(base["latency"]["requests"], spec["latency"]["requests"]))
    for rb, rs in pairs:
        a, b = rb["token_ids"], rs["token_ids"]
        n = 0
        for x, y in zip(a, b):
            if x != y:
                break
            n += 1
        if a == b:
            exact += 1
        else:
            first_div.append(n)
        prefix_fracs.append(n / max(len(a), len(b), 1))
    return {
        "num_requests": len(pairs),
        "exact_match_rate": exact / max(len(pairs), 1),
        "mean_matching_prefix_fraction": float(np.mean(prefix_fracs)) if prefix_fracs else None,
        "median_first_divergence_pos": float(np.median(first_div)) if first_div else None,
    }


# --------------------------------------------------------------------------- distribution check
def tvd(a: list[int], b: list[int]) -> float:
    """Total variation distance between two empirical token distributions."""
    ca, cb = Counter(a), Counter(b)
    na, nb = len(a), len(b)
    return 0.5 * sum(abs(ca[t] / na - cb[t] / nb) for t in set(ca) | set(cb))


def chi2_pvalue(a: list[int], b: list[int], min_expected: float = 5.0) -> float | None:
    """Two-sample chi-square homogeneity test; tokens with small expected counts are pooled."""
    from scipy.stats import chi2_contingency

    ca, cb = Counter(a), Counter(b)
    na, nb = len(a), len(b)
    frac_a = na / (na + nb)
    rows_a, rows_b, other_a, other_b = [], [], 0, 0
    for t in set(ca) | set(cb):
        tot = ca[t] + cb[t]
        if min(tot * frac_a, tot * (1 - frac_a)) >= min_expected:
            rows_a.append(ca[t])
            rows_b.append(cb[t])
        else:
            other_a += ca[t]
            other_b += cb[t]
    if other_a + other_b:
        rows_a.append(other_a)
        rows_b.append(other_b)
    if len(rows_a) < 2:
        return None  # effectively deterministic position: nothing to test
    return float(chi2_contingency(np.array([rows_a, rows_b]))[1])


def distribution_distance(samples_a: list[list[list[int]]], samples_b: list[list[list[int]]]) -> dict:
    """samples_x[prompt][sample] = token ids. Compare marginals at every (prompt, position).

    Equal joint distributions imply equal per-position marginals, so a lossless method must
    pass this; per-position marginals keep the histograms dense enough to test.
    """
    tvds, pvals = [], []
    for pa, pb in zip(samples_a, samples_b):
        length = min(min(len(s) for s in pa), min(len(s) for s in pb))
        for pos in range(length):
            ta = [s[pos] for s in pa]
            tb = [s[pos] for s in pb]
            tvds.append(tvd(ta, tb))
            p = chi2_pvalue(ta, tb)
            if p is not None:
                pvals.append(p)
    pv = np.array(pvals)
    return {
        "num_cells": len(tvds),
        "mean_tvd": float(np.mean(tvds)),
        "num_tests": int(pv.size),
        # under H0 (same distribution) ~5% of tests reject at alpha=0.05
        "reject_rate_at_0.05": float((pv < 0.05).mean()) if pv.size else None,
        "min_pvalue_bonferroni": float(min(pv.min() * pv.size, 1.0)) if pv.size else None,
    }


def distribution_check(base: dict, spec: dict, base_ref: dict | None) -> dict | None:
    if "sampling" not in base or "sampling" not in spec:
        return None
    out = {"baseline_vs_eagle": distribution_distance(base["sampling"]["samples"], spec["sampling"]["samples"])}
    if base_ref and "sampling" in base_ref:
        ref = distribution_distance(base["sampling"]["samples"], base_ref["sampling"]["samples"])
        out["baseline_vs_baseline_ref"] = ref
        out["tvd_ratio_vs_noise_floor"] = out["baseline_vs_eagle"]["mean_tvd"] / ref["mean_tvd"]
    return out


# --------------------------------------------------------------------------- CLI
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--eagle", type=Path, required=True)
    p.add_argument("--baseline-ref", type=Path, default=None, help="second baseline (other seed) = noise floor")
    p.add_argument("--report", type=Path, default=None)
    args = p.parse_args()

    base = json.loads(args.baseline.read_text())
    spec = json.loads(args.eagle.read_text())
    ref = json.loads(args.baseline_ref.read_text()) if args.baseline_ref else None

    report = {
        "eagle_config": {k: spec["config"][k] for k in ("mode", "num_spec_tokens", "batch_size", "max_tokens")},
        "env": spec.get("env"),
        "speed": speedup(base, spec),
        "acceptance": acceptance(spec),
        "greedy_equivalence": greedy_match(base, spec),
        "distribution": distribution_check(base, spec, ref),
    }

    s, a, g, d = report["speed"], report["acceptance"], report["greedy_equivalence"], report["distribution"]
    k = spec["config"]["num_spec_tokens"]
    print(f"\n=== {spec['config']['mode'].upper()} (k={k}) vs baseline, batch size {spec['config']['batch_size']} ===")
    print(f"throughput : {s['baseline_tok_per_s']:.1f} -> {s['eagle_tok_per_s']:.1f} tok/s  "
          f"speedup {s['throughput_speedup']:.2f}x")
    if "per_request_speedup_median" in s:
        lo, hi = s["per_request_speedup_p10_p90"]
        print(f"per-request: median speedup {s['per_request_speedup_median']:.2f}x (p10 {lo:.2f}x, p90 {hi:.2f}x)")
    if a:
        pos = ", ".join(f"{x:.2f}" for x in a["per_position_acceptance"])
        print(f"acceptance : {a['acceptance_rate']:.1%} of draft tokens accepted; "
              f"mean acceptance length {a['mean_acceptance_length']:.2f}; per position [{pos}]")
    else:
        print("acceptance : spec-decode metrics unavailable (needs vLLM V1 with llm.get_metrics())")
    print(f"greedy     : {g['exact_match_rate']:.1%} of outputs identical to baseline; "
          f"mean matching prefix {g['mean_matching_prefix_fraction']:.1%}")
    if d:
        be = d["baseline_vs_eagle"]
        line = f"sampling   : mean TVD base-vs-eagle {be['mean_tvd']:.4f}, chi2 reject@0.05 {be['reject_rate_at_0.05']:.1%}"
        if "baseline_vs_baseline_ref" in d:
            bb = d["baseline_vs_baseline_ref"]
            line += (f" | noise floor base-vs-base {bb['mean_tvd']:.4f}, reject {bb['reject_rate_at_0.05']:.1%}"
                     f" | ratio {d['tvd_ratio_vs_noise_floor']:.2f}")
        print(line)

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2))
        print(f"wrote {args.report}")


if __name__ == "__main__":
    main()
