"""Run ONE vLLM engine configuration (baseline or EAGLE) and dump raw results to JSON.

Each configuration runs in its own process so GPU memory is fully released between
runs; `compare.py` then turns the JSON files into speedup / acceptance / equivalence numbers.

Phases
  1. warmup     - a few untimed requests (CUDA graphs, allocator, etc.)
  2. latency    - greedy decoding of every prompt at a fixed batch size (default 1, the
                  regime where speculative decoding pays off). Wall time, output tokens and
                  output token ids are recorded; spec-decode counters are snapshotted
                  before/after so acceptance is measured on exactly this phase.
  3. sampling   - temperature sampling of N fixed-length continuations per prompt, used
                  by compare.py to check that EAGLE preserves the target distribution.

Example
  python -m eagle_bench.run_engine --mode baseline --out results/baseline.json
  python -m eagle_bench.run_engine --mode eagle --num-spec-tokens 3 --out results/eagle_k3.json
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

from eagle_bench.prompts import load_prompts

TARGET_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
DRAFT_MODELS = {
    "eagle": "yuhuili/EAGLE-LLaMA3.1-Instruct-8B",
    "eagle3": "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B",
}

SPEC_COUNTERS = (
    "vllm:spec_decode_num_drafts",
    "vllm:spec_decode_num_draft_tokens",
    "vllm:spec_decode_num_accepted_tokens",
)
SPEC_PER_POS = "vllm:spec_decode_num_accepted_tokens_per_pos"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["baseline", "eagle", "eagle3"], required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--target-model", default=TARGET_MODEL)
    p.add_argument("--draft-model", default=None, help="override the EAGLE head checkpoint")
    p.add_argument("--num-spec-tokens", type=int, default=3, help="draft tokens proposed per step (k)")
    p.add_argument("--prompts", default="mt_bench", help="mt_bench | bundled | path/to.jsonl")
    p.add_argument("--num-prompts", type=int, default=80)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=1, help="requests submitted together in the latency phase")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--skip-latency", action="store_true", help="only run the sampling phase")
    p.add_argument("--sample-prompts", type=int, default=16, help="prompts used for the distribution check")
    p.add_argument("--samples-per-prompt", type=int, default=256)
    p.add_argument("--sample-len", type=int, default=8, help="tokens per sampled continuation")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0, help="engine seed (use different seeds per run)")
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--enforce-eager", action="store_true")
    return p.parse_args()


def build_llm(args: argparse.Namespace):
    from vllm import LLM

    kwargs = dict(
        model=args.target_model,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=args.enforce_eager,
        seed=args.seed,
        disable_log_stats=False,  # required for spec-decode metrics via llm.get_metrics()
    )
    if args.mode != "baseline":
        kwargs["speculative_config"] = {
            "method": args.mode,
            "model": args.draft_model or DRAFT_MODELS[args.mode],
            "num_speculative_tokens": args.num_spec_tokens,
            "draft_tensor_parallel_size": 1,
        }
    return LLM(**kwargs)


def to_token_prompts(llm, prompts: list[str]) -> list[dict]:
    """Apply the Llama-3.1 chat template and hand vLLM token ids (avoids a double BOS)."""
    tok = llm.get_tokenizer()
    out = []
    for p in prompts:
        # Render to text, then tokenize without adding special tokens: the template already
        # starts with <|begin_of_text|>. (transformers 5 returns a dict from tokenize=True.)
        text = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        out.append({"prompt_token_ids": [int(i) for i in ids]})
    return out


def spec_snapshot(llm) -> dict | None:
    """Read cumulative spec-decode counters from the engine (vLLM V1 metrics API)."""
    if not hasattr(llm, "get_metrics"):
        return None
    snap: dict = {name: 0 for name in SPEC_COUNTERS}
    snap[SPEC_PER_POS] = []
    for m in llm.get_metrics():
        if m.name in SPEC_COUNTERS:
            snap[m.name] += m.value
        elif m.name == SPEC_PER_POS:
            vals = list(m.values)
            acc = snap[SPEC_PER_POS]
            acc.extend([0] * (len(vals) - len(acc)))
            for i, v in enumerate(vals):
                acc[i] += v
    return snap


def spec_delta(before: dict | None, after: dict | None) -> dict | None:
    if before is None or after is None:
        return None
    d = {k: after[k] - before[k] for k in SPEC_COUNTERS}
    b, a = before[SPEC_PER_POS], after[SPEC_PER_POS]
    b = b + [0] * (len(a) - len(b))
    d[SPEC_PER_POS] = [x - y for x, y in zip(a, b)]
    return d


def run_latency(llm, token_prompts: list[dict], args) -> dict:
    from vllm import SamplingParams

    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    requests = []
    before = spec_snapshot(llm)
    t_start = time.perf_counter()
    for i in range(0, len(token_prompts), args.batch_size):
        batch = token_prompts[i : i + args.batch_size]
        t0 = time.perf_counter()
        outs = llm.generate(batch, sp, use_tqdm=False)
        dt = time.perf_counter() - t0
        for j, o in enumerate(outs):
            ids = list(o.outputs[0].token_ids)
            requests.append(
                {
                    "prompt_idx": i + j,
                    "batch_latency_s": dt,
                    "num_output_tokens": len(ids),
                    "token_ids": ids,
                    "text": o.outputs[0].text,
                }
            )
    total = time.perf_counter() - t_start
    after = spec_snapshot(llm)
    return {
        "total_wall_s": total,
        "total_output_tokens": sum(r["num_output_tokens"] for r in requests),
        "requests": requests,
        "spec_metrics": spec_delta(before, after),
    }


def run_sampling(llm, token_prompts: list[dict], args) -> dict:
    """N independent fixed-length samples per prompt (prompts replicated, not n>1, for
    compatibility across vLLM versions with speculative decoding)."""
    from vllm import SamplingParams

    sp = SamplingParams(temperature=args.temperature, top_p=1.0, max_tokens=args.sample_len,
                        min_tokens=args.sample_len, ignore_eos=True)
    chosen = token_prompts[: args.sample_prompts]
    flat = [p for p in chosen for _ in range(args.samples_per_prompt)]
    outs = llm.generate(flat, sp, use_tqdm=True)
    samples = [[] for _ in chosen]
    for k, o in enumerate(outs):
        samples[k // args.samples_per_prompt].append(list(o.outputs[0].token_ids))
    return {"temperature": args.temperature, "sample_len": args.sample_len, "samples": samples}


def main() -> None:
    args = parse_args()
    import vllm

    prompts = load_prompts(args.prompts, args.num_prompts)
    llm = build_llm(args)
    token_prompts = to_token_prompts(llm, prompts)

    result: dict = {
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "env": {"vllm": vllm.__version__, "python": platform.python_version()},
        "num_prompts": len(prompts),
    }
    try:
        import torch

        result["env"]["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        pass

    if not args.skip_latency:
        from vllm import SamplingParams

        llm.generate(token_prompts[: args.warmup], SamplingParams(temperature=0.0, max_tokens=64), use_tqdm=False)
        result["latency"] = run_latency(llm, token_prompts, args)
        lat = result["latency"]
        print(f"[{args.mode}] {lat['total_output_tokens']} tokens in {lat['total_wall_s']:.2f}s "
              f"-> {lat['total_output_tokens'] / lat['total_wall_s']:.1f} tok/s")

    if args.sample_prompts > 0 and args.samples_per_prompt > 0:
        result["sampling"] = run_sampling(llm, token_prompts, args)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result))
    print(f"[{args.mode}] wrote {args.out}")


if __name__ == "__main__":
    main()
