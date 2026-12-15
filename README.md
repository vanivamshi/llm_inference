# EAGLE speculative decoding for Llama-3.1-8B on vLLM

This project measures how much **EAGLE** speculative decoding speeds up
`meta-llama/Llama-3.1-8B-Instruct` in vLLM. It also checks that the speedup does not change what the model outputs.

## Results
Measured with `scripts/run_all.sh`: 80 MT-Bench prompts, up to 256 new tokens each, batch size 1, one NVIDIA A40, vLLM 0.35.0, bf16,
EAGLE-1 head `yuhuili/EAGLE-LLaMA3.1-Instruct-8B`. Baseline: **35.6 tok/s**.

| k (draft tokens) | Speedup | tok/s | Drafts accepted | Tokens per target pass | Greedy outputs identical | Sampling TVD / noise floor |
|---|---|---|---|---|---|---|
| 1 | 1.48x | 52.5 | 71.0% | 1.71 | 38.8% | 1.04 |
| 2 | 1.66x | 59.1 | 55.4% | 2.11 | 38.8% | 1.00 |
| 3 | **1.67x** | 59.4 | 43.4% | 2.30 | 38.8% | 1.07 |
| 4 | 1.61x | 57.2 | 34.6% | 2.38 | 42.5% | 0.95 |
| 5 | 1.53x | 54.5 | 28.6% | 2.43 | 43.8% | 0.99 |

- The first draft token is accepted 68–71% of the time at every k. Acceptance falls at later positions (k=5: 0.68 / 0.39 / 0.20 / 0.10 / 0.05),
  so the speedup peaks at k=2–3.
- Sampled outputs are statistically consistent with the baseline: the TVD ratio vs the noise floor is about 1.
- Greedy outputs often drift apart late in the sequence. The likely cause is bf16 numerics that differ between the multi-token verification
  path and the single-token decode path. The divergence pattern is the same for k=1–3, which points to numerics, not k.

The raw per-run outputs and the report for each k are in `results/`. Numbers will differ with the GPU, the vLLM version and the prompt set.

## How it works
EAGLE adds a small autoregressive head that works on the target model's top-layer features. The head drafts
`k` tokens. Then one forward pass of the target model checks all of them. Draft tokens are accepted by rejection sampling, so the
output distribution is the same as the target model's. Each target pass emits `1 + (accepted drafts)` tokens instead of 1.

| Piece | File |
|---|---|
| Runs one engine config (baseline / EAGLE / EAGLE-3) and records timing, outputs and spec-decode counters | `eagle_bench/run_engine.py` |
| Calculates speedup, acceptance and the equivalence checks | `eagle_bench/compare.py` |
| Builds a sweep table over `k` | `eagle_bench/summarize.py` |
| Runs the whole experiment | `scripts/run_all.sh` |
| OpenAI-compatible server with EAGLE | `scripts/serve_eagle.sh` |

## Metrics
- **Speedup:** output tokens/s of EAGLE divided by baseline, over the same prompts with greedy decoding.
  The report also gives a paired per-request latency ratio (median, p10/p90).
- **Acceptance rate:** `accepted_tokens / draft_tokens`, taken from vLLM's `vllm:spec_decode_*` counters
  (`llm.get_metrics()`). Only the timed phase is counted. The report also gives the mean acceptance length
  (`1 + accepted/drafts`) and the acceptance rate at each draft position.
- **Baseline-equivalence checks:**
  1. *Greedy:* at temperature 0, outputs should match the baseline token for token. Sometimes they diverge late
     because bf16 kernels give slightly different numbers at different batch shapes. That is why the report also gives the matching-prefix fraction.
  2. *Sampling:* at temperature 1, the script draws 256 fixed-length samples per prompt from each engine. It compares the token histograms at each
     (prompt, position) using total variation distance and chi-square tests. A second baseline run with a
     different seed sets the **noise floor**. If EAGLE is lossless, the TVD between baseline and EAGLE should be about the same as the TVD
     between the two baseline runs (ratio ≈ 1), and the chi-square rejection rate should stay near 5%.

## Run
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
huggingface-cli login            # Llama-3.1 is gated
PYTHON=.venv/bin/python bash scripts/run_all.sh   # baseline + noise floor + EAGLE k=1..5 (1 GPU, 24GB+, ~1h on an A40)
```
Without access to the gated repo, point `TARGET` at an ungated copy of the same weights. The results above used
`TARGET=unsloth/Llama-3.1-8B-Instruct`.
You can set these environment variables: `METHOD=eagle3`, `KS="3"`, `BATCH=4`, `NUM_PROMPTS=40`, `MAX_TOKENS=512`,
and `PROMPTS=bundled` (to run offline, without MT-Bench).

To run one config by hand:
```bash
python -m eagle_bench.run_engine --mode baseline --out results/baseline.json
python -m eagle_bench.run_engine --mode baseline --seed 1 --skip-latency --out results/baseline_ref.json
python -m eagle_bench.run_engine --mode eagle --num-spec-tokens 3 --seed 7 --out results/eagle_k3.json
python -m eagle_bench.compare --baseline results/baseline.json --eagle results/eagle_k3.json \
    --baseline-ref results/baseline_ref.json --report results/report_k3.json
```

## Notes
- Speculative decoding helps most at **small batch sizes**, where decoding is limited by memory bandwidth. At high
  concurrency the target model's batch is already busy, so the speedup shrinks.
- The default draft head is `yuhuili/EAGLE-LLaMA3.1-Instruct-8B`. EAGLE-3 (`--mode eagle3`) usually has higher
  acceptance.
- Each config runs in a separate process so GPU memory is fully released between runs.
- Needs vLLM ≥ 0.10 (V1 engine, `LLM.get_metrics()`). Tested on 0.35.0. On older versions, acceptance shows as unavailable.
