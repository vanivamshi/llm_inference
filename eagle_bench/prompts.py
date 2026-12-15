"""Prompt loading: MT-Bench from the HF Hub, with a bundled fallback set."""
from __future__ import annotations

import json
from pathlib import Path

BUNDLED = Path(__file__).with_name("prompts.jsonl")


def load_prompts(source: str = "mt_bench", limit: int | None = None) -> list[str]:
    """Return a list of user prompts.

    source:
      "mt_bench"  -> HuggingFaceH4/mt_bench_prompts (first turn of each of the 80 questions)
      "bundled"   -> eagle_bench/prompts.jsonl
      <path>      -> any .jsonl file with a "prompt" field per line
    """
    prompts: list[str]
    if source == "mt_bench":
        try:
            from datasets import load_dataset

            ds = load_dataset("HuggingFaceH4/mt_bench_prompts", split="train")
            prompts = [row["prompt"][0] for row in ds]
        except Exception as exc:  # offline / dataset unavailable
            print(f"[prompts] MT-Bench unavailable ({exc!r}); using bundled prompts")
            prompts = _read_jsonl(BUNDLED)
    elif source == "bundled":
        prompts = _read_jsonl(BUNDLED)
    else:
        prompts = _read_jsonl(Path(source))
    return prompts[:limit] if limit else prompts


def _read_jsonl(path: Path) -> list[str]:
    with open(path) as f:
        return [json.loads(line)["prompt"] for line in f if line.strip()]
