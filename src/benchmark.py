"""Tokens/sec benchmark with a fixed prompt, multiple timed iterations, and console timing logs."""

from __future__ import annotations

import logging
import time
from statistics import mean, stdev

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from . import config

logger = logging.getLogger(__name__)


@torch.inference_mode()
def benchmark_generate_tokens_per_sec(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    *,
    prompt: str = config.BENCHMARK_PROMPT,
    max_new_tokens: int = config.BENCHMARK_MAX_NEW_TOKENS,
    warmup_runs: int = config.BENCHMARK_WARMUP_RUNS,
    timed_runs: int = config.BENCHMARK_TIMED_RUNS,
    device: str,
) -> float:
    model.eval()
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    print(f"  [benchmark] Fixed prompt ({len(prompt)} chars), max_new_tokens={max_new_tokens}")
    print(f"  [benchmark] Warmup runs={warmup_runs}, timed runs={timed_runs}")

    def _one_generate() -> tuple[int, float]:
        t0 = time.perf_counter()
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            use_cache=True,
        )
        t1 = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        new_tokens = out.shape[1] - inputs["input_ids"].shape[1]
        return int(new_tokens), t1 - t0

    for i in range(warmup_runs):
        n_new, _dt = _one_generate()
        print(f"  [benchmark] warmup {i + 1}/{warmup_runs}: generated {n_new} new tokens")

    rates: list[float] = []
    wall_times: list[float] = []
    for i in range(timed_runs):
        t0 = time.perf_counter()
        n_new, gen_dt = _one_generate()
        t1 = time.perf_counter()
        wall = t1 - t0
        wall_times.append(wall)
        rate = n_new / max(gen_dt, 1e-9)
        rates.append(rate)
        print(
            f"  [benchmark] timed {i + 1}/{timed_runs}: "
            f"new_tokens={n_new} wall_s={wall:.4f} gen_s={gen_dt:.4f} tok/s={rate:.2f}"
        )

    tok_per_sec = float(mean(rates))
    if len(rates) > 1:
        sd = stdev(rates)
        print(f"  [benchmark] mean tok/s={tok_per_sec:.2f} (stdev={sd:.2f}) over {timed_runs} runs")
    else:
        print(f"  [benchmark] mean tok/s={tok_per_sec:.2f} over {timed_runs} runs")
    print(f"  [benchmark] wall-clock per run (s): {[round(x, 4) for x in wall_times]}")

    logger.info(
        "Benchmark summary: mean=%.2f tok/s max_new_tokens=%d runs=%d",
        tok_per_sec,
        max_new_tokens,
        timed_runs,
    )
    return tok_per_sec
