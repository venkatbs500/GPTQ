#!/usr/bin/env python3
"""
Lightweight environment verification: HF model + WikiText load + one forward pass.

Exit code 0 prints "Environment ready"; non-zero on failure.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from src import config


def main() -> int:
    parser = argparse.ArgumentParser(description="Sanity check for models, dataset, and torch.")
    parser.add_argument("--model", type=str, default="facebook/opt-125m", help="HF model id to probe.")
    parser.add_argument(
        "--device-map",
        type=str,
        default="auto",
        help='HF device_map (use "cpu" to force CPU).',
    )
    args = parser.parse_args()

    print("=== Sanity check: starting ===")
    print(f"Model: {args.model}")
    print(f"Torch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}")

    print("Loading WikiText-2 (raw v1) train split (first rows only)...")
    ds = load_dataset(config.DATASET_NAME, config.DATASET_CONFIG, split=config.TRAIN_SPLIT)
    sample = ds[0]
    assert "text" in sample, "Dataset row missing 'text' field"
    print(f"Dataset OK: first row text length={len(sample['text'] or '')}")

    print("Loading tokenizer...")
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    print("Tokenizer OK.")

    print("Loading FP16 causal LM (small forward)...")
    device_map: str | dict | None = args.device_map
    if device_map == "cpu":
        device_map = "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        device_map=device_map,
        low_cpu_mem_usage=True,
    )
    model.eval()
    dev = next(model.parameters()).device
    text = (sample.get("text") or "Hello world.")[:512]
    enc = tok(text, return_tensors="pt", truncation=True, max_length=32)
    enc = {k: v.to(dev) for k, v in enc.items()}
    with torch.inference_mode():
        out = model(**enc)
        _ = out.logits
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    print(f"Forward pass OK on device={dev}.")

    print("Environment ready")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        print(f"Sanity check FAILED: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
