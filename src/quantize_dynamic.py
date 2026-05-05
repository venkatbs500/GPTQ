"""
Mac/CPU-friendly baseline: PyTorch dynamic INT8 on ``nn.Linear`` (post-training).

This is **not** GPTQ. It uses ``torch.quantization.quantize_dynamic`` and is intended as an
honest CPU/MPS-host fallback when ``auto-gptq`` / CUDA are unavailable.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, PreTrainedModel, PreTrainedTokenizerBase

logger = logging.getLogger(__name__)

META_NAME = "dynamic_int8_meta.json"


def prepare_dynamic_int8_artifact(
    model_id: str,
    tokenizer: PreTrainedTokenizerBase,
    out_dir: Path,
    *,
    reuse: bool,
) -> Path:
    """
    Persist tokenizer + metadata. The quantized module is built on load (CPU, float32 → dynamic int8).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / META_NAME
    if reuse and meta_path.exists():
        try:
            prev = json.loads(meta_path.read_text(encoding="utf-8"))
            if prev.get("model_id") == model_id:
                logger.info("Dynamic INT8: reusing artifact metadata at %s", out_dir)
                return out_dir
        except (json.JSONDecodeError, OSError):
            pass

    meta = {
        "model_id": model_id,
        "method": "dynamic_int8_fallback",
        "description": "PyTorch quantize_dynamic(nn.Linear -> qint8); CPU baseline, not GPTQ.",
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    tokenizer.save_pretrained(out_dir)
    logger.info("Dynamic INT8: wrote metadata and tokenizer to %s", out_dir)
    return out_dir


def load_dynamic_int8_model(out_dir: Path) -> PreTrainedModel:
    """Load float model on CPU, apply dynamic INT8 to Linear layers, return eval model."""
    out_dir = Path(out_dir)
    meta = json.loads((out_dir / META_NAME).read_text(encoding="utf-8"))
    model_id = meta["model_id"]
    logger.info("Dynamic INT8: loading %s on CPU (float32) then quantize_dynamic ...", model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
        device_map="cpu",
    )
    model.eval()
    qmodel = torch.quantization.quantize_dynamic(
        model,
        {nn.Linear},
        dtype=torch.qint8,
        inplace=False,
    )
    qmodel.eval()
    logger.info("Dynamic INT8: ready on CPU (Linear layers dynamically quantized).")
    return qmodel
