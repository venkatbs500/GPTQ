"""GPTQ post-training quantization using AutoGPTQ (optional; CUDA + auto-gptq required)."""

from __future__ import annotations

import logging
from pathlib import Path

import torch
from transformers import PreTrainedTokenizerBase

from . import config
from .quantization_exceptions import QuantizationUnavailable

logger = logging.getLogger(__name__)


def check_gptq_available() -> None:
    """Raise QuantizationUnavailable if GPTQ cannot run (caller logs as skipped)."""
    if not torch.cuda.is_available():
        raise QuantizationUnavailable(
            "Skipped GPTQ because CUDA is unavailable on this machine "
            "(auto-gptq targets NVIDIA GPUs; see requirements-gpu.txt)."
        )
    try:
        import auto_gptq  # noqa: F401
    except ImportError as e:
        raise QuantizationUnavailable(
            "Skipped GPTQ because auto-gptq is not installed "
            "(optional dependency; install requirements-gpu.txt on a CUDA system)."
        ) from e


def _calibration_examples(
    tokenizer: PreTrainedTokenizerBase,
    texts: list[str],
    max_samples: int,
    max_seq_length: int,
) -> list[dict]:
    examples: list[dict] = []
    for text in texts:
        line = text.strip()
        if len(line) < 40:
            continue
        enc = tokenizer(
            line,
            return_tensors="pt",
            max_length=max_seq_length,
            truncation=True,
        )
        ex = {k: v for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        if ex["input_ids"].shape[1] < 32:
            continue
        examples.append(ex)
        if len(examples) >= max_samples:
            break
    if len(examples) < 8:
        raise RuntimeError("Too few GPTQ calibration examples; check dataset filtering.")
    return examples


def quantize_save_gptq(
    model_id: str,
    bits: int,
    tokenizer: PreTrainedTokenizerBase,
    calib_texts: list[str],
    out_dir: Path,
    device_map: str | dict | None = "auto",
) -> Path:
    check_gptq_available()
    from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    quantize_config = BaseQuantizeConfig(
        bits=bits,
        group_size=128,
        damp_percent=0.01,
        desc_act=False,
        sym=True,
        true_sequential=True,
    )

    logger.info("GPTQ: loading %s for %d-bit quantization", model_id, bits)
    try:
        model = AutoGPTQForCausalLM.from_pretrained(
            model_id,
            quantize_config,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            device_map=device_map,
            attn_implementation="eager",
        )
    except TypeError:
        model = AutoGPTQForCausalLM.from_pretrained(
            model_id,
            quantize_config,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            device_map=device_map,
        )

    examples = _calibration_examples(
        tokenizer,
        calib_texts,
        max_samples=config.CALIB_SAMPLES,
        max_seq_length=config.CALIB_SEQ_LEN,
    )
    logger.info("GPTQ: quantizing with %d examples (seq_len<=%d)", len(examples), config.CALIB_SEQ_LEN)
    model.quantize(examples, batch_size=1, use_triton=False)

    logger.info("GPTQ: saving quantized model to %s", out_dir)
    model.save_quantized(str(out_dir), use_safetensors=True)
    tokenizer.save_pretrained(str(out_dir))
    return out_dir
