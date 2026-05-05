"""Load FP16, GPTQ, and AWQ checkpoints with a uniform interface."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

logger = logging.getLogger(__name__)


def load_tokenizer(model_id: str) -> PreTrainedTokenizerBase:
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_fp16_causal_lm(
    model_id: str,
    device_map: str | dict[str, int] | None = "auto",
    torch_dtype: torch.dtype = torch.float16,
) -> PreTrainedModel:
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        device_map=device_map,
        low_cpu_mem_usage=True,
    )
    model.eval()
    return model


def load_gptq_causal_lm(
    quantized_dir: str | Path,
    device_map: str | dict[str, int] | None = "auto",
) -> PreTrainedModel:
    from .quantize_gptq import check_gptq_available

    check_gptq_available()
    from auto_gptq import AutoGPTQForCausalLM

    path = str(quantized_dir)
    kwargs: dict[str, Any] = dict(
        device_map=device_map,
        use_safetensors=True,
        use_triton=False,
    )
    try:
        model = AutoGPTQForCausalLM.from_quantized(
            path,
            inject_fused_attention=False,
            inject_fused_mlp=False,
            **kwargs,
        )
    except TypeError:
        model = AutoGPTQForCausalLM.from_quantized(path, **kwargs)
    model.eval()
    return model


def load_awq_causal_lm(
    quantized_dir: str | Path,
    device_map: str | dict[str, int] | None = "auto",
) -> Any:
    from .quantize_awq import check_awq_available

    check_awq_available()
    from awq import AutoAWQForCausalLM

    path = str(quantized_dir)
    try:
        model = AutoAWQForCausalLM.from_quantized(
            path,
            device_map=device_map,
            fuse_layers=True,
        )
    except (TypeError, AttributeError):
        model = AutoAWQForCausalLM.from_pretrained(
            path,
            torch_dtype=torch.float16,
            device_map=device_map,
        )
    model.eval()
    return model


def model_memory_device(model: PreTrainedModel) -> str:
    try:
        p = next(model.parameters())
        return str(p.device)
    except StopIteration:
        return "unknown"
