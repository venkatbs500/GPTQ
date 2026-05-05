"""
AWQ 4-bit weight quantization via AutoAWQ (optional; CUDA + awq package required).

If CUDA or the package is missing, callers should treat ``QuantizationUnavailable`` as
``status=skipped`` in the results CSV — never fabricate AWQ metrics.
"""

from __future__ import annotations

import inspect
import logging
from pathlib import Path

import torch
from transformers import PreTrainedTokenizerBase

from .quantization_exceptions import QuantizationUnavailable

logger = logging.getLogger(__name__)


def check_awq_available() -> None:
    if not torch.cuda.is_available():
        raise QuantizationUnavailable(
            "Skipped AWQ because CUDA is unavailable on this machine "
            "(AutoAWQ targets NVIDIA GPUs; see requirements-gpu.txt)."
        )
    try:
        import awq  # noqa: F401
    except ImportError as e:
        raise QuantizationUnavailable(
            "Skipped AWQ because the awq / autoawq stack is not installed "
            "(optional dependency; install requirements-gpu.txt on a CUDA system)."
        ) from e


def quantize_save_awq(
    model_id: str,
    tokenizer: PreTrainedTokenizerBase,
    calib_texts: list[str],
    out_dir: Path,
    w_bit: int = 4,
    device_map: str | dict | None = "auto",
) -> Path:
    check_awq_available()
    from awq import AutoAWQForCausalLM

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    quant_config = {"zero_point": True, "q_group_size": 128, "w_bit": w_bit, "version": "GEMM"}

    logger.info("AWQ: loading %s", model_id)
    model = AutoAWQForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        device_map=device_map,
    )

    calib_lines = [t.strip() for t in calib_texts if len(t.strip()) >= 40]
    if len(calib_lines) < 8:
        raise RuntimeError("Too few AWQ calibration lines.")

    sig = inspect.signature(model.quantize)
    kwargs = {}
    if "calib_data" in sig.parameters:
        kwargs["calib_data"] = calib_lines[:256]
    logger.info("AWQ: quantizing (calib lines=%d, w_bit=%d)", min(len(calib_lines), 256), w_bit)

    try:
        model.quantize(tokenizer, quant_config=quant_config, **kwargs)
    except TypeError:
        model.quantize(tokenizer, quant_config=quant_config)

    logger.info("AWQ: saving to %s", out_dir)
    model.save_quantized(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    return out_dir
