"""Central configuration for reproducibility and experiment paths."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
RESULTS_DIR = PROJECT_ROOT / "results"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORT_FIGURES_DIR = PROJECT_ROOT / "report" / "figures"
REPORT_TABLES_DIR = PROJECT_ROOT / "report" / "tables"
RESULTS_CSV = RESULTS_DIR / "results.csv"

DATASET_NAME = "wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"
VAL_SPLIT = "validation"
TRAIN_SPLIT = "train"

# Required default; optional larger model gated by CLI / env.
DEFAULT_MODEL_IDS = ("facebook/opt-125m",)
OPTIONAL_LARGE_MODEL = "facebook/opt-1.3b"

SEED = int(os.environ.get("GPTQ_STUDY_SEED", "42"))

# Perplexity evaluation
PPL_MAX_LENGTH = 2048
PPL_STRIDE = 512
PPL_MAX_EVAL_TOKENS: int | None = None  # set e.g. 32768 for faster dev runs
# Limit number of non-empty validation *rows* concatenated for PPL (None = use full split).
PPL_MAX_SAMPLES_DEFAULT = int(os.environ.get("GPTQ_STUDY_PPL_MAX_SAMPLES", "500"))

# Calibration for quantization
CALIB_SAMPLES = int(os.environ.get("GPTQ_STUDY_CALIB_SAMPLES", "128"))
CALIB_SEQ_LEN = int(os.environ.get("GPTQ_STUDY_CALIB_SEQ_LEN", "512"))

# Benchmark
BENCHMARK_PROMPT = (
    "Post-training quantization reduces memory and latency for large language models "
    "while preserving accuracy when calibrated on representative text. "
)
BENCHMARK_MAX_NEW_TOKENS = 128
BENCHMARK_WARMUP_RUNS = 2
BENCHMARK_TIMED_RUNS = 5


@dataclass
class RunConfig:
    """Runtime options for a single study run."""

    model_ids: tuple[str, ...] = DEFAULT_MODEL_IDS
    skip_awq: bool = False
    skip_gptq: bool = False
    reuse_artifacts: bool = True
    device: str | None = None  # "cuda", "cpu", or None for auto
    ppl_max_eval_tokens: int | None = None


def set_seed(seed: int = SEED) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(preference: str | None = None) -> str:
    import torch

    if preference:
        return preference
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class MethodSpec:
    """One row in the experiment matrix."""

    name: str
    bits: float  # use 16.0 for FP16 baseline
    backend: str  # FP16, GPTQ, AWQ


METHODS: tuple[MethodSpec, ...] = (
    MethodSpec("fp16", 16.0, "FP16"),
    MethodSpec("dynamic_int8_fallback", 8.0, "TORCH_DYNAMIC"),
    MethodSpec("gptq_4bit", 4.0, "GPTQ"),
    MethodSpec("gptq_3bit", 3.0, "GPTQ"),
    MethodSpec("awq_4bit", 4.0, "AWQ"),
)
