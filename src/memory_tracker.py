"""Peak memory during inference: GPU allocator stats when available, else CPU RSS delta."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import psutil
import torch

logger = logging.getLogger(__name__)


@dataclass
class MemorySnapshot:
    # Preferred scalar for CSV: CUDA peak allocated (MB) if CUDA, else RSS delta (MB).
    memory_usage_mb: float | None
    source: str  # 'cuda_peak_allocated' | 'cpu_rss_delta'
    peak_cuda_mb: float | None
    rss_before_mb: float
    rss_after_mb: float
    rss_delta_mb: float


def reset_cuda_peak_stats() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()


def read_cuda_peak_mb() -> float | None:
    if not torch.cuda.is_available():
        return None
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / (1024**2)


def current_process_rss_mb() -> float:
    proc = psutil.Process()
    return proc.memory_info().rss / (1024**2)


def measure_inference_memory_mb(run_fn) -> MemorySnapshot:
    """
    Run ``run_fn`` (typically a short generate) and capture peak GPU memory if available,
    otherwise approximate CPU pressure using host RSS delta during the probe.
    """
    reset_cuda_peak_stats()
    rss_before = current_process_rss_mb()
    logger.info(
        "Memory probe: baseline RSS=%.1f MB | CUDA=%s",
        rss_before,
        "available" if torch.cuda.is_available() else "not in use",
    )

    run_fn()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    rss_after = current_process_rss_mb()
    peak_cuda = read_cuda_peak_mb()
    delta = rss_after - rss_before

    if peak_cuda is not None:
        usage: float | None = peak_cuda
        source = "cuda_peak_allocated"
        logger.info(
            "Memory probe: GPU peak allocated=%.2f MB | RSS after=%.1f MB (Δ=%.1f MB)",
            peak_cuda,
            rss_after,
            delta,
        )
    else:
        usage = max(delta, 0.0)
        source = "cpu_rss_delta"
        logger.info(
            "Memory probe (CPU path): RSS before=%.1f MB after=%.1f MB | Δ=%.1f MB (recorded as memory_usage)",
            rss_before,
            rss_after,
            delta,
        )

    return MemorySnapshot(
        memory_usage_mb=usage,
        source=source,
        peak_cuda_mb=peak_cuda,
        rss_before_mb=rss_before,
        rss_after_mb=rss_after,
        rss_delta_mb=delta,
    )
