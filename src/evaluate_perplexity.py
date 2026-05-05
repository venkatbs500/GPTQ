"""
Sliding-window perplexity on WikiText-2 (validation), following the causal LM recipe
from Hugging Face model cards (stride < context to reduce boundary artifacts).
"""

from __future__ import annotations

import logging
import math
import torch
from datasets import Dataset
from torch.utils.data import DataLoader
from transformers import PreTrainedModel, PreTrainedTokenizerBase

logger = logging.getLogger(__name__)


def _subset_dataset(dataset: Dataset, max_samples: int | None) -> Dataset:
    """Use only the first N non-empty rows when max_samples is set (faster runs)."""
    if max_samples is None:
        return dataset
    if max_samples <= 0:
        return dataset
    indices: list[int] = []
    for i in range(len(dataset)):
        if (dataset[i].get("text") or "").strip():
            indices.append(i)
        if len(indices) >= max_samples:
            break
    if not indices:
        n = min(len(dataset), max(1, max_samples))
        return dataset.select(range(n))
    return dataset.select(indices)


def _concat_validation_ids(tokenizer: PreTrainedTokenizerBase, dataset: Dataset) -> torch.Tensor:
    """Concatenate non-empty validation lines and tokenize into one long sequence (1, total_len)."""
    buffer: list[str] = []
    for row in dataset:
        line = (row.get("text") or "").strip()
        if line:
            buffer.append(line)
    long_text = "\n\n".join(buffer)
    enc = tokenizer(long_text, return_tensors="pt", add_special_tokens=False)
    return enc["input_ids"]


@torch.inference_mode()
def perplexity_wikitext_sliding(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    dataset: Dataset,
    max_length: int,
    stride: int,
    device: str,
    max_eval_tokens: int | None = None,
    max_samples: int | None = None,
    progress_every_windows: int = 4,
) -> float:
    """
    Compute perplexity on concatenated validation text using sliding windows.

    max_samples:
        If set, only the first N non-empty validation examples are concatenated
        (reduces tokenization and evaluation cost on large splits).

    max_eval_tokens:
        If set, only the first N tokens of the encoded stream are used (cheap smoke tests).
    """
    model.eval()
    ds = _subset_dataset(dataset, max_samples)
    if max_samples is not None:
        print(f"  [ppl] Using subset: up to {max_samples} non-empty validation lines (actual used={len(ds)})")
    input_ids = _concat_validation_ids(tokenizer, ds)
    if max_eval_tokens is not None:
        input_ids = input_ids[:, : max_eval_tokens + max_length]

    seq_len = input_ids.size(1)
    if seq_len == 0:
        logger.warning("Perplexity: empty token stream after subsetting.")
        return float("nan")

    if seq_len <= max_length:
        max_length = seq_len
        stride = max(1, seq_len // 2)

    n_windows_est = max(1, (seq_len + stride - 1) // stride)
    print(
        f"  [ppl] seq_len={seq_len} max_length={max_length} stride={stride} "
        f"(~{n_windows_est} windows); device={device}"
    )

    nll_sum = 0.0
    n_tokens = 0
    prev_end_loc = 0
    window_idx = 0
    for begin_loc in range(0, seq_len, stride):
        end_loc = min(begin_loc + max_length, seq_len)
        trg_len = end_loc - prev_end_loc
        if trg_len <= 0:
            break
        chunk = input_ids[:, begin_loc:end_loc].to(device)
        target_ids = chunk.clone()
        target_ids[:, :-trg_len] = -100
        outputs = model(chunk, labels=target_ids)
        neg_log_likelihood = outputs.loss * trg_len
        nll_sum += float(neg_log_likelihood.item())
        n_tokens += trg_len
        prev_end_loc = end_loc
        window_idx += 1
        if window_idx == 1 or window_idx % progress_every_windows == 0 or end_loc == seq_len:
            done_pct = 100.0 * end_loc / seq_len
            print(
                f"  [ppl] window {window_idx}: begin={begin_loc} end={end_loc} "
                f"({done_pct:.1f}% of tokens) running nll_sum={nll_sum:.2f}",
            )
        if end_loc == seq_len:
            break

    if n_tokens == 0:
        return float("nan")
    ppl = math.exp(nll_sum / n_tokens)
    print(f"  [ppl] done: n_tokens={n_tokens} perplexity={ppl:.4f}")
    logger.info("Perplexity=%.4f (n_tokens=%d, max_length=%d, stride=%d)", ppl, n_tokens, max_length, stride)
    return ppl


def perplexity_dataloader_approx(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    dataset: Dataset,
    max_length: int,
    batch_size: int,
    device: str,
    max_batches: int | None = None,
) -> float:
    """
    Faster approximate perplexity: pack fixed-length windows without overlap.
    Useful for debugging; primary metric uses sliding windows.
    """
    model.eval()
    encodings: list[list[int]] = []
    for row in dataset:
        t = (row.get("text") or "").strip()
        if not t:
            continue
        ids = tokenizer(t, add_special_tokens=False)["input_ids"]
        for i in range(0, len(ids), max_length):
            chunk = ids[i : i + max_length]
            if len(chunk) == max_length:
                encodings.append(chunk)
    if not encodings:
        return float("nan")

    dl = DataLoader(encodings, batch_size=batch_size, shuffle=False)
    nll_sum = 0.0
    n_tokens = 0
    for b_idx, batch in enumerate(dl):
        if max_batches is not None and b_idx >= max_batches:
            break
        input_ids = torch.tensor(batch, dtype=torch.long, device=device)
        outputs = model(input_ids, labels=input_ids)
        bs, seqlen = input_ids.shape
        nll_sum += float(outputs.loss.item()) * bs * seqlen
        n_tokens += bs * seqlen
    return math.exp(nll_sum / n_tokens)
