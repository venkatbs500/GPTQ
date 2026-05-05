#!/usr/bin/env python3
"""
End-to-end experiment driver: FP16 baseline, optional GPTQ (3/4-bit) + AWQ on CUDA,
and ``dynamic_int8_fallback`` (CPU PyTorch quantize_dynamic) when CUDA is unavailable.

Failures / missing backends are logged to ``results.csv`` with ``status=failed`` or
``status=skipped`` and a truthful ``error_message`` — metrics are never fabricated.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import logging
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config
from src.results_logger import build_row, log_result


def _setup_logging(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "experiment.log"
    fmt = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    try:
        handlers.append(logging.FileHandler(log_path, encoding="utf-8"))
    except OSError:
        pass
    logging.basicConfig(level=logging.INFO, format=fmt, handlers=handlers)
    logging.info("Logging to %s", log_path)


def _status_banner(title: str) -> None:
    line = "=" * 72
    print(f"\n{line}\n{title}\n{line}")


MAC_DYNAMIC_INT8_SKIP_MSG = (
    "Skipped dynamic INT8: PyTorch quantization backend not supported on macOS Apple Silicon"
)


def _is_no_qengine_dynamic_skip(exc: BaseException) -> bool:
    """Detect PyTorch CPU dynamic-quant failures without a working QEngine (common on Apple Silicon)."""
    compact = str(exc).lower().replace(" ", "")
    if "noqengine" in compact:
        return True
    text = str(exc).lower()
    if "quantized::linear_prepack" in text:
        return True
    if "linear_prepack" in text and "engine" in text:
        return True
    if "didn't find engine" in text:
        return True
    return False


def _clean_float(x: float | None) -> float | None:
    if x is None:
        return None
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    return x


def _artifact_subdir(model_id: str, name: str) -> Path:
    safe = model_id.replace("/", "_")
    return config.ARTIFACTS_DIR / safe / name


def _collect_calib_lines(train_ds, max_lines: int) -> list[str]:
    out: list[str] = []
    for row in train_ds:
        t = (row.get("text") or "").strip()
        if len(t) > 20:
            out.append(t)
        if len(out) >= max_lines:
            break
    return out


def _primary_device(model) -> str:
    return str(next(model.parameters()).device)


def _print_summary_from_csv() -> None:
    path = config.RESULTS_CSV
    if not path.exists() or path.stat().st_size == 0:
        print("(No results.csv to summarize.)")
        return
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        print("(results.csv has header only.)")
        return
    cols = ["model_name", "method", "perplexity", "tokens_per_sec", "memory_usage", "status", "error_message"]
    widths = {c: max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in cols}
    header = " | ".join(c.ljust(widths[c]) for c in cols)
    sep = "-+-".join("-" * widths[c] for c in cols)
    print("\nSummary (latest rows in results/results.csv)")
    print(header)
    print(sep)
    for r in rows[-20:]:
        print(" | ".join(str(r.get(c, "")).ljust(widths[c]) for c in cols))
    if len(rows) > 20:
        print(f"... ({len(rows) - 20} older rows omitted from display)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full quantization study matrix.")
    parser.add_argument(
        "--models",
        type=str,
        default=",".join(config.DEFAULT_MODEL_IDS),
        help="Comma-separated HF model ids (default: opt-125m).",
    )
    parser.add_argument(
        "--include-large-model",
        action="store_true",
        help=f"Also run {config.OPTIONAL_LARGE_MODEL} if listed in --models or appended.",
    )
    parser.add_argument("--device-map", type=str, default="auto", help="HF device_map (default: auto).")
    parser.add_argument("--no-reuse-artifacts", action="store_true", help="Force re-quantization.")
    parser.add_argument("--skip-gptq", action="store_true")
    parser.add_argument("--skip-awq", action="store_true")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Smaller PPL token cap for dry-runs (does not relax CUDA requirement for PTQ).",
    )
    parser.add_argument(
        "--ppl-max-samples",
        type=int,
        default=config.PPL_MAX_SAMPLES_DEFAULT,
        help="Max non-empty WikiText-2 validation lines for PPL (default from config/env). Use -1 for full split.",
    )
    parser.add_argument("--plots-only", action="store_true", help="Regenerate plots/tables from CSV.")
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Do not run results/plots.py (useful when the shell script runs plotting separately).",
    )
    args = parser.parse_args()

    if args.plots_only:
        subprocess.check_call([sys.executable, str(config.PROJECT_ROOT / "results" / "plots.py")])
        return 0

    torch = importlib.import_module("torch")
    setattr(sys.modules[__name__], "torch", torch)
    from datasets import load_dataset

    from src.benchmark import benchmark_generate_tokens_per_sec
    from src.evaluate_perplexity import perplexity_wikitext_sliding
    from src.load_model import (
        load_awq_causal_lm,
        load_fp16_causal_lm,
        load_gptq_causal_lm,
        load_tokenizer,
    )
    from src.memory_tracker import measure_inference_memory_mb
    from src.quantization_exceptions import QuantizationUnavailable
    from src.quantize_awq import quantize_save_awq
    from src.quantize_dynamic import load_dynamic_int8_model, prepare_dynamic_int8_artifact
    from src.quantize_gptq import quantize_save_gptq

    _setup_logging(config.PROJECT_ROOT / "logs")
    config.set_seed(config.SEED)

    if args.quick:
        config.PPL_MAX_EVAL_TOKENS = 16_384
        os.environ["GPTQ_STUDY_CALIB_SAMPLES"] = os.environ.get("GPTQ_STUDY_CALIB_SAMPLES", "64")

    ppl_max_samples: int | None = None if args.ppl_max_samples < 0 else args.ppl_max_samples

    model_ids = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.include_large_model and config.OPTIONAL_LARGE_MODEL not in model_ids:
        model_ids.append(config.OPTIONAL_LARGE_MODEL)

    _status_banner("STEP 1/5 — Load WikiText-2 (wikitext-2-raw-v1)")
    train_ds = load_dataset(config.DATASET_NAME, config.DATASET_CONFIG, split=config.TRAIN_SPLIT)
    val_ds = load_dataset(config.DATASET_NAME, config.DATASET_CONFIG, split=config.VAL_SPLIT)
    calib_texts = _collect_calib_lines(train_ds, max_lines=10_000)
    print(f"Calibration lines collected: {len(calib_texts)}")
    print(f"Validation split rows: {len(val_ds)}")

    device_map: str | dict | None = args.device_map
    if device_map == "cpu":
        device_map = "cpu"

    cuda_ok = torch.cuda.is_available()
    if not cuda_ok:
        print(
            "\nNOTE: CUDA not detected (typical on macOS Apple Silicon). "
            "FP16 runs on CPU/MPS; a CPU dynamic INT8 fallback will run; "
            "GPTQ/AWQ rows will be logged as skipped (install requirements-gpu.txt on NVIDIA+CUDA for real PTQ).\n"
        )

    reuse = not args.no_reuse_artifacts

    def _inference_memory_probe(model, tokenizer, device: str):
        prompt = config.BENCHMARK_PROMPT[:256]

        def _run() -> None:
            inputs = tokenizer(prompt, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            model.generate(
                **inputs,
                max_new_tokens=48,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()

        snap = measure_inference_memory_mb(_run)
        return snap.memory_usage_mb

    def _eval_suite(
        *,
        method: str,
        model,
        tokenizer,
        val_ds,
        device: str,
        model_name: str,
    ) -> None:
        print(f"\n  Evaluating method={method!r} on device={device} ...")
        ppl = perplexity_wikitext_sliding(
            model,
            tokenizer,
            val_ds,
            max_length=config.PPL_MAX_LENGTH,
            stride=config.PPL_STRIDE,
            device=device,
            max_eval_tokens=config.PPL_MAX_EVAL_TOKENS,
            max_samples=ppl_max_samples,
        )
        tok = benchmark_generate_tokens_per_sec(
            model,
            tokenizer,
            device=device,
        )
        mem = _inference_memory_probe(model, tokenizer, device)
        log_result(
            build_row(
                model_name=model_name,
                method=method,
                perplexity=_clean_float(ppl),
                tokens_per_sec=_clean_float(tok),
                memory_usage=_clean_float(mem),
                status="success",
                error_message="",
            )
        )
        print(f"  -> Logged: method={method} status=success")

    def run_fp16_baseline(model_id: str) -> None:
        _status_banner("STEP 2/5 — FP16 baseline (required)")
        print("Running FP16 baseline...")
        try:
            tokenizer = load_tokenizer(model_id)
            model = load_fp16_causal_lm(model_id, device_map=device_map)
            device = _primary_device(model)
            _eval_suite(
                method="fp16",
                model=model,
                tokenizer=tokenizer,
                val_ds=val_ds,
                device=device,
                model_name=model_id,
            )
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print("FP16 baseline finished successfully.")
        except Exception as exc:  # noqa: BLE001
            logging.exception("FP16 baseline failed")
            print(f"\nERROR: FP16 baseline failed: {exc}\n")
            log_result(
                build_row(
                    model_name=model_id,
                    method="fp16",
                    perplexity=None,
                    tokens_per_sec=None,
                    memory_usage=None,
                    status="failed",
                    error_message=str(exc),
                )
            )
            raise

    def run_dynamic_int8_fallback(model_id: str) -> None:
        _status_banner("STEP 2b/5 — Dynamic INT8 fallback (CPU baseline, not GPTQ)")
        print(
            "Running dynamic_int8_fallback: PyTorch quantize_dynamic on CPU for nn.Linear "
            "(honest Mac/CPU baseline — not GPTQ / not AWQ)."
        )
        out_dir = _artifact_subdir(model_id, "dynamic_int8_fallback")
        try:
            tokenizer = load_tokenizer(model_id)
            prepare_dynamic_int8_artifact(model_id, tokenizer, out_dir, reuse=reuse)
            model = load_dynamic_int8_model(out_dir)
            device = "cpu"
            _eval_suite(
                method="dynamic_int8_fallback",
                model=model,
                tokenizer=tokenizer,
                val_ds=val_ds,
                device=device,
                model_name=model_id,
            )
            del model
            print("dynamic_int8_fallback finished successfully.")
        except Exception as exc:  # noqa: BLE001
            if _is_no_qengine_dynamic_skip(exc):
                logging.info("dynamic_int8_fallback skipped (NoQEngine / backend): %s", exc)
                print(f"\n{MAC_DYNAMIC_INT8_SKIP_MSG}\n")
                log_result(
                    build_row(
                        model_name=model_id,
                        method="dynamic_int8_fallback",
                        perplexity=None,
                        tokens_per_sec=None,
                        memory_usage=None,
                        status="skipped",
                        error_message=MAC_DYNAMIC_INT8_SKIP_MSG,
                    )
                )
            else:
                logging.exception("dynamic_int8_fallback failed")
                print(f"\nERROR: dynamic_int8_fallback failed: {exc}\n")
                log_result(
                    build_row(
                        model_name=model_id,
                        method="dynamic_int8_fallback",
                        perplexity=None,
                        tokens_per_sec=None,
                        memory_usage=None,
                        status="failed",
                        error_message=str(exc),
                    )
                )

    def run_gptq_step(model_id: str, bits: int) -> None:
        method = f"gptq_{bits}bit"
        label = f"GPTQ {bits}-bit"
        print(f"Running {label}...")
        out_dir = _artifact_subdir(model_id, f"gptq_{bits}bit")
        tokenizer = load_tokenizer(model_id)
        try:
            marker = out_dir / "quantization_complete.json"
            if not reuse or not marker.exists():
                quantize_save_gptq(
                    model_id,
                    bits,
                    tokenizer,
                    calib_texts,
                    out_dir,
                    device_map=device_map,
                )
                marker.write_text(
                    json.dumps({"backend": "GPTQ", "bits": bits, "model_id": model_id}) + "\n",
                    encoding="utf-8",
                )
            model = load_gptq_causal_lm(out_dir, device_map=device_map)
            device = _primary_device(model)
            _eval_suite(
                method=method,
                model=model,
                tokenizer=tokenizer,
                val_ds=val_ds,
                device=device,
                model_name=model_id,
            )
            del model
            print(f"{label} finished successfully.")
        except QuantizationUnavailable as exc:
            logging.info("%s skipped: %s", label, exc)
            print(f"Skipping {label}: {exc}")
            log_result(
                build_row(
                    model_name=model_id,
                    method=method,
                    perplexity=None,
                    tokens_per_sec=None,
                    memory_usage=None,
                    status="skipped",
                    error_message=str(exc),
                )
            )
        except Exception as exc:  # noqa: BLE001
            logging.exception("%s failed", label)
            print(f"Skipping {label} due to error: {exc}")
            log_result(
                build_row(
                    model_name=model_id,
                    method=method,
                    perplexity=None,
                    tokens_per_sec=None,
                    memory_usage=None,
                    status="failed",
                    error_message=str(exc),
                )
            )
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def run_awq_step(model_id: str) -> None:
        method = "awq_4bit"
        print("Running AWQ 4-bit...")
        out_dir = _artifact_subdir(model_id, "awq_4bit")
        tokenizer = load_tokenizer(model_id)
        try:
            marker = out_dir / "quantization_complete.json"
            if not reuse or not marker.exists():
                quantize_save_awq(
                    model_id,
                    tokenizer,
                    calib_texts,
                    out_dir,
                    w_bit=4,
                    device_map=device_map,
                )
                marker.write_text(
                    json.dumps({"backend": "AWQ", "w_bit": 4, "model_id": model_id}) + "\n",
                    encoding="utf-8",
                )
            model = load_awq_causal_lm(out_dir, device_map=device_map)
            device = _primary_device(model)
            _eval_suite(
                method=method,
                model=model,
                tokenizer=tokenizer,
                val_ds=val_ds,
                device=device,
                model_name=model_id,
            )
            del model
            print("AWQ 4-bit finished successfully.")
        except QuantizationUnavailable as exc:
            logging.info("AWQ skipped: %s", exc)
            print(f"Skipping AWQ: {exc}")
            log_result(
                build_row(
                    model_name=model_id,
                    method=method,
                    perplexity=None,
                    tokens_per_sec=None,
                    memory_usage=None,
                    status="skipped",
                    error_message=str(exc),
                )
            )
        except Exception as exc:  # noqa: BLE001
            logging.exception("AWQ failed")
            print(f"Skipping AWQ due to error: {exc}")
            log_result(
                build_row(
                    model_name=model_id,
                    method=method,
                    perplexity=None,
                    tokens_per_sec=None,
                    memory_usage=None,
                    status="failed",
                    error_message=str(exc),
                )
            )
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    for model_id in model_ids:
        print(f"\n>>> MODEL: {model_id}\n")
        run_fp16_baseline(model_id)

        if not cuda_ok:
            run_dynamic_int8_fallback(model_id)

        _status_banner("STEP 3/5 — GPTQ quantization + evaluation")
        if args.skip_gptq or not cuda_ok:
            reason = (
                "CUDA unavailable on this host (GPTQ requires NVIDIA CUDA + auto-gptq; see requirements-gpu.txt)."
                if not cuda_ok
                else "Skipped via --skip-gptq."
            )
            for bits in (4, 3):
                method = f"gptq_{bits}bit"
                print(f"Skipping {method} ({reason})")
                log_result(
                    build_row(
                        model_name=model_id,
                        method=method,
                        perplexity=None,
                        tokens_per_sec=None,
                        memory_usage=None,
                        status="skipped",
                        error_message=reason,
                    )
                )
        else:
            run_gptq_step(model_id, 4)
            run_gptq_step(model_id, 3)

        _status_banner("STEP 4/5 — AWQ quantization + evaluation")
        if args.skip_awq or not cuda_ok:
            reason = (
                "CUDA unavailable on this host (AWQ requires NVIDIA CUDA + autoawq; see requirements-gpu.txt)."
                if not cuda_ok
                else "Skipped via --skip-awq."
            )
            print(f"Skipping awq_4bit ({reason})")
            log_result(
                build_row(
                    model_name=model_id,
                    method="awq_4bit",
                    perplexity=None,
                    tokens_per_sec=None,
                    memory_usage=None,
                    status="skipped",
                    error_message=reason,
                )
            )
        else:
            run_awq_step(model_id)

    if not args.skip_plots:
        _status_banner("STEP 5/5 — Plotting (results/plots.py)")
        try:
            subprocess.check_call([sys.executable, str(config.PROJECT_ROOT / "results" / "plots.py")])
        except Exception as exc:  # noqa: BLE001
            logging.warning("Plot generation failed: %s", exc)
            print(f"WARNING: Plot generation failed: {exc}")

    _print_summary_from_csv()
    print("\nExperiment complete\n")
    logging.info("All steps finished. CSV: %s", config.RESULTS_CSV)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
