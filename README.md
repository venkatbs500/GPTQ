# GPTQ Quantization Study

A research-grade, reproducible study of **post-training quantization (PTQ)** for causal language models, comparing **FP16**, optional **GPTQ** (3- and 4-bit) and **AWQ** (4-bit) on CUDA, plus a **CPU dynamic INT8** fallback (`dynamic_int8_fallback` — PyTorch `quantize_dynamic`, *not* GPTQ) on **WikiText-2 (raw v1)**. The codebase is structured like a collaborative open-science project (clear module boundaries, logging, CSV schema, plotting, and a camera-ready-style report), while **implementation and primary authorship are consolidated** for a master’s capstone.

> **Primary contributor / maintainer:** Rithik Reddy Varla  
> External contributions are welcome via issues and pull requests; the canonical experiment contract is defined by `experiments/run_all.py` and `src/config.py`.

## Hardware and platform expectations

- **macOS Apple Silicon (no NVIDIA CUDA):** Use `requirements.txt` only. The pipeline runs **FP16** (CPU or MPS via `--device-map auto` by default), then **`dynamic_int8_fallback`** on **CPU** (honest linear INT8 baseline — **not** GPTQ), and logs **GPTQ** / **AWQ** as **`skipped`** with a clear `error_message`. **No GPTQ/AWQ numbers are fabricated.**
- **NVIDIA + CUDA (Linux or Windows):** Install a CUDA PyTorch build, then `requirements.txt` **and** `requirements-gpu.txt` to enable real GPTQ and AWQ runs.
- **Python version:** PyTorch and Hugging Face wheels often **lag new Python releases**. If you are on **Python 3.14** and `pip install torch` fails, use **Python 3.11 or 3.12** for the project venv (recommended for reproducibility).

## macOS Limitations

On **macOS Apple Silicon** (and typical Mac laptops):

1. **There is no NVIDIA CUDA.** GPTQ (via `auto-gptq`) and AWQ (via `autoawq`) are built around **CUDA** toolchains and kernels. The experiment driver therefore logs **`gptq_*`** and **`awq_4bit`** rows as **`skipped`** with an explanatory `error_message`. **This is expected behavior, not a broken install**, as long as `requirements.txt` installed cleanly.

2. **Optional CPU dynamic INT8** (`dynamic_int8_fallback`) uses PyTorch’s quantized linear ops. On many Mac builds, the backend raises **`NoQEngine`** / missing engine for `quantized::linear_prepack`. The driver then logs **`skipped`** with:  
   `Skipped dynamic INT8: PyTorch quantization backend not supported on macOS Apple Silicon`.  
   Again, **this is an environment limitation**, not fabricated GPTQ data.

3. **What you can report locally:** a fully evaluated **FP16** baseline (perplexity, tokens/sec, memory probe on MPS or CPU). Plots include **only `status=success` rows**, so bar charts may show **FP16 alone** until you run on CUDA hardware.

4. **Academic honesty:** compare Mac FP16 numbers to published GPTQ/AWQ results only qualitatively or rerun this repo on **Linux + NVIDIA GPU** with `requirements-gpu.txt` for like-for-like PTQ metrics.

## Environment setup

### 1. Create a virtual environment

```bash
cd gptq-quantization-study
python3.12 -m venv .venv   # prefer 3.11 or 3.12 if 3.14 has no torch wheels
source .venv/bin/activate  # Windows: .venv\Scripts\activate
```

### 2. Install PyTorch for your platform

Pick the official command for your OS: [https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/)

**Apple Silicon (MPS) example:**

```bash
pip install torch torchvision torchaudio
```

**Linux + NVIDIA CUDA example** (adjust CUDA index URL as needed):

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

### 3. Install project requirements (always)

```bash
pip install -r requirements.txt
```

This file **does not** pull `auto-gptq` / `autoawq` (they break or are unavailable on many Mac setups).

### 4. Optional: GPU quantization extras (CUDA only)

On a machine with a working **CUDA** PyTorch install:

```bash
pip install -r requirements-gpu.txt
```

See comments inside `requirements-gpu.txt` for scope and limitations.

## Step-by-step commands (recommended)

From the repository root, with the virtual environment activated:

```bash
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
```

**Step 0 — Optional: force CPU for sanity check only**

```bash
export SANITY_DEVICE_MAP=cpu   # optional; default is auto
export SANITY_MODEL=facebook/opt-125m
```

**Step 1 — Full pipeline (sanity → experiments → plots → terminal summary)**

```bash
bash scripts/run_all.sh
```

With flags (forwarded to `experiments/run_all.py`):

```bash
bash scripts/run_all.sh --quick --ppl-max-samples 200
```

**Step 2 — Or run pieces manually**

```bash
# A. Environment + model + dataset smoke test
python src/sanity_check.py --model facebook/opt-125m --device-map auto

# B. Experiments only (includes plotting unless you pass --skip-plots)
python experiments/run_all.py

# C. Experiments without plotting (matches what the shell script uses internally)
python experiments/run_all.py --skip-plots

# D. Plots / LaTeX table from existing CSV
python results/plots.py

# E. Plots-only shortcut
python experiments/run_all.py --plots-only
```

### Useful CLI flags (`experiments/run_all.py`)

| Flag | Purpose |
|------|---------|
| `--ppl-max-samples N` | Use at most `N` non-empty WikiText-2 validation lines for perplexity (default `500`; `-1` = full split). |
| `--include-large-model` | Appends `facebook/opt-1.3b` when VRAM allows. |
| `--quick` | Smaller PPL token cap + fewer default calibration samples. |
| `--no-reuse-artifacts` | Force re-quantization even if `artifacts/...` exists. |
| `--skip-gptq` / `--skip-awq` | Ablate backends (CSV rows marked `skipped`). |
| `--device-map cpu` | Forces CPU placement (debug / no GPU). |
| `--skip-plots` | Skip `results/plots.py` (the shell script runs plotting separately). |
| `--plots-only` | Regenerate figures / LaTeX table from the existing CSV. |

## `results/results.csv` schema

Each run appends one row per `(model_name, method)` with:

| Column | Description |
|--------|-------------|
| `timestamp_utc` | ISO UTC timestamp (audit). |
| `model_name` | Hugging Face model id (e.g. `facebook/opt-125m`). |
| `method` | `fp16`, `dynamic_int8_fallback` (CPU PyTorch baseline, **not** GPTQ), `gptq_4bit`, `gptq_3bit`, `awq_4bit`. |
| `perplexity` | Validation sliding-window PPL (empty if not measured). |
| `tokens_per_sec` | Mean over timed `generate` iterations (empty if not measured). |
| `memory_usage` | MB: CUDA peak allocated if CUDA is used, else RSS **delta** during probe. |
| `status` | `success`, `skipped`, or `failed`. |
| `error_message` | Empty on success; otherwise the reason or exception text. |

If an older CSV with a different header is present, it is rotated to `results.csv.bak` on the next write.

## Expected output files

| Path | Description |
|------|-------------|
| `results/results.csv` | All experiment rows (including failures/skips). |
| `logs/experiment.log` | Timestamped log from the driver. |
| `artifacts/<model>/dynamic_int8_fallback/` | Metadata + tokenizer for the CPU dynamic INT8 path (model rebuilt on load). |
| `artifacts/<model>/gptq_4bit/`, `gptq_3bit/`, `awq_4bit/` | Quantized checkpoints when CUDA PTQ succeeds. |
| `report/figures/perplexity_by_method.pdf` | Perplexity bars (**success** rows only; finite metrics). |
| `report/figures/throughput_by_method.pdf` | Throughput bars (**success** rows only). |
| `report/figures/tradeoff_ppl_vs_throughput.pdf` | Scatter (**success** rows with finite PPL and tok/s). |
| `report/tables/generated_metrics.tex` | Auto-generated LaTeX table (`booktabs`). |

## Common errors and fixes (especially CUDA)

| Symptom | Likely cause | What to do |
|--------|----------------|------------|
| `torch.cuda.is_available()` is `False` | Normal on **Mac Apple Silicon** (MPS ≠ CUDA). | **Expected:** FP16 runs; `dynamic_int8_fallback` may be **skipped** (`NoQEngine`); GPTQ/AWQ are **skipped**. For real GPTQ/AWQ, use **Linux + NVIDIA** and `requirements-gpu.txt`. |
| `CUDA out of memory` during GPTQ/AWQ | Model or calibration too large for VRAM. | Use only `facebook/opt-125m`; reduce `GPTQ_STUDY_CALIB_SAMPLES`; close other GPU processes; try `--no-reuse-artifacts` after clearing `artifacts/`. |
| `auto_gptq` / `awq` import or kernel errors | Version mismatch with Torch/CUDA. | Align CUDA toolkit, driver, and pip wheels; create a fresh venv; check AutoGPTQ/AutoAWQ docs for supported Torch versions. |
| FP16 baseline fails | Network, disk, or incompatible `device_map`. | Run `python src/sanity_check.py --device-map cpu` to isolate; fix HF cache permissions; ensure enough RAM. **The driver stops** after logging `failed` for FP16 so you fix the baseline first. |
| `datasets` / Hub timeouts | Offline or slow network. | Export `HF_HUB_ENABLE_HF_TRANSFER=1` or pre-download models; use a stable connection. |
| Empty plots | No rows with `status=success`. | Inspect `error_message` in CSV; fix CUDA/stack; re-run. |

## What the pipeline does

1. **Dataset:** `wikitext` / `wikitext-2-raw-v1` — train lines for calibration, validation for PPL (subset controlled by `--ppl-max-samples`).
2. **Methods:** FP16 (`transformers`); on **non-CUDA** hosts, optional **CPU `dynamic_int8_fallback`** (often **skipped** on macOS); on **CUDA** hosts with `requirements-gpu.txt`, GPTQ (`auto_gptq`) and AWQ (`autoawq`).
3. **Metrics:** perplexity (`src/evaluate_perplexity.py`), tokens/sec (`src/benchmark.py`), memory (`src/memory_tracker.py`).
4. **Plots:** `results/plots.py` writes figures into `report/figures/` using **only successful runs** (finite metrics). When only FP16 succeeds, titles say **“FP16 baseline only”** so bars are not mistaken for a GPTQ/AWQ comparison.

## Reproducibility knobs

- Global seed: `src/config.py:SEED` (default `42`).
- Environment overrides: `GPTQ_STUDY_SEED`, `GPTQ_STUDY_CALIB_SAMPLES`, `GPTQ_STUDY_CALIB_SEQ_LEN`, `GPTQ_STUDY_PPL_MAX_SAMPLES` (default used when building config).

## Compiling the report

```bash
cd report
pdflatex main.tex
pdflatex main.tex
```

If `tables/generated_metrics.tex` is missing, run `python results/plots.py` after experiments.

## Limitations (explicit)

- Throughput and memory numbers are **machine-specific**.
- **No simulated metrics:** failed runs stay `failed` with a real `error_message`; GPTQ/AWQ on Mac are **`skipped`**, not imputed from other methods.
- **Academic framing:** comparing FP16 + dynamic INT8 on a laptop against published GPTQ/AWQ numbers from GPU papers is **not** apples-to-apples; treat Mac runs as a **reproducible local harness** and reserve GPTQ/AWQ claims for CUDA reruns.

## Full GPTQ / AWQ on NVIDIA CUDA or Colab

1. Use a **Linux** runtime with an **NVIDIA GPU** (or a Colab **GPU** runtime with CUDA-visible PyTorch).
2. Install a **CUDA** build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/).
3. Run:
   ```bash
   pip install -r requirements.txt
   pip install -r requirements-gpu.txt
   export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
   bash scripts/run_all.sh
   ```
4. On Colab, clone the repo, upload or `git clone`, then run the same `pip` lines in a GPU notebook cell before `run_all.sh` (or call `python experiments/run_all.py` with `PYTHONPATH` set).

## Submission / repository hygiene

For a **clean hand-in zip** (optional):

- Remove local virtualenvs: `rm -rf .venv venv`
- Remove caches: `find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; find . -name '*.pyc' -delete`
- Remove macOS metadata: `find . -name .DS_Store -delete`
- Keep **`src/`**, **`experiments/`**, **`scripts/`**, **`results/results.csv`**, **`report/`** (including figures you want graded), **`README.md`**, **`requirements.txt`**, **`requirements-gpu.txt`**.

**Do not** commit Hugging Face hub weights; models download on first run to the user’s HF cache (`~/.cache/huggingface` by default).

## Tests

```bash
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
python -m unittest discover -s tests -v
```

These checks validate project layout and CSV headers only (no model download).

## Citation

If you reuse this codebase, cite the quantization papers in `report/main.tex` and acknowledge this repository.
