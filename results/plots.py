#!/usr/bin/env python3
"""Generate comparison plots and LaTeX table snippets from results/results.csv."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402

PREFERRED_METHOD_ORDER = [
    "fp16",
    "dynamic_int8_fallback",
    "gptq_4bit",
    "gptq_3bit",
    "awq_4bit",
]


def _load_df() -> pd.DataFrame:
    csv_path = config.RESULTS_CSV
    if not csv_path.exists() or csv_path.stat().st_size < 10:
        raise FileNotFoundError(f"No results yet at {csv_path}. Run experiments/run_all.py first.")
    return pd.read_csv(csv_path)


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Support legacy CSVs that used model_id / status=OK / separate memory columns."""
    out = df.copy()
    if "model_name" not in out.columns and "model_id" in out.columns:
        out = out.rename(columns={"model_id": "model_name"})
    if "memory_usage" not in out.columns:
        if "peak_cuda_memory_mb" in out.columns:
            out["memory_usage"] = out["peak_cuda_memory_mb"].fillna(out.get("process_rss_mb"))
        elif "process_rss_mb" in out.columns:
            out["memory_usage"] = out["process_rss_mb"]
    if "error_message" not in out.columns and "notes" in out.columns:
        out["error_message"] = out["notes"]
    if "status" in out.columns:
        out["status"] = out["status"].astype(str).str.lower()
        out["status"] = out["status"].replace({"ok": "success"})
    if "method" in out.columns:
        out["method"] = out["method"].astype(str).str.lower()
    return out


def _only_success(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["status"].astype(str).str.lower() == "success"].copy()


def _finite_metric(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Rows with finite numeric values in ``col`` (drops NaN/inf)."""
    out = df.copy()
    out[col] = pd.to_numeric(out[col], errors="coerce")
    return out[np.isfinite(out[col])]


def _order_methods_for_rows(methods: pd.Series | np.ndarray) -> list[str]:
    pres = set(str(m).lower() for m in methods)
    ordered = [m for m in PREFERRED_METHOD_ORDER if m in pres]
    extras = sorted(pres - set(ordered))
    return ordered + extras


def _plot_title_scope(sub: pd.DataFrame) -> str:
    """
    Avoid misleading titles when only FP16 (or one method) has success metrics.
    """
    methods = sorted({str(m).lower() for m in sub["method"].unique()})
    if len(methods) == 1 and methods[0] == "fp16":
        return " — FP16 baseline only (GPTQ/AWQ not run on this host)"
    if len(methods) == 1:
        return f" — single successful method: {methods[0]}"
    return " — successful runs only"


def _methods_complete_for_barplot(sub: pd.DataFrame, metric: str) -> list[str]:
    """Include a method only if every model in ``sub`` has a finite value for ``metric`` (no empty bars)."""
    models = sub["model_name"].unique()
    candidates = _order_methods_for_rows(sub["method"].unique())
    out: list[str] = []
    for m in candidates:
        ok = True
        for mid in models:
            sel = sub[(sub["model_name"] == mid) & (sub["method"] == m)][metric]
            if sel.empty or not np.isfinite(pd.to_numeric(sel.iloc[0], errors="coerce")):
                ok = False
                break
        if ok:
            out.append(m)
    return out


def plot_perplexity_bar(df: pd.DataFrame, out_prefix: Path) -> None:
    sub = _only_success(df)
    sub = _finite_metric(sub, "perplexity")
    if sub.empty:
        print("Skipping perplexity bar chart: no rows with status=success and finite perplexity.")
        return
    methods = _methods_complete_for_barplot(sub, "perplexity")
    if not methods:
        print("Skipping perplexity bar chart: no method has complete finite perplexity across models.")
        return

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    sub = sub[sub["method"].isin(methods)].copy()
    sub["method"] = pd.Categorical(sub["method"], categories=methods, ordered=True)
    sub = sub.sort_values(["model_name", "method"])
    models = sub["model_name"].unique()
    x = np.arange(len(methods))
    width = 0.8 / max(len(models), 1)
    for i, mid in enumerate(models):
        vals: list[float] = []
        for m in methods:
            sel = sub[(sub["model_name"] == mid) & (sub["method"] == m)]["perplexity"]
            vals.append(float(sel.iloc[0]))
        ax.bar(x + (i - (len(models) - 1) / 2) * width, vals, width=width, label=str(mid).split("/")[-1])
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=20, ha="right")
    scope = _plot_title_scope(sub)
    ax.set_ylabel("Validation perplexity (lower is better)")
    ax.set_title(f"WikiText-2 (raw v1) — validation perplexity{scope}")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_prefix.with_suffix(".pdf"))
    fig.savefig(out_prefix.with_suffix(".png"), dpi=200)
    plt.close(fig)


def plot_throughput_bar(df: pd.DataFrame, out_prefix: Path) -> None:
    sub = _only_success(df)
    sub = _finite_metric(sub, "tokens_per_sec")
    if sub.empty:
        print("Skipping throughput bar chart: no rows with status=success and finite tokens_per_sec.")
        return
    methods = _methods_complete_for_barplot(sub, "tokens_per_sec")
    if not methods:
        print("Skipping throughput bar chart: no method has complete finite throughput across models.")
        return

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    sub = sub[sub["method"].isin(methods)].copy()
    models = sub["model_name"].unique()
    x = np.arange(len(methods))
    width = 0.8 / max(len(models), 1)
    for i, mid in enumerate(models):
        vals: list[float] = []
        for m in methods:
            sel = sub[(sub["model_name"] == mid) & (sub["method"] == m)]["tokens_per_sec"]
            vals.append(float(sel.iloc[0]))
        ax.bar(x + (i - (len(models) - 1) / 2) * width, vals, width=width, label=str(mid).split("/")[-1])
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=20, ha="right")
    scope = _plot_title_scope(sub)
    ax.set_ylabel("Tokens / sec (higher is better)")
    ax.set_title(f"Generation throughput (fixed prompt){scope}")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_prefix.with_suffix(".pdf"))
    fig.savefig(out_prefix.with_suffix(".png"), dpi=200)
    plt.close(fig)


def plot_tradeoff_scatter(df: pd.DataFrame, out_prefix: Path) -> None:
    sub = _only_success(df)
    sub["perplexity"] = pd.to_numeric(sub["perplexity"], errors="coerce")
    sub["tokens_per_sec"] = pd.to_numeric(sub["tokens_per_sec"], errors="coerce")
    sub = sub[np.isfinite(sub["perplexity"]) & np.isfinite(sub["tokens_per_sec"])]
    if sub.empty:
        print("Skipping trade-off scatter: no rows with status=success and finite perplexity and throughput.")
        return

    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    for mid in sub["model_name"].unique():
        part = sub[sub["model_name"] == mid]
        ax.scatter(
            part["perplexity"],
            part["tokens_per_sec"],
            s=120,
            alpha=0.85,
            label=str(mid).split("/")[-1],
        )
        for _, row in part.iterrows():
            ax.annotate(
                str(row["method"]),
                (row["perplexity"], row["tokens_per_sec"]),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=8,
            )
    scope = _plot_title_scope(sub)
    ax.set_xlabel("Perplexity (lower is better)")
    ax.set_ylabel("Throughput (tokens / sec)")
    ax.set_title(f"Accuracy vs throughput{scope}")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_prefix.with_suffix(".pdf"))
    fig.savefig(out_prefix.with_suffix(".png"), dpi=200)
    plt.close(fig)


def write_latex_table(df: pd.DataFrame, out_tex: Path) -> None:
    df = _normalize_columns(df)
    ok = df[df["status"].astype(str).str.lower() == "success"].copy()
    ok["perplexity"] = pd.to_numeric(ok["perplexity"], errors="coerce")
    ok["tokens_per_sec"] = pd.to_numeric(ok["tokens_per_sec"], errors="coerce")
    ok["memory_usage"] = pd.to_numeric(ok["memory_usage"], errors="coerce")

    cap = "End-to-end metrics (machine-dependent; success rows only)."
    if (
        not ok.empty
        and len(ok) == 1
        and str(ok.iloc[0].get("method", "")).lower() == "fp16"
    ):
        cap += r" \textbf{FP16 baseline only} on this host; GPTQ/AWQ skipped (see \texttt{results.csv})."

    lines = [
        r"% Auto-generated by results/plots.py — do not edit by hand.",
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        rf"\caption{{{cap}}}",
        r"\label{tab:auto_metrics}",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Model & Method & PPL & tok/s & Memory (MB) \\",
        r"\midrule",
    ]
    if ok.empty:
        lines.append(r"\multicolumn{5}{c}{\emph{No successful runs yet.}} \\")
    else:
        for _, row in ok.sort_values(["model_name", "method"]).iterrows():
            model = str(row["model_name"]).replace("_", r"\_")
            method = str(row["method"]).replace("_", r"\_")
            ppl = f"{row['perplexity']:.3f}" if pd.notna(row.get("perplexity")) else "---"
            tps = f"{row['tokens_per_sec']:.2f}" if pd.notna(row.get("tokens_per_sec")) else "---"
            mem = f"{row['memory_usage']:.1f}" if pd.notna(row.get("memory_usage")) else "---"
            lines.append(f"{model} & {method} & {ppl} & {tps} & {mem} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        try:
            plt.style.use("ggplot")
        except OSError:
            pass
    df = _normalize_columns(_load_df())

    fig_dir = config.REPORT_FIGURES_DIR
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_perplexity_bar(df, fig_dir / "perplexity_by_method")
    plot_throughput_bar(df, fig_dir / "throughput_by_method")
    plot_tradeoff_scatter(df, fig_dir / "tradeoff_ppl_vs_throughput")

    write_latex_table(df, config.REPORT_TABLES_DIR / "generated_metrics.tex")
    print(f"Wrote figures under {fig_dir} and {config.REPORT_TABLES_DIR / 'generated_metrics.tex'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
