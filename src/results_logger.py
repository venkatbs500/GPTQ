"""Append structured experiment rows to results/results.csv."""

from __future__ import annotations

import csv
import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import config

logger = logging.getLogger(__name__)

# Primary schema for the final report (plus timestamp for audit).
CSV_FIELDS = [
    "timestamp_utc",
    "model_name",
    "method",
    "perplexity",
    "tokens_per_sec",
    "memory_usage",
    "status",
    "error_message",
]

VALID_STATUS = frozenset({"success", "skipped", "failed"})


@dataclass
class ResultRow:
    timestamp_utc: str
    model_name: str
    method: str
    perplexity: float | None
    tokens_per_sec: float | None
    memory_usage: float | None
    status: str
    error_message: str


def _git_commit() -> str:
    import subprocess

    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(config.PROJECT_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out[:12]
    except Exception:
        return "unknown"


def ensure_csv_header(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    needs_header = True
    if path.exists() and path.stat().st_size > 0:
        with path.open("r", encoding="utf-8", newline="") as f:
            first = f.readline().strip()
        expected = ",".join(CSV_FIELDS)
        if first == expected:
            needs_header = False
        else:
            bak = path.with_suffix(".csv.bak")
            try:
                path.replace(bak)
                logger.warning("Existing results.csv used legacy schema; moved to %s", bak.name)
            except OSError:
                logger.warning("Could not rotate legacy results.csv; appending may misalign columns.")

    if needs_header:
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()


def _fmt_csv_value(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and (val != val):  # NaN
        return ""
    return str(val)


def log_result(row: ResultRow) -> None:
    if row.status not in VALID_STATUS:
        raise ValueError(f"Invalid status {row.status!r}; expected one of {sorted(VALID_STATUS)}")

    ensure_csv_header(config.RESULTS_CSV)
    d = asdict(row)
    with config.RESULTS_CSV.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writerow({k: _fmt_csv_value(d[k]) for k in CSV_FIELDS})
    logger.info("Logged result: %s", json.dumps(d, default=str))


def build_row(
    *,
    model_name: str,
    method: str,
    perplexity: float | None,
    tokens_per_sec: float | None,
    memory_usage: float | None,
    status: str,
    error_message: str = "",
) -> ResultRow:
    return ResultRow(
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        model_name=model_name,
        method=method,
        perplexity=perplexity,
        tokens_per_sec=tokens_per_sec,
        memory_usage=memory_usage,
        status=status,
        error_message=error_message or "",
    )
