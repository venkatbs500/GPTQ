#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi
# shellcheck source=/dev/null
source .venv/bin/activate

python -m pip install -U pip
python -m pip install -r requirements.txt

export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

echo "=== Phase A: sanity check ==="
python src/sanity_check.py --model "${SANITY_MODEL:-facebook/opt-125m}" --device-map "${SANITY_DEVICE_MAP:-auto}"

echo "=== Phase B: experiments ==="
python experiments/run_all.py --skip-plots "$@"

echo "=== Phase C: plotting ==="
python results/plots.py

echo ""
echo "Experiment complete (CSV summary was printed at the end of Phase B)"
echo ""
