#!/usr/bin/env bash
# Run the no-recurrence Qwen2.5-VL baseline on all core benchmarks, one after another (one GPU job at a time,
# so latency numbers are not contaminated by concurrent jobs). Resumable: rerun to continue.
#
#   bash scripts/run_baselines.sh                 # full
#   LIMIT=20 RUN=smoke bash scripts/run_baselines.sh
#   BENCHES="infographic_multi vitextvqa" bash scripts/run_baselines.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
RUN=${RUN:-qwen25vl3b_base}
LIMIT_ARG=${LIMIT:+--limit $LIMIT}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} HF_HUB_DISABLE_PROGRESS_BARS=1
mkdir -p logs

BENCHES=${BENCHES:-infographic_single infographic_multi vitextvqa openvivqa}

for bench in $BENCHES; do
    echo "=== $bench ($RUN) ==="
    $PY scripts/eval_openqa.py --bench "$bench" --run-name "$RUN" $LIMIT_ARG 2>&1 | tee -a "logs/${bench}_${RUN}.log"
done
