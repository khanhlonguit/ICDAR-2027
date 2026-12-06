"""Shared bookkeeping for evaluation runs: config/environment record, resumable jsonl, bootstrap CIs."""

import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch
import transformers


def environment():
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def write_config(run_dir, config, locked_keys):
    """Save config.json; refuse to resume a run whose result-affecting settings changed."""
    path = Path(run_dir) / "config.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        diff = {k: (old.get(k), config.get(k)) for k in locked_keys if old.get(k) != config.get(k)}
        if diff:
            sys.exit(f"{run_dir} exists with different settings {diff}; use a new --run-name")
    path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")


def load_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def mean_ci(values, n_boot=1000, seed=0, scale=100.0):
    """Mean and bootstrap 95% CI, scaled to percent by default."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    boots = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(axis=1)
    return float(scale * v.mean()), [float(scale * np.percentile(boots, 2.5)), float(scale * np.percentile(boots, 97.5))]


def efficiency(records):
    n = len(records)
    return {
        "mean_latency_s": sum(r["latency_s"] for r in records) / n,
        "mean_input_tokens": sum(r["n_input_tokens"] for r in records) / n,
        "mean_image_tokens": sum(r["n_image_tokens"] for r in records) / n,
        "mean_output_tokens": sum(r["n_output_tokens"] for r in records) / n,
        "pct_hit_max_tokens": 100 * sum(r["hit_max_tokens"] for r in records) / n,
    }
