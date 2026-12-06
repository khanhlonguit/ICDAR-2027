"""VMMU scoring, mirroring the official repo (github.com/vytuongdang/VMMU, src/result.py).

Only the generic extraction path is reproduced; the official code's model-specific
branches (claude-opus-4-6, gemini-2.5-flash) do not apply to open models.

Usage: python -m viloop.eval.vmmu_metrics results/vmmu/<run>/predictions.jsonl
"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def extract_answer(text, is_multiple_question=None):
    if not text:
        return None
    matches = re.findall(r"\{([^}]*)\}", text)
    if not matches:
        return None
    if is_multiple_question is False:
        filtered = [m.strip() for m in matches if len(m.strip()) == 1]
        return filtered[-1] if filtered else None
    return matches[-1].strip()


def normalize_answer(answer):
    if not answer:
        return ""
    return re.sub(r"[,\s\.\-\(\)\[\]]+", "", str(answer)).upper()


def is_correct(extracted, ground_truth):
    return extracted is not None and normalize_answer(extracted) == normalize_answer(str(ground_truth).strip())


def summarize(records, n_boot=1000, seed=0):
    """Accuracy (%) per subject, Overall (micro) and Mean (unweighted over subjects), with bootstrap 95% CIs."""
    subjects = sorted({r["subject"] for r in records})
    correct = np.array([r["correct"] for r in records], dtype=float)
    subj_idx = np.array([subjects.index(r["subject"]) for r in records])

    def stats(c, s):
        per = np.array([c[s == k].mean() if (s == k).any() else np.nan for k in range(len(subjects))])
        return c.mean(), np.nanmean(per), per

    overall, mean, per = stats(correct, subj_idx)
    rng = np.random.default_rng(seed)
    boot = [stats(correct[i], subj_idx[i]) for i in (rng.integers(0, len(records), len(records)) for _ in range(n_boot))]
    ci = lambda xs: [float(100 * np.nanpercentile(xs, 2.5)), float(100 * np.nanpercentile(xs, 97.5))]

    by_subject = defaultdict(dict)
    for k, name in enumerate(subjects):
        by_subject[name] = {
            "acc": float(100 * per[k]),
            "ci95": ci([b[2][k] for b in boot]),
            "n": int((subj_idx == k).sum()),
        }
    return {
        "n": len(records),
        "overall_acc": float(100 * overall),
        "overall_ci95": ci([b[0] for b in boot]),
        "mean_acc": float(100 * mean),
        "mean_ci95": ci([b[1] for b in boot]),
        "extraction_rate": float(100 * np.mean([r["extracted"] is not None for r in records])),
        "by_subject": dict(by_subject),
    }


def load_predictions(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def rescore(records):
    """Recompute extraction/correctness from raw outputs, so metric fixes never need a rerun."""
    for r in records:
        r["extracted"] = extract_answer(r["output"], r["multiple_question"])
        r["correct"] = is_correct(r["extracted"], r["ground_truth"])
    return records


if __name__ == "__main__":
    pred_path = Path(sys.argv[1])
    summary = summarize(rescore(load_predictions(pred_path)))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
