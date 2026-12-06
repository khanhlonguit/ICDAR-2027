"""Paired comparison of runs against a baseline run on the same samples, with bootstrap over images.

  python scripts/compare_runs.py <bench results dir> <baseline run> <glob of runs>
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load(d):
    with open(d / "predictions.jsonl", encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f)}


def main():
    res, base_name, pattern = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    with open(ROOT / "data" / "infographic" / "single_val.jsonl", encoding="utf-8") as f:
        image = {str(r["question_id"]): r["images_paths"][0] for r in map(json.loads, f)}
    base, rows = load(res / base_name), []
    for d in sorted(res.glob(pattern)):
        if d.name == base_name:
            continue
        run = load(d)
        ids = [i for i in run if i in base]
        groups = defaultdict(list)
        for i in ids:
            groups[image[i]].append(100 * (run[i]["scores"]["anls"] - base[i]["scores"]["anls"]))
        sums = np.array([sum(g) for g in groups.values()])
        sizes = np.array([len(g) for g in groups.values()])
        pick = np.random.default_rng(0).integers(0, len(sums), (5000, len(sums)))
        boot = sums[pick].sum(1) / sizes[pick].sum(1)
        mean = lambda r, k: 100 * np.mean([r[i]["scores"][k] for i in ids])  # noqa: E731
        cats = defaultdict(list)
        for i in ids:
            cats[run[i]["category"]].append(100 * (run[i]["scores"]["anls"] - base[i]["scores"]["anls"]))
        rows.append((mean(run, "anls"), d.name, len(ids), sums.sum() / sizes.sum(), np.percentile(boot, [2.5, 97.5]),
                     mean(run, "acc") - mean(base, "acc"), sum(run[i]["output"] != base[i]["output"] for i in ids),
                     sum(g > 1e-9 for s in groups.values() for g in s), sum(g < -1e-9 for s in groups.values() for g in s),
                     {c: round(float(np.mean(v)), 2) for c, v in sorted(cats.items())}))
    for anls, name, n, diff, ci, acc, changed, up, down, cats in sorted(rows, key=lambda r: -r[0]):
        print(f"{name:28s} n={n} anls {anls:6.2f}  diff {diff:+6.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]  acc {acc:+6.2f}  "
              f"changed {changed} (up {up}, down {down})  {cats}")


if __name__ == "__main__":
    main()
