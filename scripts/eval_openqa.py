"""Baseline evaluation on the open-ended benchmarks.

  --bench infographic_single | infographic_multi | vitextvqa | openvivqa

Writes results/<bench>/<run_name>/{config.json, predictions.jsonl, metrics.json}; resumable like eval_vmmu.py.

Prompts:
  infographic_*  official ViInfographicVQA Qwen wrapper (system prompt, images first, "Question: ...").
  vitextvqa      no official prompt published; we reuse the short-answer infographic prompt.
  openvivqa      no official prompt published; answers are free-form Vietnamese phrases/sentences.

Example:
  python scripts/eval_openqa.py --bench infographic_single --run-name qwen25vl3b_base --limit 20
"""

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from viloop.data.openqa import LOADERS  # noqa: E402
from viloop.eval import openqa_metrics as M  # noqa: E402
from viloop.eval.runlog import efficiency, environment, load_jsonl, mean_ci, write_config  # noqa: E402
from viloop.models.loop import DecoderLoop  # noqa: E402
from viloop.models.qwen_vl import generate, image_factor, load_qwen_vl, resize_image  # noqa: E402
from viloop.prompts import PROMPTS  # noqa: E402

BENCHES = {
    "infographic_single": dict(system=PROMPTS["infographic_single"][0], template=PROMPTS["infographic_single"][1],
                               max_new_tokens=100,
                               metrics=lambda p, s: {"anls": M.infographic_anls(s["answers"][0], p, multi=False),
                                                     "acc": M.infographic_acc(s["answers"][0], p)},
                               primary="anls"),
    "infographic_multi": dict(system=PROMPTS["infographic_multi"][0], template=PROMPTS["infographic_multi"][1],
                              max_new_tokens=80,
                              metrics=lambda p, s: {"anls": M.infographic_anls(s["answers"][0], p, multi=True)},
                              primary="anls"),
    "vitextvqa": dict(system=PROMPTS["vitextvqa"][0], template=PROMPTS["vitextvqa"][1],
                      max_new_tokens=64,
                      metrics=lambda p, s: {"em": M.exact_match(p, s["answers"]), "f1": M.token_f1(p, s["answers"]),
                                            "anls": M.anls(p, s["answers"])},
                      primary="f1"),
    "openvivqa": dict(system=PROMPTS["openvivqa"][0], template=PROMPTS["openvivqa"][1], max_new_tokens=64,
                      metrics=lambda p, s: {"anls": M.anls(p, s["answers"])},
                      primary=None),  # corpus-level BLEU/ROUGE-L/CIDEr below
}
# Hidden-answer test split: same prompt as dev, predictions only (export with scripts/export_openvivqa_submission.py).
BENCHES["openvivqa_test"] = {**BENCHES["openvivqa"], "metrics": lambda p, s: {}, "primary": None}
# Full release with public test answers (authors' Google Drive, 3,536 QA): scored locally like dev.
BENCHES["openvivqa_v2_test"] = BENCHES["openvivqa"]
# Held out from train by image; used to choose hyperparameters and checkpoints, never reported as a result.
BENCHES["infographic_single_val"] = BENCHES["infographic_single"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--bench", required=True, choices=sorted(BENCHES))
    p.add_argument("--model-id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    p.add_argument("--run-name", required=True)
    p.add_argument("--min-pixels", type=int, default=None, help="default: 256 image tokens")
    p.add_argument("--max-pixels", type=int, default=None, help="per image; default: 1280 image tokens")
    p.add_argument("--dtype", default="auto")
    p.add_argument("--attn", default="sdpa")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--loop-k", type=int, default=1, help="1 = no loop")
    p.add_argument("--loop-start", type=int, default=None, help="first decoder layer of the looped window")
    p.add_argument("--loop-len", type=int, default=4)
    p.add_argument("--loop-mode", default="damped", choices=["damped", "naive"])
    p.add_argument("--loop-cache", default="exact", choices=["exact", "last"])
    p.add_argument("--force-loop", action="store_true", help="install the loop code even for --loop-k 1 (sanity check)")
    p.add_argument("--subset", choices=["select", "confirm"], help="half of the bench, split by image "
                   "(infographic val: choose loop settings on select, report on confirm)")
    p.add_argument("--results-dir", default=str(ROOT / "results"))
    return p.parse_args()


def in_subset(sample, subset):
    image = sample["meta"]["images_paths"][0]
    return hashlib.md5(image.encode()).digest()[0] % 2 == ("select", "confirm").index(subset)


def summarize(records, bench):
    cfg = BENCHES[bench]
    keys = list(records[0]["scores"])
    out = {"n": len(records)}
    if bench == "openvivqa_test":
        return {**out, "note": "answers hidden; score on CodaLab"}
    for k in keys:
        out[k], out[f"{k}_ci95"] = mean_ci([r["scores"][k] for r in records])
    by_cat = defaultdict(list)
    for r in records:
        if r["category"] is not None:
            by_cat[r["category"]].append(r)
    if by_cat:
        out["by_category"] = {c: {"n": len(rs), **{k: 100 * sum(r["scores"][k] for r in rs) / len(rs) for k in keys}}
                              for c, rs in sorted(by_cat.items())}
    if bench in ("openvivqa", "openvivqa_v2_test"):
        gen = lambda rs: M.generation_metrics({r["id"]: r["prediction"] for r in rs}, {r["id"]: r["answers"] for r in rs})
        out.update(gen(records))
        for c, rs in by_cat.items():
            out["by_category"][c].update(gen(rs))
    out["primary_metric"] = cfg["primary"] or "cider"
    return out


def main():
    args = parse_args()
    factor = image_factor(args.model_id)  # 28 for Qwen2.5-VL, 32 for Qwen3.5: same token budget for both
    args.min_pixels = args.min_pixels or 256 * factor**2
    args.max_pixels = args.max_pixels or 1280 * factor**2
    cfg = BENCHES[args.bench]
    run_dir = Path(args.results_dir) / args.bench / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    pred_path = run_dir / "predictions.jsonl"

    config = {**vars(args), "system": cfg["system"], "template": cfg["template"],
              "max_new_tokens": cfg["max_new_tokens"], "env": environment()}
    write_config(run_dir, config, ["model_id", "bench", "min_pixels", "max_pixels", "dtype", "system", "template",
                                   "max_new_tokens", "subset"] + [k for k in vars(args) if "loop" in k])

    samples = LOADERS[args.bench]()
    if args.subset:
        samples = [s for s in samples if in_subset(s, args.subset)]
    if args.limit:
        samples = samples[: args.limit]
    done = {r["id"] for r in load_jsonl(pred_path)}
    todo = [s for s in samples if s["id"] not in done]
    print(f"{args.bench}: {len(samples)} samples, {len(done)} done, {len(todo)} to run -> {run_dir}")

    if todo:
        model, processor = load_qwen_vl(args.model_id, args.dtype, args.attn)
        if args.loop_k > 1 or args.force_loop:
            DecoderLoop(model, args.loop_start, args.loop_len, args.loop_k, args.loop_mode, args.loop_cache)
        cuda = torch.cuda.is_available()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        with open(pred_path, "a", encoding="utf-8") as f:
            for n, s in enumerate(todo, 1):
                images = [resize_image(im, args.min_pixels, args.max_pixels, factor) for im in s["load_images"]()]
                prompt = cfg["template"].format(q=s["question"], q_strip=s["question"].strip())
                if cuda:
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                gen = generate(model, processor, images, prompt, cfg["max_new_tokens"], system=cfg["system"],
                               image_first=True)
                if cuda:
                    torch.cuda.synchronize()
                latency = time.perf_counter() - t0
                pred = M.parse_answer(gen["output"])
                rec = {"id": s["id"], "category": s["category"], "question": s["question"], "answers": s["answers"],
                       "prediction": pred, "scores": cfg["metrics"](pred, s), **gen,
                       "n_images": s["n_images"], "latency_s": round(latency, 4)}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                if n % 50 == 0 or n == len(todo):
                    print(f"[{n}/{len(todo)}] last latency {latency:.2f}s", flush=True)
        if cuda:
            config["peak_gpu_mem_gb_last_session"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
            (run_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    ids = {s["id"] for s in samples}
    records = [r for r in load_jsonl(pred_path) if r["id"] in ids]
    metrics = summarize(records, args.bench)
    metrics["efficiency"] = efficiency(records)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in metrics.items() if k != "efficiency"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
