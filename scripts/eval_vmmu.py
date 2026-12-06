"""Baseline evaluation of a Qwen2.5-VL model on VMMU.

Writes to results/vmmu/<run_name>/:
  config.json        run settings + environment (needed for fair efficiency comparisons)
  predictions.jsonl  one line per sample with raw output, extracted answer, tokens, latency
  metrics.json       accuracy per subject, Overall (micro), Mean (macro), bootstrap CIs, efficiency

Resumable: rerunning with the same run_name skips samples already in predictions.jsonl.

Example:
  python scripts/eval_vmmu.py --run-name qwen25vl3b_base_vn --limit 20   # smoke test
  python scripts/eval_vmmu.py --run-name qwen25vl3b_base_vn              # full 2,548 samples
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from viloop.data.vmmu import get_prompt, load_vmmu  # noqa: E402
from viloop.eval.runlog import efficiency, environment, write_config  # noqa: E402
from viloop.eval.vmmu_metrics import extract_answer, is_correct, load_predictions, summarize  # noqa: E402
from viloop.models.qwen_vl import generate, image_factor, load_qwen_vl, resize_image  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    p.add_argument("--run-name", required=True)
    p.add_argument("--split", default="full_vqa")
    p.add_argument("--lang", default="vn", choices=["vn", "en"])
    p.add_argument("--min-pixels", type=int, default=None, help="default: 256 image tokens")
    p.add_argument("--max-pixels", type=int, default=None, help="default: 1280 image tokens")
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--dtype", default="auto", help="auto | bfloat16 | float16 | float32")
    p.add_argument("--attn", default="sdpa", help="sdpa | flash_attention_2 | eager")
    p.add_argument("--limit", type=int, default=None, help="evaluate only the first N samples")
    p.add_argument("--subjects", nargs="*", default=None, help="restrict to these subjects")
    p.add_argument("--per-subject", type=int, default=None, help="first N samples of each subject (stratified subset)")
    p.add_argument("--results-dir", default=str(ROOT / "results" / "vmmu"))
    p.add_argument("--cache-dir", default=None, help="HF datasets cache dir")
    return p.parse_args()


def main():
    args = parse_args()
    factor = image_factor(args.model_id)  # 28 for Qwen2.5-VL, 32 for Qwen3.5: same token budget for both
    args.min_pixels = args.min_pixels or 256 * factor**2
    args.max_pixels = args.max_pixels or 1280 * factor**2
    run_dir = Path(args.results_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    pred_path = run_dir / "predictions.jsonl"

    config = {**vars(args), "env": environment()}
    cfg_path = run_dir / "config.json"
    write_config(run_dir, config, ["model_id", "split", "lang", "min_pixels", "max_pixels", "max_new_tokens", "dtype"])

    ds = load_vmmu(args.split, cache_dir=args.cache_dir)
    if args.subjects:
        ds = ds.filter(lambda s: s in args.subjects, input_columns="subject")
    if args.per_subject:
        counts, keep = {}, []
        for i, s in enumerate(ds["subject"]):
            counts[s] = counts.get(s, 0) + 1
            if counts[s] <= args.per_subject:
                keep.append(i)
        ds = ds.select(keep)
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))

    done = {r["id"] for r in load_predictions(pred_path)} if pred_path.exists() else set()
    todo = [i for i, sid in enumerate(ds["ID"]) if sid not in done]
    print(f"{len(ds)} samples, {len(done)} already done, {len(todo)} to run -> {run_dir}")

    if todo:
        model, processor = load_qwen_vl(args.model_id, args.dtype, args.attn)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        with open(pred_path, "a", encoding="utf-8") as f:
            for n, i in enumerate(todo, 1):
                ex = ds[i]
                image = resize_image(ex["image"], args.min_pixels, args.max_pixels, factor)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                gen = generate(model, processor, image, get_prompt(ex, args.lang), args.max_new_tokens)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                latency = time.perf_counter() - t0

                extracted = extract_answer(gen["output"], ex["multiple_question"])
                rec = {
                    "id": ex["ID"],
                    "subject": ex["subject"],
                    "multiple_question": ex["multiple_question"],
                    "ground_truth": ex["ground_truth"],
                    "extracted": extracted,
                    "correct": is_correct(extracted, ex["ground_truth"]),
                    **gen,
                    "image_size": list(image.size),
                    "latency_s": round(latency, 4),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                if n % 25 == 0 or n == len(todo):
                    print(f"[{n}/{len(todo)}] last latency {latency:.2f}s", flush=True)
        if torch.cuda.is_available():
            config["peak_gpu_mem_gb_last_session"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
            cfg_path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    records = [r for r in load_predictions(pred_path) if r["id"] in set(ds["ID"])]
    metrics = summarize(records)
    metrics["efficiency"] = efficiency(records)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nOverall {metrics['overall_acc']:.2f}  Mean {metrics['mean_acc']:.2f}  "
          f"extraction {metrics['extraction_rate']:.1f}%  (n={metrics['n']})")
    for name, s in metrics["by_subject"].items():
        print(f"  {name:<12} {s['acc']:6.2f}  [{s['ci95'][0]:.1f}, {s['ci95'][1]:.1f}]  n={s['n']}")


if __name__ == "__main__":
    main()
