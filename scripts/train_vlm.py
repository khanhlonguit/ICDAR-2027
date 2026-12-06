"""Fine-tune a Qwen VLM on one VQA training set, no recurrence (R=1 baseline).

Writes
  results/train/<run_name>/{config.json, train_log.jsonl}    small, tracked
  checkpoints/<run_name>/epoch<k>/                           bf16 weights + processor, loadable by eval_openqa.py
  checkpoints/<run_name>/trainer_state.pt                    resume state (weights + optimizer), deleted at the end

Rerun the same command to resume. Hyperparameters must be chosen on val, never on test.

  python scripts/prepare_infographic_train.py
  python scripts/train_vlm.py --run-name smoke --max-steps 100 --no-save          # memory / speed / loss check
  python scripts/train_vlm.py --run-name qwen35_08b_info_s0
  python scripts/eval_openqa.py --bench infographic_single_val --model-id checkpoints/qwen35_08b_info_s0/epoch3 \
      --run-name qwen35_08b_info_s0_ep3
"""

import argparse
import json
import multiprocessing
import os
import shutil
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: E402

from viloop.data.openqa import TRAIN_LOADERS  # noqa: E402
from viloop.eval.runlog import environment, write_config  # noqa: E402
from viloop.models.qwen_vl import image_factor  # noqa: E402
from viloop.train.core import (answer_loss_sum, epoch_batches, lr_scale, micro_batches, param_groups,  # noqa: E402
                               set_trainable)
from viloop.train.data import IGNORE, Collate, VQADataset  # noqa: E402

LOCKED = ["model_id", "bench", "epochs", "batch_size", "lr", "weight_decay", "warmup_frac", "clip", "seed", "optim",
          "train_vision", "freeze_embeddings", "min_pixels", "max_pixels", "limit", "max_steps", "n_train"]


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--model-id", default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--bench", default="infographic_single", choices=sorted(TRAIN_LOADERS))
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=8, help="samples per optimizer step; keep equal across systems")
    p.add_argument("--micro-batch", type=int, default=1, help="samples per forward pass (memory vs speed only)")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--optim", default="adamw", choices=["adamw", "adamw8bit"])
    p.add_argument("--train-vision", action="store_true")
    p.add_argument("--freeze-embeddings", action="store_true")
    p.add_argument("--no-grad-ckpt", action="store_true")
    p.add_argument("--min-pixels", type=int, default=None, help="default: 256 image tokens")
    p.add_argument("--max-pixels", type=int, default=None, help="default: 1280 image tokens")
    p.add_argument("--attn", default="sdpa")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=None, help="use only the first N train samples")
    p.add_argument("--val-limit", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=None, help="stop early; the LR schedule still spans the full run")
    p.add_argument("--save-every", type=int, default=500, help="optimizer steps between resume states")
    p.add_argument("--no-save", action="store_true", help="no checkpoints at all (smoke test)")
    p.add_argument("--results-dir", default=str(ROOT / "results" / "train"))
    p.add_argument("--ckpt-dir", default=str(ROOT / "checkpoints"))
    args = p.parse_args(argv)
    if not 1 <= args.micro_batch <= args.batch_size:
        p.error("--micro-batch must be between 1 and --batch-size")
    return args


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def val_loss(model, loader, device, amp):
    model.eval()
    loss, n = 0.0, 0
    for batch in loader:
        with amp():
            s, k = answer_loss_sum(model, to_device(batch, device))
        loss, n = loss + s.item(), n + k
    return loss / n


def save_weights(model, processor, path):
    """bf16 copy of the weights in the standard HF layout (the fp32 training weights are left untouched)."""
    tmp = path.with_name(path.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    state = {k: v.detach().to("cpu", torch.bfloat16) if v.is_floating_point() else v.detach().cpu()
             for k, v in model.state_dict().items()}
    if model.config.tie_word_embeddings:
        state.pop("lm_head.weight", None)  # tied: rebuilt from the embedding on load
    model.save_pretrained(tmp, state_dict=state)
    processor.save_pretrained(tmp)
    shutil.rmtree(path, ignore_errors=True)
    os.replace(tmp, path)


def save_state(path, model, opt, step, log_bytes):
    tmp = path.with_suffix(".tmp")
    torch.save({"model": {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
                "opt": opt.state_dict(), "step": step, "log_bytes": log_bytes}, tmp)
    os.replace(tmp, path)


def make_optimizer(model, args, device):
    groups = param_groups(model, args.weight_decay)
    if args.optim == "adamw8bit":
        import bitsandbytes as bnb

        return bnb.optim.AdamW8bit(groups, lr=args.lr)
    return torch.optim.AdamW(groups, lr=args.lr, fused=device.type == "cuda")


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    factor = image_factor(args.model_id)
    args.min_pixels = args.min_pixels or 256 * factor**2
    args.max_pixels = args.max_pixels or 1280 * factor**2

    train = TRAIN_LOADERS[args.bench]("train")[: args.limit]
    val = TRAIN_LOADERS[args.bench]("val")[: args.val_limit]
    steps_per_epoch = len(train) // args.batch_size
    total = steps_per_epoch * args.epochs
    if not total:
        sys.exit(f"{len(train)} training samples is fewer than --batch-size {args.batch_size}")
    warmup = max(1, round(total * args.warmup_frac))
    last_step = min(total, args.max_steps or total)

    run_dir, ckpt_dir = Path(args.results_dir) / args.run_name, Path(args.ckpt_dir) / args.run_name
    state_path, log_path = ckpt_dir / "trainer_state.pt", run_dir / "train_log.jsonl"
    if log_path.exists() and not state_path.exists():
        sys.exit(f"{log_path} exists but there is no resume state (finished, or stopped before the first save); "
                 "use a new --run-name")
    for d in (run_dir, ckpt_dir):
        d.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(args.model_id)
    model = AutoModelForImageTextToText.from_pretrained(  # fp32 weights + bf16 autocast
        args.model_id, dtype=torch.float32, attn_implementation=args.attn).to(device)
    set_trainable(model, args.train_vision, not args.freeze_embeddings)
    if not args.no_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    n_train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    config = {**vars(args), "n_train": len(train), "n_val": len(val), "steps_per_epoch": steps_per_epoch,
              "total_steps": total, "warmup_steps": warmup, "trainable_params": n_train_params,
              "total_params": sum(p.numel() for p in model.parameters()), "env": environment()}
    write_config(run_dir, config, LOCKED)

    opt = make_optimizer(model, args, device)
    step = 0
    if state_path.exists():
        st = torch.load(state_path, map_location="cpu", weights_only=True)
        params = dict(model.named_parameters())
        for n, v in st["model"].items():
            params[n].data.copy_(v)
        opt.load_state_dict(st["opt"])
        step = st["step"]
        with open(log_path, "r+b") as f:  # drop log lines written after the saved state
            f.truncate(st["log_bytes"])
        print(f"resumed at step {step}")
        del st

    amp = lambda: torch.autocast(device.type, dtype=torch.bfloat16)  # noqa: E731
    # Samples hold lambdas, so workers must be forked (spawn would have to pickle them); Windows has no fork.
    workers = args.workers if "fork" in multiprocessing.get_all_start_methods() else 0
    loader_kw = dict(collate_fn=Collate(processor.tokenizer.pad_token_id), num_workers=workers,
                     pin_memory=device.type == "cuda", multiprocessing_context="fork" if workers else None)
    data = lambda s: VQADataset(s, args.bench, processor, args.min_pixels, args.max_pixels, factor)  # noqa: E731
    train_set, val_loader = data(train), DataLoader(data(val), batch_size=args.micro_batch, **loader_kw)
    print(f"{len(train)} train / {len(val)} val, {total} steps ({steps_per_epoch}/epoch), "
          f"{n_train_params / 1e6:.1f}M trainable params on {device}", flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    with open(log_path, "a", encoding="utf-8", newline="\n") as log:
        def write(rec):
            log.write(json.dumps(rec) + "\n")
            log.flush()

        while step < last_step:
            epoch = step // steps_per_epoch
            batches = epoch_batches(len(train), args.batch_size, args.seed, epoch)[step % steps_per_epoch:]
            loader = iter(DataLoader(train_set, batch_sampler=micro_batches(batches, args.micro_batch), **loader_kw))
            model.train()
            for b in batches:
                t0 = time.perf_counter()
                micros = [next(loader) for _ in range(0, len(b), args.micro_batch)]
                t_data = time.perf_counter() - t0
                n_tok = sum(int((m["labels"][:, 1:] != IGNORE).sum()) for m in micros)
                loss = 0.0
                for m in micros:  # every target token in the step has equal weight, whatever the micro-batch size
                    with amp():
                        s, _ = answer_loss_sum(model, to_device(m, device))
                    (s / n_tok).backward()
                    loss += s.item() / n_tok
                grad = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], args.clip)
                if not torch.isfinite(grad):
                    sys.exit(f"non-finite gradient at step {step + 1} (loss {loss}); weights were not updated")
                lr = args.lr * lr_scale(step, total, warmup)
                for g in opt.param_groups:
                    g["lr"] = lr
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                rec = {"step": step, "epoch": epoch + 1, "loss": round(loss, 5), "grad_norm": round(float(grad), 4),
                       "lr": lr, "sec": round(time.perf_counter() - t0, 3), "sec_data": round(t_data, 3),
                       "input_tokens": sum(int(m["attention_mask"].sum()) for m in micros), "target_tokens": n_tok}
                if device.type == "cuda":
                    rec["peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                write(rec)
                if step % 10 == 0 or step == last_step:
                    print(rec, flush=True)
                epoch_end = step % steps_per_epoch == 0
                if epoch_end or step == last_step:
                    vl = val_loss(model, val_loader, device, amp)
                    write({"step": step, "epoch": epoch + 1, "val_loss": round(vl, 5)})
                    print(f"step {step}: val loss {vl:.4f}", flush=True)
                    model.train()
                    if epoch_end and not args.no_save:
                        save_weights(model, processor, ckpt_dir / f"epoch{epoch + 1}")
                if not args.no_save and step < last_step and (epoch_end or step % args.save_every == 0):
                    save_state(state_path, model, opt, step, log_path.stat().st_size)
                if step == last_step:
                    break

    if step == total:
        state_path.unlink(missing_ok=True)
    print(f"done: {step}/{total} steps")


if __name__ == "__main__":
    main()
