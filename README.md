# ViLoop-VL — ICDAR 2027

Adaptive recurrent-depth scaling for Vietnamese multimodal / document reasoning.
Proposal: [docs/proposal/ViLoop_VL_Adaptive_Recurrent_Proposal.pdf](docs/proposal/ViLoop_VL_Adaptive_Recurrent_Proposal.pdf)

## Layout

```
configs/            experiment configs (added as experiments grow)
docs/
  proposal/         the research proposal
  decisions.md      design decisions log (what was chosen, why, when)
  experiments.md    experiment log: one row per run, linked to results/
paper/              LaTeX source of the ICDAR paper
results/<bench>/<run_name>/
                    config.json, predictions.jsonl, metrics.json  (tracked in git)
scripts/            entry points (eval_*.py, train_*.py, analysis)
src/viloop/
  data/             benchmark loaders (vmmu.py, ...)
  models/           Qwen2.5-VL wrapper; recurrent core + halting head later
  eval/             official-protocol metrics (VMMU accuracy, ANLS, ...)
tests/              unit tests for metrics and helpers
data/, checkpoints/ local caches and weights (git-ignored)
```

## Setup

Main compute: lab server with an RTX 5080 (16 GB, Blackwell / sm_120). Blackwell needs a PyTorch build
with CUDA 12.8+, so install torch from the cu128 index **before** the other requirements:

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_arch_list())"
# expect True, 'NVIDIA GeForce RTX 5080', and 'sm_120' in the arch list
python -m pytest tests -q
```

Qwen2.5-VL-3B in bf16 uses ~7.5 GB for weights, leaving room for ~1k image tokens and generation.
Use the default `--attn sdpa`; FlashAttention-2 wheels for Blackwell are not guaranteed.
Set `HF_HOME` to a large disk if the home directory is small (model ~7.5 GB + VMMU parquet).

## VMMU baseline

```bash
# smoke test: 3 questions per subject (data is sorted by subject, so --limit alone gives only IQTest)
python scripts/eval_vmmu.py --run-name smoke_qwen25vl3b --per-subject 3
# full split (2,548 questions)
python scripts/eval_vmmu.py --run-name qwen25vl3b_base_vn
# recompute metrics from saved outputs
PYTHONPATH=src python -m viloop.eval.vmmu_metrics results/vmmu/qwen25vl3b_base_vn/predictions.jsonl
```

## Other benchmarks

```bash
python scripts/download_data.py infographic vitextvqa openvivqa      # -> data/<name>/
bash scripts/run_baselines.sh                                        # infographic single/multi, ViTextVQA, OpenViVQA
python scripts/eval_openqa.py --bench infographic_multi --run-name x --limit 20   # one benchmark
```

| Bench | Split | Primary metric | Prompt |
|---|---|---|---|
| `infographic_single` | ViInfographicVQA single_test (1,374) | official ANLS (+acc), by `answer_source` | official Qwen wrapper |
| `infographic_multi` | ViInfographicVQA multi_test (636) | official ANLS, by `answer_source` | official Qwen wrapper |
| `vitextvqa` | test (10,028) | F1, EM (+ANLS) | short-answer prompt (no official one) |
| `openvivqa` | dev (3,545; test answers hidden) | CIDEr, BLEU-1..4, ROUGE-L (no METEOR) | short-sentence prompt |

## Training (R=1 baseline)

```bash
pip install flash-linear-attention causal-conv1d   # Qwen3.5 fast path (CUDA); without both, a slower PyTorch fallback runs
python scripts/prepare_infographic_train.py        # ViInfographicVQA single: train/val split by image
python scripts/train_vlm.py --run-name smoke --max-steps 100 --no-save --val-limit 50   # memory, speed, loss
python scripts/train_vlm.py --run-name qwen35_08b_info_s0                                # rerun = resume
python scripts/eval_openqa.py --bench infographic_single_val --run-name qwen35_08b_info_s0_ep3     --model-id checkpoints/qwen35_08b_info_s0/epoch3
```

Vision encoder frozen, language model fully fine-tuned (fp32 weights, bf16 autocast). On 16 GB add `--optim adamw8bit`
(needs bitsandbytes) or `--freeze-embeddings`; every compared system must then use the same setting.
Choose hyperparameters on `infographic_single_val`; run the test benches once at the end.

See `docs/decisions.md` for why each choice was made.

VMMU protocol follows the official VMMU repo: `full_vqa` split, Vietnamese instruction prompt (`vn_prompt`),
text before image, greedy decoding, answer = last single-character `{X}` in the output, normalised exact match.
Reported: Overall (micro) and Mean (unweighted over 7 subjects), per-subject accuracy, bootstrap 95% CIs.
