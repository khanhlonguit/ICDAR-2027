# Our zero-shot baseline vs. numbers reported in the original papers

Ours = Qwen2.5-VL-3B-Instruct, zero-shot, bf16, greedy, image budget 256–1280·28² px (see `docs/decisions.md`).
Paper numbers are copied from the papers' tables; "trained" = model trained on that dataset's train split.
Re-check every paper number against the official PDF before it goes into the ICDAR paper.

## VMMU (full_vqa, accuracy %) — VMMU paper (arXiv 2508.13680), Table 2

| Model | Setting | Math | Phys | Chem | Bio | Geo | Drive | IQ | Mean |
|---|---|---|---|---|---|---|---|---|---|
| **Qwen2.5-VL-3B (ours)** | zero-shot | 28.29 | 21.61 | 21.85 | 22.29 | 39.92 | 49.05 | 23.33 | **29.48** |
| Qwen2.5-VL-32B | zero-shot | 61.18 | 49.17 | 44.70 | 42.82 | 71.31 | 54.50 | 41.25 | 52.13 |
| Qwen2.5-VL-72B | zero-shot | 58.33 | 49.86 | 48.34 | 40.47 | 64.66 | 53.95 | 46.67 | 51.75 |
| Open-source mean (10 models) | zero-shot | | | | | | | | 37.35 |

The paper does not report 3B or 7B. Our Overall (micro) = 30.49. 18.2% of our outputs lack `{X}` and count as wrong.

## ViInfographicVQA (ANLS %) — paper Tables 3–4

| Model | Setting | Single overall | Image-span | Question-span | Multi-span | Non-extractive |
|---|---|---|---|---|---|---|
| **Qwen2.5-VL-3B (ours)** | zero-shot | **61.84** | 69.48 | 70.89 | 51.68 | 55.19 |
| Qwen2.5-VL-7B | zero-shot | 67.42 | 73.54 | 80.14 | 50.39 | 65.63 |
| Qwen2.5-VL-7B | fine-tuned | 67.80 | 72.69 | 81.10 | 53.89 | 63.93 |
| Ovis2.5-9B (best) | zero-shot | 71.02 | 78.19 | 83.21 | 61.42 | 61.24 |

| Model | Setting | Multi overall | Cross-image synthesis | Multi-image span | Non-span |
|---|---|---|---|---|---|
| **Qwen2.5-VL-3B (ours)** | zero-shot | **42.54** | 28.67 | 56.28 | 28.43 |
| Qwen2.5-VL-7B | zero-shot | 54.92 | 56.34 | 58.33 | 47.96 |
| Qwen2.5-VL-7B | fine-tuned | 55.47 | 56.55 | 58.91 | 47.68 |

TODO: the Cross-image synthesis gap (28.67 vs 56.34) is much larger than the others; verify the paper's column order and our category mapping.

## ViTextVQA (test, F1 / EM %) — paper Tables 6–7

| Model | Setting | F1 | EM |
|---|---|---|---|
| **Qwen2.5-VL-3B (ours)** | zero-shot, full test (10,028) | **52.67** | **33.47** |
| ViTextBLIP-2 base (paper's method) | trained | 53.95 | 25.48 |
| PreSTU large | trained | 44.93 | 22.64 |
| SaL large | trained | 43.39 | 21.48 |
| LaTr large | trained | 42.34 | 20.94 |
| GPT-4o | 0-shot, **100 sampled items** | 55.51 | 25.00 |
| Gemini-1.5-flash | 0-shot, **100 sampled items** | 57.75 | 26.00 |

EM/F1 normalization in the paper is unspecified; ours is lowercase + whitespace collapse + outer punctuation strip.
LLM rows use only 100 items and are not directly comparable.

## OpenViVQA (test, 3,536 QA) — paper (arXiv 2305.04183), Table 6

| Model | Setting | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr |
|---|---|---|---|---|---|---|---|---|
| **Qwen2.5-VL-3B (ours)** | zero-shot | 0.138 | 0.125 | 0.114 | 0.106 | – | 0.271 | **1.305** |
| QuMLAG (paper's method) | trained | 0.355 | 0.286 | 0.216 | 0.204 | 0.213 | 0.379 | 1.708 |
| MLPAG (paper's method) | trained | 0.381 | 0.293 | 0.233 | 0.189 | 0.223 | 0.377 | 1.610 |
| M4C | trained | 0.374 | 0.276 | 0.208 | 0.160 | 0.211 | 0.379 | 1.507 |
| MCAN | trained | 0.237 | 0.181 | 0.145 | 0.118 | 0.153 | 0.272 | 1.061 |
| LoRRA | trained | 0.192 | 0.143 | 0.113 | 0.092 | 0.127 | 0.214 | 0.801 |

METEOR omitted (needs Java). Our answers average ~6 tokens vs sentence-style references, so BLEU is dominated by the brevity penalty.
Ours by question type: text CIDEr 2.118, non-text CIDEr 0.488.
