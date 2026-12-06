# Design decisions log

Record each decision once it is made: date, choice, reason, and which runs it affects.

## Decided

| Date | Topic | Decision | Reason |
|---|---|---|---|
| 2026-11-02 | VMMU protocol | `full_vqa`, `vn_prompt`, text→image order, greedy, official `{X}` extraction + normalisation | Match official VMMU code so numbers are comparable to the paper |
| 2026-11-02 | Image resolution | Pre-resize to min 256·28², max 1280·28² pixels (≤1280 image tokens) | Fixed visual-token budget across all runs (efficiency fairness); revisit if text-heavy pages lose accuracy |
| 2026-11-02 | Max answer length | `max_new_tokens=1024` | Official code sets no limit; 3B may reason before answering. Track `pct_hit_max_tokens` |
| 2026-11-06 | ViInfographicVQA source | `VLAI-AIVN/ViInfographicVQA` parquet, `single_test` (1,374) + `multi_test` (636); test answers public | Same QA counts as the paper; viewer works; `duytranus/` copy fails to load |
| 2026-11-06 | ViInfographicVQA protocol | Official Qwen wrapper: system "Answer the following question based solely on the image content concisely with a single term.", images first, single "Question: {q}\nAnswer:" (100 tok), multi "Question: {q}" (80 tok); official ANLS = `Levenshtein.ratio` ≥ 0.5 with their cleaning; categories = `answer_source` | Comparable to paper (Qwen2.5-VL-7B: single 67.42, multi 54.92). Official pixel budget is also 256–1280·28² |
| 2026-11-06 | ViTextVQA source/split | Official `minhquan6203/ViTextVQA` (gated, accessed with the user's HF account), stored in `data/vitextvqa_official/`; test answers from `ViTextVQA_test_gt.json` (10,028 QA) | Official scoring is a Kaggle competition; we score locally. Verified identical to the `xuandin/` mirror's test answers |
| 2026-11-06 | ViTextVQA metrics | EM + token F1 (official names; normalization unspecified → lowercase, collapse spaces, strip outer punctuation), max over answers; plus standard ANLS | Paper Table 6 reports F1/EM |
| 2026-11-06 | ViTextVQA / OpenViVQA prompt | No official VLM prompt → reuse the infographic short-answer prompt (ViTextVQA); "short Vietnamese phrase or sentence" (OpenViVQA) | Keep prompts fixed across all R once chosen |
| 2026-11-06 | OpenViVQA split | `dev` (3,545 QA, 1,070 images) | Official test answers hidden ("your answer" placeholder, CodaLab) |
| 2026-11-09 | OpenViVQA split (update) | **Main eval = full release test** (`openvivqa_test_v2.json`, 3,536 QA, answers public; authors' Google Drive obtained by the user) in `data/openvivqa_full/`; bench `openvivqa_v2_test`; categories from `QA-type` (0 = text, 1 = non-text) | Matches the paper's test split (Table 2: 1,766 text / 1,770 non-text), so numbers are comparable to the paper. v2 dev is identical to the HF dev. The VLSP 2023 CodaLab test (14,035 QA) is a different, larger set |
| 2026-11-06 | OpenViVQA metrics | BLEU-1..4, ROUGE-L, CIDEr (pycocoevalcap) on lowercased punctuation-split tokens; **METEOR omitted** | pycocoevalcap METEOR needs Java (not installed, no sudo) and is English-specific. Revisit if a reviewer needs it |
| 2026-11-06 | Main comparison | ViLoop-VL is compared against a **trained no-recurrence baseline** (R=1), fine-tuned with the same data, steps, optimizer and LoRA/trainable-parameter setup as ViLoop. Zero-shot results are kept only as a reference row | Otherwise gains conflate fine-tuning with recurrence (user decision) |
| 2026-11-23 | Model pair + main table | **Three trained systems, same data/steps/optimizer:** (1) Qwen3.5-0.8B fine-tuned + looped (R>1), (2) Qwen3.5-0.8B fine-tuned, R=1 (same-size control), (3) Qwen3.5-2B fine-tuned, R=1 (larger-model target). Headline metric: gap closed = (1 − 2)/(3 − 2). Zero-shot 0.8B/2B kept as reference rows | User decision. Same design as "Closing the Loop" (arXiv 2610.00673, Qwen3-1.7B looped vs 1.7B† vs 4B†), moved to VLMs. Caveat: vision encoders differ (0.8B 12-layer/768-d vs 2B 24-layer/1024-d), so report gap by question type |
| 2026-11-23 | Looping vs training order (**proposed by Claude, NOT confirmed by the user; asked again 2026-11-30**) | **Main = loop-aware training** (loop the decoder during fine-tuning, input injection + exit gate trained, R sampled per batch). **Ablation = fine-tune at R=1, loop only at inference** (same checkpoint as system 2, no extra training), plus LoopCD decoding on the looped checkpoint | Ouro and LoopVL degrade when run deeper than trained (related, not the same as looping a never-looped model). Corrected 2026-11-30: Closing the Loop's naive-recurrence result is from training WITH loops but no injection, so it is not evidence about inference-only looping; Looped-Qwen3 (frozen Qwen3-4B, 4-layer window x8, damped) is a precedent for inference-only. The ablation answers "is training with loops necessary?" |
| 2026-11-11 | Core claim / main comparison (update) | **Small model, fine-tuned + looped (R>1) vs larger model of the same family, fine-tuned, no loop (R=1)**: does recurrence substitute for unique parameters? Same training data, steps, optimizer, LoRA recipe for both. The small model's own fine-tuned R=1 stays as a control so gains can be attributed to looping rather than to fine-tuning | User decision. Builds on LoopCD (arXiv 2610.02185, text-only looped decoding) moved to multimodal; differs from LoopLook (same-size loop vs no-loop only) |

## Open (from proposal, not yet decided)

- **Full FT vs LoRA for all three systems** — with a rented 80 GB GPU (H100) full FT of both 0.8B and 2B fits (as in Closing the Loop); on the 16 GB lab card 2B needs LoRA; 0.8B full FT may fit with 8-bit Adam (estimate, not measured). Must be the same recipe for all three. Model notes: both 24 layers, hybrid 3×Gated-DeltaNet + 1×full attention; hidden 1024 vs 2048; report LLM-only and total params (0.873B vs 2.274B).
- **R range**: which R values to sample in training (e.g. 1–4) and which to report (LoopCoder-v2: R=2 best, R≥3 worse).

- **Training data for the recurrent core.** VMMU has no train split. Candidates: ViInfographicVQA train (~18.4k QA),
  ViTextVQA train (~35k), OpenViVQA train, general Vietnamese VQA. VMMU then acts as an out-of-domain test.
- What "R=1" means vs the original model.
- Training regime for the looped core (full FT / LoRA / input injection / per-iteration embedding).
- Per-sample depth at prefill vs per-token depth.
- KV cache handling under recurrence.
- FLOP counting convention (encoder included? prefill vs decode).
- Halting-head input (pooled all tokens / question tokens / last token).
- Recurrent core placement (which decoder block range).
