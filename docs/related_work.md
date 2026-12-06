# Related work: recurrent / looped depth in multimodal models (survey 2026-11-11)

Found via web search; details from reading the arXiv HTML (parts summarised, not verbatim). Verify against PDFs before citing.

## Closest to ViLoop-VL

| Paper | Where the loop is | Base model | Adaptive halting | Benchmarks | Gap vs ViLoop |
|---|---|---|---|---|---|
| **LoopLook** — "Loop to Look Better: Learning Adaptive Depth for Question-Guided Perception in VLMs" (Ye, Hu, Fang, Wang, Yan; arXiv 2610.30824, Oct 2026) | **Vision encoder** (Qwen2.5-VL-3B ViT layers 17–30), LLM frozen | Qwen2.5-VL-3B, Qwen3-VL-4B, InternVL3.5-4B, LLaVA-1.5-7B | Yes: sigmoid exit gate per loop, PonderNet-style E[r] cost (λ=5e-4), τ=0.4, R_max=4; token-wise mixture over loops | MMStar, VMCBench, AI2D, V*, BabyVision, VisualPuzzles, POPE, HallusionBench. No DocVQA/ChartQA/TextVQA, no non-English | Recurrence in perception, not in LLM reasoning. Has param- and FLOPs-matched controls; no random-depth control. Qwen2.5-VL-3B: avg 59.3 → 63.9; Fixed-1/2/3/4 = 63.2/67.9/68.0/69.1, adaptive 68.5 @ 1.89 loops |
| **LoopVL** — "LoopVL: Recurrent Visual Intelligence" (Qian et al.; arXiv 2609.38426, Sep 2026) | Language backbone, trained from scratch (H/L module loops, HRM-style) | Own 1B model (75B-token LM pretraining) | No, fixed schedule | MMStar, AI2D, ChartQA, MMMU-Pro, MathVision, POPE … No DocVQA/InfoVQA/TextVQA, no non-English | Not a pretrained VLM retrofit; no halting; depth extrapolation at inference fails (H4L3 MMStar 24.0 vs trained H2L3 63.5) |
| **Vedas** — "Visual Enhanced Depth Scaling for Multimodal Latent Reasoning" (Han et al.; arXiv 2604.10500, Apr 2026) | Latent CoT tokens + router that re-applies a block to top-α tokens (depth D=1) | Qwen2-VL-2B/7B, Qwen2.5-VL-3B/7B, Chameleon-7B | No halting; fixed α | M3CoT, ScienceQA, MathVista, MMStar, SEED-Bench-2-Plus … | Latent-reasoning paper; "depth scaling" is token routing, not looping a decoder core |
| **LoopVLA** (arXiv 2605.09948) / **RD-VLA** (arXiv 2602.07845) | Decoder layers of a VLM, looped | VLA (robot action) models | Yes (sufficiency head / latent convergence) | Robotics | Action prediction, not VQA/document understanding |

| **RR-VLM** — "Retrofitting Recurrent Vision–Language Models from Pretrained Backbones" (Iyengar, Geiger, Kühne; Tübingen; arXiv 2610.22075, Oct 2026) | LLM decoder of a pretrained VLM: prune layers 4–9, prelude/core/coda 4/8/4, r=6 | TinyLLaVA-1.4B (TinyLlama-1.1B LM) | Only KL-based early exit (appendix) | GQA, POPE, TextVQA, SQA, MMB, RWQA, SEED, AI2D, CV-Bench (English) | **Closest method.** Full FT with 60B text tokens + LLaVA data (16 GPUs). Same-size no-loop control: 55.80 → 58.13 with 23% fewer LM params. **No comparison with a larger model.** Fixed-r models collapse off-depth; sampled-r gives no test-time scaling; TextVQA ≈ flat |
| **RecursiveVLM** — "Looping Back to Move Forward: Recursive Transformers for Efficient and Flexible LMMs" (Xu et al.; PKU + AntGroup; arXiv 2602.09080, Feb 2026) | Whole LLM decoder, R=2, multi-layer connectors feed the next pass | Ming-Lite-Omni (MoE, ~3B active per summary) | No; monotonic recursion loss for anytime exit | AI2D, MMStar, MMVet, MMMU, MMB, MathVista, OCRBench, HallusionBench | Same-size trained R=1 control (55.31 → 58.86). **No larger-model comparison.** OCRBench drops (76.2 → 74.7) |
| **LoopCD** — "Decoding Looped Transformers Better for (Almost) Free" (Liu et al., Apple; arXiv 2610.02185) — **the user's starting paper** | Training-free contrastive decoding between an early and the final loop | Ouro, Huginn, Parcae, Looped-Qwen3 (text only) | No (half-depth + guidance) | AIME, HumanEval, MBPP, MMLU, ARC … | Text only |

## Small-looped vs larger-non-looped (the user's core claim)
- Multimodal: **none found** (2026-11-11). RR-VLM and RecursiveVLM compare only against same-size models; LoopVL (from scratch) compares 1B looped with 4B deep/wide models trained on the same data (not a pretrained family).
- Text-only precedents: Ouro (1.4B/2.6B looped ≈ 4B/8B, but other families), Relaxed Recursive Transformers (recursive model vs full-size original), Looped GPT-BERT (arXiv 2609.09691, looping only partly compensates fewer params).

## Closest design to ours (text-only): "Closing the Loop" (2026-11-22)
**Closing the Loop: Practical Training Recipes for Looped Language Models** (Marchenko, Bezrukov et al., DAIMLD; arXiv 2610.00673; under review ICLR 2027; PDF in `paper/2610.00673v1.pdf`).
- Dense-to-loop conversion of **Qwen3-1.7B-Base**: whole 28-layer decoder looped T=3 (eval exit after 2), input injection `z_t = w·e + (1−w)·h_{t−1}`, `w = σ(a)` (one scalar, init 0.99), shared linear exit gate, Ouro exit-weighted loss with β=0.15 and **smoothed exit loss ε=0.05** (every step keeps ≥ ε/T LM weight). Step-specific LoRA-32 adds nothing (≤2 pts). Full FT, 60B tokens, 32×H100.
- Naive looping (no injection) makes later steps worse; per-step learned projection also fails.
- Controlled baselines continued on the same data: Qwen3-1.7B† (param-matched) and **Qwen3-4B† (inference-compute-matched)**. Looped beats 1.7B† on every benchmark (GSM8K 66.6→71.0, MMLU-Pro 30.8→34.5, MATH 51.1→53.3) but **trails 4B† everywhere** (GSM8K 82.9, MMLU-Pro 49.5).
- From scratch (1.4B, 310B tokens, T=4): beats param-matched dense on 12/12; ≈ compute-matched 3.9B on math/reading (DROP, GSM8K) but 2–9 pts behind on knowledge/commonsense ("extra parameters store more facts").
- Practical: LR warmup prevents exit-gate collapse to step 1; larger β lets it recover; LM loss does not show collapse → monitor exit distribution. Pre-norm family + final norm required.
- **Relation to ViLoop:** same "small looped vs larger dense, same data" design, but text-only. ViLoop = this design moved to VLMs + Vietnamese documents (+ LoopCD decoding).

## Training-Free Looped Transformers (read in full 2026-11-30)
**Chen, Li, Liang, Lao, Liu; UT Austin; arXiv 2605.23872 (May 2026).** Source of the Looped-Qwen3 used by LoopCD. Text only.
- Frozen checkpoint, loop a contiguous mid window of ~4 layers K times with damped Euler `x <- x + (1/K)(g(x) - x)`, plus anchor mix `beta*g(x0) + (1-beta)*x_K`. K sub-steps approximate the SAME endpoint t=1 (finer integration, not a deeper model).
- Naive K=4 loop (Qwen3-0.6B-Instruct): -10.21 pp 16-task macro. Looping the whole decoder (Qwen3-1.7B-Base, K=2): -27.73 pp. n>=6 layers already negative.
- Best window centre ~0.45-0.60 of depth (earlier for sub-1B models). K=2-3.
- Gains: Qwen3-4B-Instruct MMLU-Pro +2.64, GPQA-Main +2.01; 16-task macro Qwen3-0.6B/1.7B/4B-Base +0.56/+0.51/+1.05. Held-out MMLU 5-shot for 0.6B only +0.13 to +0.21. Pre-committed 30B check: +0.2 to +1.1 (K=2 RK), GPQA-Diamond -1.51 in appendix.
- Our calculation, same 16-task macro: looping closes ~7% of the 0.6B->1.7B gap (+0.56 of 7.73) and ~6% of 1.7B->4B (+0.51 of 8.38).
- Caveats: main text says "no per-cell tuning", Appendix P describes a structured per-cell search (~720 configs) and Table 6 lists best config per cell; no CIs; window search overfits (0.6B [8-11] +1.33 screen, -1.21 held-out). No comparison with a larger model. No VLM, no linear-attention/hybrid model, no fine-tuned task checkpoint.
- KV cache: loop iterations must not write KV; one stash pass writes it (first = better for long CoT, last = better for short answers; none = collapse). +21.6% wall clock for K=3 on 4 of 36 layers.

## Comparing the three text papers (2026-11-30)
- LoopCD: changes decoding of already-looped models; baseline = same checkpoint, same loops, no guidance. On Looped-Qwen3, 7-benchmark MC mean +0.32 (fixed) / +0.79 (adaptive), but math pass@1 -1.11 / -1.67.
- Closing the Loop: trains with loops; baselines = same-size dense and larger dense on same data. Gap closed (ours, looped 1.7B between 1.7B and 4B): GSM8K 26.6%, MMLU-Pro 20.0%, ARC-C 15.3%, MATH 14.9%, mean of 8 = 13.5% (instruction mix), 10.4% (web mix).
- Training-free: frozen, inference-only; baseline = same checkpoint, no loop.
- None covers images, documents or Vietnamese; only Closing the Loop has a larger-model baseline.

## Papers sent by the advisor (2026-11-11)
- **Looped Transformers are Better at Learning Learning Algorithms** (Yang, Lee, Nowak, Papailiopoulos; ICLR 2024; arXiv 2311.12424; github Leiay/looped_transformer). 1-block looped GPT-2 on in-context regression ≈ standard transformer with <10% params. Training: loop-count curriculum (b) + backprop through a window of the last T loops. Synthetic only, no pretrained model.
- **LoopCoder-v2: Only Loop Once for Efficient Test-Time Computation Scaling** (Yang et al., Beihang/IQuest; arXiv 2606.18023; github CSJianYang/LoopCoder). 7B looped coder from scratch (18T tokens), same-recipe R=1/2/3/4: Avg 38.0 / **46.5** / 36.9 / 34.3 (SWE-V 43.0 / 64.4 / 27.6 / 22.4) — **R=2 best, R≥3 worse than R=1**. Parallel loops (cross-loop position offset) + shared loop-1 KV with gated sliding-window attention. Cross-family claims vs Qwen3-235B (not matched).
- **Recurrent Looped Transformer** (Zhang et al., Princeton/UPenn; arXiv 2610.07591; github yifanzhang-pro/recurrent-looped-tranformer). Recurrence **across tokens** (previous token's final state fed back), not depth; small models from scratch on algorithmic tasks (parity/S5 length generalization). Different concept; no code released.

## Text-only recurrent depth (background)
- McLeish et al. 2025, retrofitted recurrence into pretrained LMs, arXiv 2511.07384 (RR-VLM's recipe).
- Chen et al. 2026, Training-free looped transformers, arXiv 2605.23872 (Looped-Qwen3).
- Geiping et al., Huginn — recurrent-depth latent reasoning, arXiv 2502.05171.
- Ouro / Looped LMs (Zhu et al.), arXiv 2510.25741 — degrades when run deeper than trained.
- ETD / recursive latent thoughts, arXiv 2510.07358 — retrofits loops over selected layers of a pretrained LLM; names multimodal extension as future work.
- Stabilizing recurrent dynamics in looped LMs, arXiv 2605.26733 (ICML 2026).
- Mixture-of-Recursions, Relaxed Recursive Transformers, Universal Transformers, ACT, PonderNet.

## Positioning for ViLoop-VL (what is still open)
1. Recurrence in the **LLM decoder of a pretrained VLM** for VQA (LoopLook loops the vision encoder; LoopVL trains from scratch).
2. **Document / text-rich / infographic** benchmarks — none of the above report DocVQA/InfoVQA/TextVQA-style results.
3. **Vietnamese / low-resource** setting — none.
4. **Random-depth matched control** and per-question-type analysis (RQ2) — none of them have both.
Must cite and contrast LoopLook explicitly (same backbone Qwen2.5-VL-3B, same halting family).
