# ViLoop-VL method details

## Contents
1. Backbone and what stays frozen
2. Recurrent architecture
3. Adaptive halting
4. Baselines and controls
5. Ablations
6. Open design decisions (not fixed by the proposal)

## 1. Backbone

- Primary: **Qwen2.5-VL-3B-Instruct** (small enough for many recurrent passes, already strong at OCR/chart/layout/document).
- Scale validation (P5 only): Qwen2.5-VL-7B, after the method works on 3B.
- Vision encoder + vision–language merger: **unchanged** initially. The intervention lives in a **middle group of decoder blocks**, so improvements can be attributed to recurrent reasoning rather than better perception.
- Read layer counts / hidden sizes from the model's `config.json` rather than from memory.

## 2. Recurrent architecture

```
h0      = E(V, Q)                 # prelude: early decoder blocks (non-recurrent)
h_{t+1} = F_θ(h_t, V, Q)          # shared core: a contiguous group of middle blocks, θ shared over t
y       = Out(h_T)                # coda: remaining decoder blocks + LM head (non-recurrent)
```

- Fixed depths: **R ∈ {1, 2, 4, 8}**. R=16 only as an exploratory saturation/degradation probe.
- Keep non-recurrent prelude and output layers around the shared core.
- Unique parameter count stays ~constant across R (plus the tiny halting head); effective depth grows with R.

## 3. Adaptive halting

- After pass t: `p_t = sigmoid(g(h_t))`, `g` lightweight (e.g. pooled hidden state → small MLP).
- Inference stops when `p_t > τ` or `t = R_max`.
- Loss: `L = L_QA + λ · L_cost`, where `L_cost` penalises **expected** recurrent depth (so it must be differentiable through the halting distribution, e.g. ACT/PonderNet-style expected-steps).
- Optional `L_refine`: push later states to improve uncertain predictions rather than repeat computation. Keep it as an **ablation** unless it gives a consistent gain.
- Sweep λ (compute–quality trade-off) and τ (operating points on the Pareto curve).

## 4. Baselines and controls

1. Original VLM, no recurrence.
2. Fixed recurrent depth R = 1, 2, 4, 8.
3. **Random-depth allocation matched to the adaptive model's average loops.** ← critical
4. Confidence / entropy-based early stopping (no learned halting).
5. Learned adaptive halting.
6. Learned adaptive halting + compute regularisation.
7. Parameter-matched non-recurrent control (where feasible).
8. **Compute-matched fixed-depth control** (where feasible). ← critical

3 and 8 separate "smart allocation" from "more average compute". Never drop them from a claim about adaptivity.

## 5. Ablations

- No recurrence vs fixed recurrence.
- Adaptive stopping without vs with compute penalty.
- Entropy stopping vs learned halting.
- Random-depth compute-matched allocation.
- Recurrent-core placement (which block range).
- R_max = 4 vs 8.
- λ values.
- Optional: decoder-only recurrence vs recurrence that also includes multimodal fusion layers.

## 6. Open design decisions — raise these with the user

The proposal does not pin these down; each one changes code and FLOP accounting, so ask rather than assume, and record the choice once made (e.g. in a project notes file or memory).

- **What "R=1" means.** If the core is the original middle blocks run once, R=1 equals the unmodified model (before any fine-tuning). If the core was trained/compressed, R=1 differs from "Original VLM". Keep the two baselines distinct in tables.
- **Training regime.** Pretrained layers looped without training usually degrade (hidden-state distribution shift). Decide: full fine-tune of the core, LoRA on the core, input-injection / residual mixing (`h_{t+1} = F(h_t + W·h0)`), per-iteration embeddings, or a norm/gate on the loop. This is likely the first thing P1 needs.
- **Granularity of depth.** Per-sample depth decided at prefill (simplest, matches the proposal's "how many passes per input") vs per-token depth during decoding. Answers are short, so per-sample at prefill is the natural default — confirm.
- **KV cache under recurrence.** Each recurrent pass over the same layers produces its own K/V; decide whether decoding steps rerun all R passes (cache per pass) or reuse the prefill-chosen depth. This dominates memory and latency numbers.
- **FLOP accounting.** Vision encoder cost is fixed per image and image tokens dominate sequence length in Qwen2.5-VL, so relative FLOPs depend heavily on resolution / #image tokens. Report how FLOPs were counted (prefill vs decode, encoder included or not) and keep image resolution fixed (`min_pixels`/`max_pixels`) across methods.
- **Halting signal input.** Pooled over all tokens, over question tokens only, or the last token.
- **Prediction readout per pass** (needed for trajectory analysis §9.4): applying the coda + LM head after each pass — define this so Accuracy@R is computable.
