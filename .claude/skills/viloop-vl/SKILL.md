---
name: viloop-vl
description: Project context and working rules for ViLoop-VL, the user's ICDAR 2027 paper on adaptive recurrent-depth scaling for Vietnamese multimodal / document reasoning (Qwen2.5-VL backbone, shared recurrent decoder core, learned halting, benchmarks ImageVMMU, ViInfographicVQA, ViTextVQA, OpenViVQA). Use this skill for ANY work in the ICDAR 2027 project — writing or editing paper sections, designing or coding the recurrent model / halting head, planning or running experiments, choosing baselines and ablations, computing metrics (ANLS, accuracy, FLOPs, E[R]), analysing results, making figures/tables, or answering questions about the proposal — even if the user only says "the paper", "the model", "loop", "halting", "R=4", or names one of the benchmarks without mentioning ViLoop-VL.
---

# ViLoop-VL — ICDAR 2027 project skill

The user is writing an ICDAR 2027 paper from the proposal `docs/proposal/ViLoop_VL_Adaptive_Recurrent_Proposal.pdf`. Project layout is described in `README.md`; log design choices in `docs/decisions.md` and every run in `docs/experiments.md`. The user's local machine has only a 2 GB GPU (MX150), so model runs happen on the lab server with an **RTX 5080 (16 GB, Blackwell sm_120, needs torch built for CUDA 12.8+)** — keep scripts portable, resumable, and runnable from the CLI. Budget memory for 16 GB: 3B bf16 inference fits comfortably; training the looped core at high R will need LoRA / gradient checkpointing; Qwen2.5-VL-7B in bf16 (~16.6 GB weights) does not fit without quantisation or a bigger GPU (matters for P5). This skill condenses that proposal into the things you need to keep consistent across sessions. The user usually writes in Vietnamese: reply in Vietnamese, but write paper text, code, comments and figure labels in English.

## The idea in one paragraph

VLMs spend the same compute on easy and hard inputs. ViLoop-VL takes Qwen2.5-VL-3B-Instruct, keeps the vision encoder and merger frozen, and turns a **middle group of decoder blocks into a shared recurrent core** applied R times: `h0 = E(V,Q)`, `h_{t+1} = F_θ(h_t, V, Q)` with θ shared, wrapped by non-recurrent prelude and output layers. A lightweight **halting head** `p_t = sigmoid(g(h_t))` stops when `p_t > τ` or `t = R_max`, trained with `L = L_QA + λ·L_cost` (L_cost penalises expected depth; `L_refine` is an optional ablation only). The claim: hard Vietnamese multimodal questions (charts, diagrams, numerical, multi-hop, multi-image) benefit disproportionately from extra loops, so adaptive depth can match fixed R=8 quality at roughly R=4 compute.

## Research questions (keep every experiment traceable to one)

- **RQ1 recurrent-depth effectiveness** — quality vs unique params and vs inference FLOPs.
- **RQ2 difficulty** — which question types gain most from more loops (expect small for extraction/recognition, large for chart/table, diagrams, multi-hop, numeric, cross-image, spatial).
- **RQ3 adaptive computation** — Quality_adaptive ≈ Quality_Rmax with E[R_adaptive] ≪ R_max.
- **RQ4 complexity ↔ compute** — does chosen depth correlate with OCR density, #visual elements, question length, multi-image, category, baseline difficulty.

Success = three findings: (1) recurrent scaling helps under ~fixed params, (2) marginal gain of loops is larger for hard categories, (3) adaptive ≈ best fixed depth at clearly lower loops/FLOPs/latency. Finding 1 alone makes the paper look like "looped Transformer applied to Vietnamese" — so treat 2 and 3 as the real contribution and say so when prioritising work.

## Rules that protect the paper's credibility

These come from the proposal and from what reviewers will attack. Follow them unless the user explicitly decides otherwise.

1. **Positioning**: frame the method as *adaptive recurrent multimodal computation*, never as "applying looped Transformers to Vietnamese".
2. **Compute fairness**: any claim that adaptive depth is "smart" needs the **random-depth control matched to the adaptive model's average loops** and the **compute-matched fixed-depth control**. Without them, gains may just be "more average compute".
3. **Efficiency measurements** use identical hardware, image resolution, batch size, generation settings and max answer length across all methods. Report avg loops, FLOPs/sample, latency, throughput, peak memory.
4. **Attribute gains to reasoning, not perception**: keep the vision encoder and merger unchanged in the main setting; only the decoder core recurs.
5. **Official metrics first**: ImageVMMU accuracy; ViInfographicVQA ANLS; ViTextVQA official metric (+ANLS / normalised EM for cross-benchmark views); OpenViVQA BLEU-1..4, METEOR, ROUGE-L, CIDEr (BERTScore only as a supplement).
6. **Reliability**: bootstrap CIs on benchmark scores; multiple seeds for trainable adaptive parts when feasible.
7. **No invented numbers**: the results table in proposal §12 (45.0/49.0/53.0/55.0, adaptive 54.7 @ 3.6 loops, …) is *illustrative only*. Never put those numbers, or any number not produced by an actual run, into the paper, a table, or a claim. Use clearly marked placeholders (e.g. `\todo{XX.X}`) instead.
8. **Scope discipline**: the core suite is ImageVMMU + ViInfographicVQA + ViTextVQA; OpenViVQA is generalisation; EViQA only if compute allows and must not bloat the conference version. ViInfographicVQA gets the most analysis space — it is the ICDAR-specific heart of the paper.
9. Verify ICDAR 2027 format, page limit and deadlines from https://icdar2027.org/call-for-papers rather than from memory.
10. **Trained baseline (user decision)**: the main comparison is ViLoop-VL vs a **fine-tuned no-recurrence baseline (R=1)** trained with the same data, steps, optimizer and trainable-parameter/LoRA setup. Zero-shot Qwen2.5-VL results are a reference row only, never the baseline a gain is claimed against.

## Experimental phases (where are we?)

| Phase | Experiments | Decision gate |
|---|---|---|
| P1 Feasibility | 3B; fixed R=1/2/4 on small subsets of ImageVMMU + ViInfographicVQA | Does recurrence help at all? |
| P2 Core scaling | Full fixed R=1/2/4/8 on the 3 core benchmarks | Reliable depth–quality curve? |
| P3 Adaptive | Entropy stopping, learned halting, + compute regularisation | Adaptive ≈ high-depth quality, cheaper? |
| P4 Analysis | Difficulty, category, trajectory, complexity | Does depth track reasoning difficulty? |
| P5 Validation | Qwen2.5-VL-7B or extra benchmark | Do findings generalise? |

Before proposing work, figure out (ask, or check the repo/logs) which phase the user is in, and respect the gate: e.g. don't build elaborate halting machinery before P1 shows recurrence helps. If a gate fails, say so plainly and discuss fallbacks rather than pushing forward.

## How to approach common tasks

- **Model / training code** → read `references/method.md` first. It lists the open design decisions (core placement, per-sample vs per-token depth, KV cache under recurrence, what R=1 means) that the proposal leaves unspecified; surface them to the user instead of silently choosing.
- **Evaluation, metrics, analysis scripts, figures** → read `references/benchmarks-and-analysis.md`.
- **Writing paper text, outlines, abstracts, rebuttal-style self-critique** → read `references/paper-writing.md`.
- **Any new experiment** → state which RQ it serves, which baseline/control it needs, and what result would change a decision.

## Resources

- ICDAR 2027 CfP: https://icdar2027.org/call-for-papers
- Qwen2.5-VL-3B-Instruct: https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct
- ImageVMMU / VMMU: https://vmmu-bench.github.io/
- ViInfographicVQA: https://vlai.aivietnam.edu.vn/news/viinfographicvqa-our-paper-has-been-accepted
- ViTextVQA: https://www.sciencedirect.com/science/article/pii/S0957417425044549
- OpenViVQA: https://www.sciencedirect.com/science/article/pii/S1566253523001847
