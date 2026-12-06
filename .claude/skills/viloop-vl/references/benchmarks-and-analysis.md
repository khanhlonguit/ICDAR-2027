# Benchmarks, metrics and analyses

## Contents
1. Benchmark suite
2. Metrics
3. Core analyses (the paper's discussion section)
4. Practical notes

## 1. Benchmark suite

| Benchmark | Role | Main difficulty | Priority |
|---|---|---|---|
| ImageVMMU / VMMU | Main reasoning benchmark | Charts, diagrams, tables, scientific reasoning, IQ, visual grounding | Mandatory |
| ViInfographicVQA | Main ICDAR/document benchmark | OCR, layout, charts, numerical reasoning, multi-image synthesis | Mandatory |
| ViTextVQA | Scene-text / document understanding (low-reasoning-depth condition) | Vietnamese OCR + text grounding | Mandatory |
| OpenViVQA | Generalisation | Open-ended natural-image VQA | Recommended |
| EViQA | Educational visual QA | Textbook figures, diagrams, subject reasoning | Optional, only if compute permits |

**ImageVMMU**: Vietnamese exam-style multimodal questions — Math, Physics, Chemistry, Biology, Geography, Driving tests, IQ. Report overall + per-domain accuracy; when metadata allows, also by visual type (chart, table, diagram, traffic/sign, puzzle/spatial).

**ViInfographicVQA**: categories form a natural difficulty ladder — Image-span → Multi-span → Non-extractive → Multi-image span → Cross-image synthesis → Non-span. Report overall + per-category ANLS. Key expected result: lower average selected depth for direct image-span than for cross-image synthesis.

**ViTextVQA**: follow the official metric; add ANLS / normalised EM for cross-benchmark comparison.

**OpenViVQA**: BLEU-1/2/3/4, METEOR, ROUGE-L, CIDEr; BERTScore only as supplement.

Check each benchmark's official split/protocol (and whether test labels are public) from its paper or repo before writing eval code; do not assume field names or category labels — read them from the data.

## 2. Metrics

**Task quality**: as above. ANLS uses the standard threshold (0.5) unless the benchmark protocol says otherwise — confirm from the benchmark.

**Efficiency** (identical hardware, resolution, batch size, generation settings, max answer length):
- average loops per sample
- FLOPs per sample (state the counting convention)
- wall-clock latency
- throughput (samples/s)
- peak GPU memory

**Adaptive behaviour**:
- distribution P(R=1), …, P(R=R_max)
- E[R]
- mean depth by benchmark, domain, reasoning category

**Reliability**: bootstrap CIs on all benchmark scores; multiple seeds for trainable adaptive components when feasible.

## 3. Core analyses

### 3.1 Quality–compute Pareto frontier
Plot quality vs FLOPs and quality vs latency for original VLM, fixed R, and adaptive ViLoop-VL (several τ/λ operating points). Ideal: adaptive point near R=8 quality at ~R=4 compute.

### 3.2 Difficulty vs recurrent depth
Define empirical difficulty from the baseline: low answer confidence, baseline error, or **minimum fixed R that solves the sample**. Test whether E[R | difficulty] increases monotonically.

### 3.3 Reasoning-category analysis
ImageVMMU: Math, Physics, Chemistry, Biology, Geography, Driving, IQ.
ViInfographicVQA: Image-span, Multi-span, Non-extractive, Multi-image span, Cross-image synthesis, Non-span.
Report `Δ_R = Score(R+1) − Score(R)` per category (with consecutive tested depths, i.e. 1→2→4→8, state that explicitly). Desired story: small gain for direct extraction, larger for cross-modal, numerical, spatial, multi-hop, multi-image.

### 3.4 Prediction refinement across loops
Track predictions after every pass. For MCQ/classification: Accuracy@R, entropy, top-1 margin, flip rate, JS divergence between consecutive output distributions. Trajectory classes: Wrong→Correct, Correct→Correct, Correct→Wrong, Wrong→Wrong. Qualitatively inspect Wrong→Correct samples: real visual reasoning improvement, or just answer-preference shift?

### 3.5 Document complexity vs allocated compute (most ICDAR-specific)
Features: OCR token count, text-box count, #charts/tables, #images, question length, #evidence regions (if annotated). Correlate with selected depth via rank correlation (Spearman/Kendall) or regression. For ViInfographicVQA explicitly compare E[R] for single-image vs multi-image questions.

The headline ICDAR narrative: **document complexity → allocated recurrent depth → answer quality.**

## 4. Practical notes

- Log per-sample: id, benchmark, category/domain, #images, chosen depth, p_t per pass, per-pass prediction, final prediction, score, latency. Every analysis above is a groupby over this log, so design it once.
- Compute OCR-based complexity features with a fixed OCR tool and record its version; the features must not depend on the model being evaluated.
- Figures: Pareto plots, depth histograms per category, Δ_R bar charts, trajectory Sankey/stacked bars, depth-vs-complexity scatter/box plots. Keep fonts readable at LNCS single-column width.
