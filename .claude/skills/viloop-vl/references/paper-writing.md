# Writing the ICDAR 2027 paper

## Target story (from proposal §12)

Current VLMs spend about the same neural computation on easy and difficult multimodal inputs. ViLoop-VL reuses shared reasoning layers and adjusts recurrent depth per input. On Vietnamese multimodal QA we test whether simple extraction needs little recurrent computation while chart, diagram, numerical, multi-image and cross-modal reasoning benefit from deeper processing — and whether the adaptive model approaches high fixed-depth quality at substantially lower average compute.

Broader message if Findings 1–3 hold: **multimodal reasoning depth should be allocated according to input difficulty, not fixed uniformly across samples.**

## Expected contributions (draft wording)

1. A recurrent-depth VLM framework for Vietnamese multimodal reasoning that increases effective reasoning depth without proportionally increasing unique parameters.
2. An adaptive halting mechanism that allocates inference computation according to multimodal reasoning difficulty.
3. A controlled compute–quality study across Vietnamese benchmarks spanning scientific diagrams, tables, charts, infographics, scene text, natural images and cross-image reasoning.
4. A depth-wise interpretability analysis: which visual questions need deeper computation and how predictions evolve across passes.

Only claim what the experiments actually support; downgrade a contribution's wording if its finding is weak.

## Suggested section skeleton

1. Introduction — uniform-compute problem; low-resource Vietnamese + document tasks; recurrent depth as alternative to more parameters; RQs; contributions.
2. Related work — Vietnamese multimodal/document VQA benchmarks; document VLMs; looped/recurrent-depth Transformers; adaptive computation (ACT, PonderNet, early exit); test-time compute scaling.
3. Method — backbone and frozen parts; prelude/core/coda; halting head; loss; inference.
4. Experimental setup — benchmarks + metrics; baselines incl. random-depth and compute-matched controls; efficiency protocol; implementation details.
5. Results — main table (quality + avg loops + relative FLOPs), Pareto frontier.
6. Analysis — difficulty vs depth; category Δ_R; trajectories; document complexity vs depth (ViInfographicVQA single- vs multi-image gets the most space).
7. Ablations.
8. Limitations and conclusion.

Space priority: ViInfographicVQA analysis > ImageVMMU > ViTextVQA > OpenViVQA.

## Main results table shape

| Method | Avg. loops | ImageVMMU (Acc) | ViInfographicVQA (ANLS) | ViTextVQA | Rel. FLOPs | Latency |
|---|---|---|---|---|---|---|

Rows: Original, Fixed R=1/2/4/8, Random-depth (matched), Entropy stop, Learned halting, Learned halting + cost, Compute-matched control. Add CIs or ± where available.

The numbers in the proposal's §12 table are illustrative — use `\todo{}` placeholders until real results exist.

## Writing guidance

- Position as *adaptive recurrent multimodal computation*; the Vietnamese setting is the testbed and a strength (low-resource, document-heavy), not the whole contribution.
- Pre-empt reviewer objections in the text: "is it just more compute?" (random-depth + compute-matched controls), "is it perception?" (frozen encoder), "is the halting meaningful?" (difficulty and complexity correlations), "does it generalise?" (OpenViVQA, 7B).
- Report negative or mixed results honestly (e.g. degradation at R=16, Correct→Wrong flips) — they strengthen the analysis.
- Check the ICDAR 2027 CfP for template (ICDAR has used Springer LNCS), page limit, anonymity rules and deadlines before drafting to length.
- Citations: only cite papers you can verify; never fabricate bib entries. Mark uncertain references with `\todo{verify}`.
