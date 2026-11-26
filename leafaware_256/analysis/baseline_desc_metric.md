# Prof. Chang's metric for k-means, balanced k-means, Ward and both trees (256-paper subsets)

Metric = mean over clusters c of sum_g p(g|c) cos(desc_c, name_g); g = the 13 OpenReview primary areas.
Every cluster of every method is described the same way: Qwen2.5-7B-Instruct (greedy) reads the 20 member papers
closest to the cluster centroid and writes a 2-3 sentence topic description. Embeddings: all-mpnet-base-v2.
Same number of clusters K for every method. Mean over 3 seeds (sd in brackets). Best per row in bold.

## Prof. Chang's metric (higher is better)

| Level (K) | tree a=1 (old) | tree a=0.5 (new) | k-means | balanced k-means | Ward |
|---|---|---|---|---|---|
| L2 (64) | 0.2372 (0.0045) | 0.2371 (0.0030) | 0.2228 (0.0081) | **0.2447** (0.0068) | 0.2205 (0.0037) |
| L3 (32) | 0.2453 (0.0012) | 0.2447 (0.0077) | 0.2369 (0.0167) | **0.2455** (0.0084) | 0.2313 (0.0064) |
| L4 (16) | 0.2574 (0.0161) | 0.2528 (0.0175) | 0.2398 (0.0148) | **0.2578** (0.0075) | 0.2468 (0.0153) |
| L5 (8) | 0.2415 (0.0089) | 0.2447 (0.0141) | 0.2560 (0.0163) | 0.2500 (0.0131) | **0.2584** (0.0318) |
| L6 (4) | 0.2520 (0.0138) | 0.2520 (0.0181) | 0.2485 (0.0034) | 0.2468 (0.0091) | **0.2621** (0.0261) |

## Same with descriptions shuffled among the clusters of the level (chance level)

| Level (K) | tree a=1 (old) | tree a=0.5 (new) | k-means | balanced k-means | Ward |
|---|---|---|---|---|---|
| L2 (64) | 0.1941 | 0.1909 | 0.1738 | **0.2028** | 0.1722 |
| L3 (32) | 0.2060 | 0.2023 | 0.1898 | **0.2068** | 0.1911 |
| L4 (16) | 0.2250 | 0.2215 | 0.1971 | **0.2252** | 0.2066 |
| L5 (8) | 0.2160 | 0.2166 | 0.2229 | 0.2240 | **0.2259** |
| L6 (4) | **0.2505** | 0.2355 | 0.2325 | 0.2356 | 0.2324 |

## Metric minus shuffled (how much better the description fits its own cluster than a random one)

| Level (K) | tree a=1 (old) | tree a=0.5 (new) | k-means | balanced k-means | Ward |
|---|---|---|---|---|---|
| L2 (64) | 0.0431 (0.0021) | 0.0461 (0.0031) | **0.0491** (0.0045) | 0.0419 (0.0041) | 0.0483 (0.0030) |
| L3 (32) | 0.0393 (0.0027) | 0.0423 (0.0043) | **0.0471** (0.0033) | 0.0387 (0.0058) | 0.0402 (0.0038) |
| L4 (16) | 0.0324 (0.0074) | 0.0314 (0.0044) | **0.0427** (0.0043) | 0.0326 (0.0041) | 0.0402 (0.0072) |
| L5 (8) | 0.0256 (0.0050) | 0.0281 (0.0037) | **0.0331** (0.0053) | 0.0259 (0.0031) | 0.0325 (0.0124) |
| L6 (4) | 0.0015 (0.0036) | 0.0165 (0.0068) | 0.0159 (0.0096) | 0.0112 (0.0074) | **0.0297** (0.0009) |

## Contrastive: right areas minus all areas

| Level (K) | tree a=1 (old) | tree a=0.5 (new) | k-means | balanced k-means | Ward |
|---|---|---|---|---|---|
| L2 (64) | 0.0773 (0.0078) | **0.0800** (0.0080) | 0.0657 (0.0056) | 0.0770 (0.0082) | 0.0656 (0.0034) |
| L3 (32) | 0.0763 (0.0052) | **0.0779** (0.0074) | 0.0717 (0.0110) | 0.0759 (0.0094) | 0.0680 (0.0102) |
| L4 (16) | **0.0729** (0.0146) | 0.0712 (0.0133) | 0.0682 (0.0134) | 0.0719 (0.0104) | 0.0714 (0.0112) |
| L5 (8) | 0.0652 (0.0128) | 0.0652 (0.0113) | 0.0694 (0.0117) | 0.0636 (0.0111) | **0.0753** (0.0267) |
| L6 (4) | 0.0483 (0.0142) | 0.0619 (0.0078) | 0.0561 (0.0059) | 0.0490 (0.0197) | **0.0654** (0.0121) |

## Top-1: closest area name = majority area of the cluster

| Level (K) | tree a=1 (old) | tree a=0.5 (new) | k-means | balanced k-means | Ward |
|---|---|---|---|---|---|
| L2 (64) | 0.3490 | 0.3646 | **0.3906** | 0.3906 | 0.3229 |
| L3 (32) | 0.4062 | 0.4062 | 0.3438 | **0.4167** | 0.3750 |
| L4 (16) | **0.5417** | 0.5208 | 0.4167 | 0.4375 | 0.3542 |
| L5 (8) | 0.4583 | **0.5833** | 0.3750 | 0.4167 | 0.4167 |
| L6 (4) | 0.3333 | **0.5000** | 0.4167 | 0.4167 | 0.5000 |

## Average over levels L2-L6 (Prof. Chang's metric)

| tree a=1 (old) | tree a=0.5 (new) | k-means | balanced k-means | Ward |
|---|---|---|---|---|
| 0.2467 | 0.2463 | 0.2408 | 0.2490 | 0.2438 |

## Reference (not the same description method)

Trees with their OWN hierarchical node summaries, and every method with the central-paper rule (description = the paper closest to the centroid).

| Level (K) | old tree, own summaries | new tree, own summaries | tree a=1 (old), central paper | tree a=0.5 (new), central paper | k-means, central paper | balanced k-means, central paper | Ward, central paper |
|---|---|---|---|---|---|---|---|
| L2 (64) | 0.2331 | 0.2359 | 0.2089 | 0.2142 | 0.1951 | 0.2052 | 0.1972 |
| L3 (32) | 0.2398 | 0.2450 | 0.2104 | 0.2106 | 0.2016 | 0.2114 | 0.2026 |
| L4 (16) | 0.2513 | 0.2575 | 0.2101 | 0.2077 | 0.1983 | 0.2047 | 0.2067 |
| L5 (8) | 0.2417 | 0.2581 | 0.2048 | 0.1985 | 0.2083 | 0.2102 | 0.2134 |
| L6 (4) | 0.2431 | 0.2761 | 0.1936 | 0.2007 | 0.2204 | 0.2179 | 0.2110 |

## Example descriptions (seed 1, level 4, cluster 0 of each method)

- **tree a=1 (old):** This group of research papers focuses on advanced methods for causal discovery, time series forecasting, and generative models, particularly in the context of real-world applications such as healthcare, finance, and reinforcement learning. The papers explore techniques for improving model interpretability, handling dynamic causality, and leveraging generative models for forecasting and planning.
- **tree a=0.5 (new):** This group of research papers focuses on developing advanced methods for causal discovery and inference in complex systems, including time series analysis, brain network modeling, and protein structure prediction, with a particular emphasis on capturing dynamic and high-order dependencies. The papers also address the challenges of robust causal effect estimation in extreme or less frequently observed scenarios.
- **k-means:** This group of papers focuses on various aspects of decision-making under uncertainty, particularly in the context of bandits and reinforcement learning, with a emphasis on regret minimization, robustness to noise and interference, and handling of dynamic environments.
- **balanced k-means:** The common research topic of this group is the development and analysis of advanced algorithms and methods for decision-making under uncertainty, including reinforcement learning, bandit algorithms, and predictive modeling, with a focus on handling complex environments, large-scale data, and strategic interactions.
- **Ward:** The common research topic of this group is robust and efficient learning methods under various challenging conditions, including distribution shifts, heterogeneous corruptions, and limited data, with a focus on developing algorithms and theoretical guarantees for prediction, estimation, and inference tasks.
