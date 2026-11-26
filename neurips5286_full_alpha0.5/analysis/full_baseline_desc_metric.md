# Prof. Chang's metric for k-means, balanced k-means, Ward and both trees (full 5,286 papers)

Metric = mean over clusters c of sum_g p(g|c) cos(desc_c, name_g); g = the 13 OpenReview primary areas.
Every cluster of every method is described the same way: Qwen2.5-7B-Instruct (greedy) reads the 20 member papers
closest to the cluster centroid and writes a 2-3 sentence topic description. Embeddings: all-mpnet-base-v2.
Same number of clusters K for every method (K of the old tree). Best per row in bold.

## Prof. Chang's metric (higher is better)

| Level (K) | tree a=1 (old) | tree a=0.5 (new) | k-means | balanced k-means | Ward |
|---|---|---|---|---|---|
| L3 (660) | 0.2310 | 0.2343 | 0.2327 | **0.2366** | 0.2310 |
| L4 (330) | 0.2414 | 0.2447 | 0.2392 | **0.2493** | 0.2323 |
| L5 (165) | 0.2354 | 0.2393 | **0.2422** | 0.2417 | 0.2372 |
| L6 (82) | **0.2398** | 0.2347 | 0.2377 | 0.2397 | 0.2365 |
| L7 (41) | 0.2422 | 0.2456 | **0.2482** | 0.2480 | 0.2381 |
| L8 (20) | 0.2510 | 0.2483 | 0.2598 | 0.2484 | **0.2618** |
| L9 (10) | 0.2376 | **0.2639** | 0.2435 | 0.2343 | 0.2607 |
| L10 (5) | 0.2475 | 0.2448 | **0.2827** | 0.2470 | 0.2505 |

## Same with descriptions shuffled among the clusters of the level (chance level)

| Level (K) | tree a=1 (old) | tree a=0.5 (new) | k-means | balanced k-means | Ward |
|---|---|---|---|---|---|
| L3 (660) | 0.1840 | 0.1846 | 0.1766 | **0.1864** | 0.1776 |
| L4 (330) | **0.1983** | 0.1969 | 0.1846 | 0.1977 | 0.1838 |
| L5 (165) | **0.1974** | 0.1947 | 0.1922 | 0.1959 | 0.1927 |
| L6 (82) | **0.2065** | 0.1931 | 0.1902 | 0.1949 | 0.1922 |
| L7 (41) | **0.2103** | 0.2048 | 0.1974 | 0.2017 | 0.1941 |
| L8 (20) | **0.2267** | 0.2131 | 0.2170 | 0.2114 | 0.2173 |
| L9 (10) | 0.2188 | **0.2293** | 0.2120 | 0.2021 | 0.2245 |
| L10 (5) | 0.2302 | 0.2223 | **0.2432** | 0.2253 | 0.2317 |

## Metric minus shuffled (how much better the description fits its own cluster than a random one)

| Level (K) | tree a=1 (old) | tree a=0.5 (new) | k-means | balanced k-means | Ward |
|---|---|---|---|---|---|
| L3 (660) | 0.0470 | 0.0497 | **0.0561** | 0.0502 | 0.0534 |
| L4 (330) | 0.0430 | 0.0478 | **0.0545** | 0.0516 | 0.0485 |
| L5 (165) | 0.0380 | 0.0446 | **0.0500** | 0.0457 | 0.0445 |
| L6 (82) | 0.0333 | 0.0416 | **0.0475** | 0.0448 | 0.0444 |
| L7 (41) | 0.0319 | 0.0408 | **0.0508** | 0.0462 | 0.0441 |
| L8 (20) | 0.0243 | 0.0352 | 0.0428 | 0.0370 | **0.0445** |
| L9 (10) | 0.0188 | 0.0346 | 0.0315 | 0.0322 | **0.0363** |
| L10 (5) | 0.0173 | 0.0226 | **0.0395** | 0.0217 | 0.0188 |

## Contrastive: right areas minus all areas

| Level (K) | tree a=1 (old) | tree a=0.5 (new) | k-means | balanced k-means | Ward |
|---|---|---|---|---|---|
| L3 (660) | 0.0789 | 0.0821 | 0.0803 | **0.0827** | 0.0787 |
| L4 (330) | 0.0766 | 0.0816 | 0.0812 | **0.0861** | 0.0754 |
| L5 (165) | 0.0729 | 0.0776 | **0.0819** | 0.0809 | 0.0758 |
| L6 (82) | 0.0713 | 0.0749 | 0.0790 | **0.0803** | 0.0753 |
| L7 (41) | 0.0709 | 0.0752 | 0.0821 | **0.0823** | 0.0776 |
| L8 (20) | 0.0688 | 0.0766 | 0.0830 | 0.0761 | **0.0865** |
| L9 (10) | 0.0582 | 0.0764 | 0.0736 | 0.0710 | **0.0818** |
| L10 (5) | 0.0635 | 0.0629 | **0.0744** | 0.0516 | 0.0641 |

## Top-1: closest area name = majority area of the cluster

| Level (K) | tree a=1 (old) | tree a=0.5 (new) | k-means | balanced k-means | Ward |
|---|---|---|---|---|---|
| L3 (660) | **0.4045** | 0.3894 | 0.3803 | 0.4045 | 0.3455 |
| L4 (330) | 0.3939 | **0.4061** | 0.3364 | 0.3697 | 0.3545 |
| L5 (165) | 0.3697 | **0.3939** | 0.3939 | 0.3818 | 0.3455 |
| L6 (82) | 0.3659 | **0.4634** | 0.4024 | 0.4268 | 0.3537 |
| L7 (41) | 0.3415 | 0.3902 | **0.4390** | 0.3415 | 0.3415 |
| L8 (20) | 0.4000 | **0.5500** | 0.3500 | 0.3500 | 0.4500 |
| L9 (10) | **0.7000** | 0.5000 | 0.5000 | 0.6000 | 0.6000 |
| L10 (5) | 0.2000 | **0.6000** | 0.2000 | 0.2000 | 0.4000 |

## Average over levels L3-L10 (Prof. Chang's metric)

| tree a=1 (old) | tree a=0.5 (new) | k-means | balanced k-means | Ward |
|---|---|---|---|---|
| 0.2407 | 0.2445 | 0.2482 | 0.2431 | 0.2435 |

## Reference (not the same description method)

Trees with their OWN hierarchical node summaries, and every method with the central-paper rule (description = the paper closest to the centroid).

| Level (K) | old tree, own summaries | new tree, own summaries | tree a=1 (old), central paper | tree a=0.5 (new), central paper | k-means, central paper | balanced k-means, central paper | Ward, central paper |
|---|---|---|---|---|---|---|---|
| L3 (660) | 0.2284 | 0.2296 | 0.2097 | 0.2143 | 0.2089 | 0.2160 | 0.2078 |
| L4 (330) | 0.2305 | 0.2362 | 0.2062 | 0.2104 | 0.2104 | 0.2147 | 0.2034 |
| L5 (165) | 0.2352 | 0.2418 | 0.2055 | 0.2112 | 0.2120 | 0.2153 | 0.2071 |
| L6 (82) | 0.2406 | 0.2490 | 0.2084 | 0.2107 | 0.2092 | 0.2153 | 0.2100 |
| L7 (41) | 0.2507 | 0.2547 | 0.2093 | 0.2151 | 0.2125 | 0.2153 | 0.2049 |
| L8 (20) | 0.2508 | 0.2583 | 0.2124 | 0.2123 | 0.2229 | 0.2103 | 0.2243 |
| L9 (10) | 0.2578 | 0.2469 | 0.2158 | 0.2258 | 0.2073 | 0.2112 | 0.2199 |
| L10 (5) | 0.2617 | 0.2475 | 0.1947 | 0.2159 | 0.2284 | 0.2043 | 0.2212 |

## Example descriptions (level 6, cluster 0 of each method)

- **tree a=1 (old):** The common research topic of this group is the development and improvement of methods for understanding, quantifying, and optimizing the impact of training data and model behavior in machine learning and deep learning systems, with a focus on computational efficiency, uncertainty quantification, and data selection.
- **tree a=0.5 (new):** The common research topic of this group is parameter-efficient fine-tuning and optimization techniques for large pretrained models, focusing on methods to reduce computational and storage costs while maintaining or improving model performance. These techniques include various approaches to low-rank adaptation, gradient scaling, and specialized optimizers designed for efficient fine-tuning.
- **k-means:** The common research topic of this group is online learning and decision-making in strategic settings, including dynamic resource allocation, online bidding, strategic classification, and pricing mechanisms, with a focus on developing algorithms that can handle strategic behavior, learning from data, and achieving optimal or near-optimal performance in various economic and game-theoretic contexts.
- **balanced k-means:** The common research topic of this group is online learning and decision-making under strategic and stochastic environments, with a focus on developing algorithms that achieve optimal or near-optimal performance in various applications such as online bidding, dynamic pricing, and game theory. These studies often incorporate elements of regret minimization, last-iterate convergence, and the impact of strategic behavior and noise on learning outcomes.
- **Ward:** This group of research papers focuses on advancing the application of deep learning and multimodal models in medical imaging and clinical diagnosis, particularly in areas such as whole slide image analysis, disease progression modeling, and clinical risk prediction, with an emphasis on developing scalable, interpretable, and domain-specific foundation models.
