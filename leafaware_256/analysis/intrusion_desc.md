# Paper-intrusion test with text descriptions for every method (256-paper subsets)

Qwen2.5-7B-Instruct (greedy) finds the intruder among 5 papers (4 from one cluster + 1 from another). Chance = 0.20.
Same items in every condition. Levels L2-L6, seeds 1-3, up to 30 clusters per level, 4 items per cluster.
12576 prompts, 0 unparsed (counted wrong). Cached descriptions verified for 75/75 partitions.

## Accuracy over all levels and seeds (95% bootstrap CI)

| Method | Papers only | With LLM description (same for all methods) | With the tree's own summary (reference) | Gain from LLM description |
|---|---|---|---|---|
| Old tree (a=1) | 0.415 [0.384, 0.444] | 0.758 [0.731, 0.782] | 0.674 [0.645, 0.702] | +0.343 |
| New tree (a=0.5) | 0.475 [0.446, 0.507] | 0.795 [0.770, 0.817] | 0.737 [0.709, 0.765] | +0.319 |
| k-means | 0.472 [0.439, 0.502] | 0.783 [0.758, 0.808] | - | +0.312 |
| Balanced k-means | 0.455 [0.424, 0.484] | 0.776 [0.750, 0.801] | - | +0.321 |
| Ward | 0.500 [0.468, 0.531] | 0.828 [0.805, 0.851] | - | +0.328 |

## Papers only: accuracy per level (mean over seeds)

| Level (K) | Old tree (a=1) | New tree (a=0.5) | k-means | Balanced k-means | Ward |
|---|---|---|---|---|---|
| L2 (64) | 0.544 | **0.586** | 0.548 | 0.522 | 0.578 |
| L3 (32) | 0.411 | 0.464 | 0.503 | 0.433 | **0.506** |
| L4 (16) | 0.323 | **0.443** | 0.394 | 0.443 | 0.410 |
| L5 (8) | 0.229 | 0.302 | 0.281 | 0.375 | **0.458** |
| L6 (4) | 0.208 | 0.208 | **0.375** | 0.312 | 0.312 |

## With LLM description (same for all methods): accuracy per level (mean over seeds)

| Level (K) | Old tree (a=1) | New tree (a=0.5) | k-means | Balanced k-means | Ward |
|---|---|---|---|---|---|
| L2 (64) | 0.936 | **0.944** | 0.872 | 0.917 | 0.900 |
| L3 (32) | 0.806 | 0.817 | 0.812 | 0.775 | **0.898** |
| L4 (16) | 0.578 | 0.714 | **0.723** | 0.677 | 0.707 |
| L5 (8) | 0.438 | 0.531 | 0.583 | 0.573 | **0.656** |
| L6 (4) | 0.417 | 0.354 | 0.562 | 0.521 | **0.583** |

## With the tree's own summary (reference): accuracy per level (mean over seeds)

| Level (K) | Old tree (a=1) | New tree (a=0.5) |
|---|---|---|
| L2 (64) | 0.839 | **0.858** |
| L3 (32) | 0.711 | **0.756** |
| L4 (16) | 0.505 | **0.677** |
| L5 (8) | 0.406 | **0.531** |
| L6 (4) | **0.375** | 0.333 |

