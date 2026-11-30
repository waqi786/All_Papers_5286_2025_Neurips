# Paper-intrusion test with text descriptions for every method (full 5,286 papers)

Qwen2.5-7B-Instruct (greedy) finds the intruder among 5 papers (4 from one cluster + 1 from another). Chance = 0.20.
Same items in every condition. Levels L3-L10, up to 30 clusters per level, 4 items per cluster.
8880 prompts, 0 unparsed (counted wrong). Cached descriptions verified for 40/40 partitions (check run in job 22427886: the rebuilt partitions reproduce the stored metric exactly).

## Accuracy over all levels (95% bootstrap CI)

| Method | Papers only | With LLM description (same for all methods) | With the tree's own summary (reference) | Gain from LLM description |
|---|---|---|---|---|
| Old tree (a=1) | 0.436 [0.400, 0.472] | 0.626 [0.592, 0.662] | 0.658 [0.623, 0.692] | +0.189 |
| New tree (a=0.5) | 0.484 [0.447, 0.519] | 0.697 [0.665, 0.731] | 0.693 [0.659, 0.727] | +0.214 |
| k-means | 0.578 [0.541, 0.615] | 0.784 [0.753, 0.814] | - | +0.205 |
| Balanced k-means | 0.554 [0.519, 0.588] | 0.759 [0.728, 0.789] | - | +0.205 |
| Ward | 0.572 [0.532, 0.607] | 0.793 [0.764, 0.822] | - | +0.222 |

## Papers only: accuracy per level

| Level (K) | Old tree (a=1) | New tree (a=0.5) | k-means | Balanced k-means | Ward |
|---|---|---|---|---|---|
| L3 (660) | 0.633 | 0.650 | 0.617 | 0.642 | **0.683** |
| L4 (330) | 0.633 | 0.617 | 0.600 | **0.708** | 0.700 |
| L5 (165) | 0.383 | 0.525 | **0.658** | 0.633 | 0.625 |
| L6 (82) | 0.417 | 0.450 | **0.542** | 0.500 | 0.542 |
| L7 (41) | 0.250 | 0.392 | **0.567** | 0.467 | 0.500 |
| L8 (20) | 0.388 | 0.325 | **0.537** | 0.487 | 0.438 |
| L9 (10) | 0.275 | 0.300 | **0.400** | 0.300 | 0.400 |
| L10 (5) | 0.150 | 0.200 | **0.550** | 0.250 | 0.300 |

## With LLM description (same for all methods): accuracy per level

| Level (K) | Old tree (a=1) | New tree (a=0.5) | k-means | Balanced k-means | Ward |
|---|---|---|---|---|---|
| L3 (660) | 0.933 | 0.933 | 0.900 | 0.867 | **0.942** |
| L4 (330) | **0.858** | 0.850 | 0.833 | 0.858 | 0.858 |
| L5 (165) | 0.617 | 0.717 | **0.867** | 0.825 | 0.867 |
| L6 (82) | 0.575 | 0.667 | 0.758 | 0.742 | **0.767** |
| L7 (41) | 0.400 | 0.567 | **0.800** | 0.708 | 0.675 |
| L8 (20) | 0.438 | 0.500 | 0.525 | 0.575 | **0.650** |
| L9 (10) | 0.425 | 0.550 | 0.700 | 0.650 | **0.800** |
| L10 (5) | 0.250 | 0.300 | **0.550** | 0.500 | 0.500 |

## With the tree's own summary (reference): accuracy per level

| Level (K) | Old tree (a=1) | New tree (a=0.5) |
|---|---|---|
| L3 (660) | 0.858 | **0.900** |
| L4 (330) | **0.850** | 0.800 |
| L5 (165) | 0.642 | **0.758** |
| L6 (82) | **0.658** | 0.650 |
| L7 (41) | 0.492 | **0.583** |
| L8 (20) | 0.500 | **0.562** |
| L9 (10) | **0.550** | 0.525 |
| L10 (5) | **0.250** | 0.200 |

