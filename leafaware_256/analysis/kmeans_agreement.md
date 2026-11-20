# Direct agreement between tree levels and k-means / Ward / balanced k-means

Check: 147 eta^2 values (all baselines and all tree levels) were re-computed here and compared with analysis/results.json.
145 match exactly (max difference 0.0e+00). The 2 that differ are all at level 1 of seed 3
(k-means with K=128 and the balanced k-means built from it): with 128 clusters on 256 papers, tiny floating-point
differences between machines change a few assignments. Level 1 is therefore left out below. This loses nothing,
because level 1 is identical for all trees of a seed by design. All tree partitions and all baselines at levels 2-7 match exactly.

ARI = adjusted Rand index (0 = chance agreement, 1 = identical partitions). NMI = normalized mutual information.
Reference rows: k-means vs Ward, and k-means vs k-means with 5 other random starts (how much k-means agrees with itself).

## ARI with k-means (mean over 3 seeds)

| Level (K) | tree a=1 (old) | tree a=0.5 (new) | tree adaptive a | k-means vs Ward | k-means vs itself |
|---|---|---|---|---|---|
| L2 (64) | 0.2715 | 0.2988 | 0.2833 | 0.4466 | 0.4169 |
| L3 (32) | 0.2334 | 0.2724 | 0.2558 | 0.3714 | 0.3717 |
| L4 (16) | 0.2049 | 0.2656 | 0.2250 | 0.3826 | 0.3747 |
| L5 (8) | 0.2269 | 0.2814 | 0.2014 | 0.4191 | 0.4567 |
| L6 (4) | 0.2236 | 0.2685 | 0.2736 | 0.4601 | 0.7026 |
| L7 (2) | 0.2016 | 0.1286 | 0.1886 | 0.4052 | 0.7313 |

## ARI with balanced k-means (mean over 3 seeds)

| Level (K) | tree a=1 (old) | tree a=0.5 (new) | tree adaptive a | k-means vs Ward | k-means vs itself |
|---|---|---|---|---|---|
| L2 (64) | 0.2507 | 0.2903 | 0.2639 | 0.4466 | 0.4169 |
| L3 (32) | 0.2051 | 0.2579 | 0.2292 | 0.3714 | 0.3717 |
| L4 (16) | 0.1745 | 0.2446 | 0.2087 | 0.3826 | 0.3747 |
| L5 (8) | 0.2022 | 0.2501 | 0.1694 | 0.4191 | 0.4567 |
| L6 (4) | 0.2082 | 0.2405 | 0.2397 | 0.4601 | 0.7026 |
| L7 (2) | 0.1386 | 0.0871 | 0.0141 | 0.4052 | 0.7313 |

## ARI with Ward (mean over 3 seeds)

| Level (K) | tree a=1 (old) | tree a=0.5 (new) | tree adaptive a | k-means vs Ward | k-means vs itself |
|---|---|---|---|---|---|
| L2 (64) | 0.3536 | 0.3975 | 0.3602 | 0.4466 | 0.4169 |
| L3 (32) | 0.2959 | 0.3544 | 0.3234 | 0.3714 | 0.3717 |
| L4 (16) | 0.2480 | 0.3255 | 0.2692 | 0.3826 | 0.3747 |
| L5 (8) | 0.2469 | 0.3078 | 0.2349 | 0.4191 | 0.4567 |
| L6 (4) | 0.1789 | 0.2540 | 0.2359 | 0.4601 | 0.7026 |
| L7 (2) | 0.0978 | 0.1058 | 0.1231 | 0.4052 | 0.7313 |

## NMI with k-means (mean over 3 seeds)

| Level (K) | tree a=1 (old) | tree a=0.5 (new) | tree adaptive a | k-means vs Ward | k-means vs itself |
|---|---|---|---|---|---|
| L2 (64) | 0.7894 | 0.7989 | 0.7928 | 0.8363 | 0.8221 |
| L3 (32) | 0.6436 | 0.6692 | 0.6536 | 0.7244 | 0.7090 |
| L4 (16) | 0.4869 | 0.5478 | 0.5017 | 0.6189 | 0.6147 |
| L5 (8) | 0.3828 | 0.4396 | 0.3471 | 0.5554 | 0.5934 |
| L6 (4) | 0.2527 | 0.3265 | 0.2994 | 0.4910 | 0.7057 |
| L7 (2) | 0.2030 | 0.1414 | 0.1791 | 0.4257 | 0.7123 |

## NMI with balanced k-means (mean over 3 seeds)

| Level (K) | tree a=1 (old) | tree a=0.5 (new) | tree adaptive a | k-means vs Ward | k-means vs itself |
|---|---|---|---|---|---|
| L2 (64) | 0.7797 | 0.7913 | 0.7843 | 0.8363 | 0.8221 |
| L3 (32) | 0.6237 | 0.6542 | 0.6357 | 0.7244 | 0.7090 |
| L4 (16) | 0.4517 | 0.5144 | 0.4756 | 0.6189 | 0.6147 |
| L5 (8) | 0.3346 | 0.3881 | 0.3028 | 0.5554 | 0.5934 |
| L6 (4) | 0.2314 | 0.2852 | 0.2616 | 0.4910 | 0.7057 |
| L7 (2) | 0.1055 | 0.0686 | 0.0130 | 0.4257 | 0.7123 |

## NMI with Ward (mean over 3 seeds)

| Level (K) | tree a=1 (old) | tree a=0.5 (new) | tree adaptive a | k-means vs Ward | k-means vs itself |
|---|---|---|---|---|---|
| L2 (64) | 0.8258 | 0.8402 | 0.8277 | 0.8363 | 0.8221 |
| L3 (32) | 0.6965 | 0.7333 | 0.7120 | 0.7244 | 0.7090 |
| L4 (16) | 0.5467 | 0.6109 | 0.5544 | 0.6189 | 0.6147 |
| L5 (8) | 0.4012 | 0.4778 | 0.3975 | 0.5554 | 0.5934 |
| L6 (4) | 0.2412 | 0.3428 | 0.3040 | 0.4910 | 0.7057 |
| L7 (2) | 0.1217 | 0.1229 | 0.1477 | 0.4257 | 0.7123 |

## How often the new tree agrees more with the baseline than the old tree (3 seeds x levels 2-7 = 18)

| Tree | vs k-means ARI | vs k-means NMI | vs balanced ARI | vs balanced NMI | vs Ward ARI | vs Ward NMI |
|---|---|---|---|---|---|---|
| tree a=0.5 (new) > old | 14/18 | 16/18 | 15/18 | 16/18 | 14/18 | 16/18 |
| tree adaptive a > old | 11/18 | 9/18 | 10/18 | 11/18 | 11/18 | 13/18 |

Paired Wilcoxon test, new tree minus old tree, 18 pairs (levels are nested, so only a rough guide):

| Tree | measure | new higher | mean difference | p |
|---|---|---|---|---|
| tree a=0.5 (new) | ARI with k-means | 14/18 | +0.0256 | 0.0139 |
| tree a=0.5 (new) | NMI with k-means | 16/18 | +0.0275 | 0.0090 |
| tree a=0.5 (new) | ARI with balanced k-means | 15/18 | +0.0318 | 0.0278 |
| tree a=0.5 (new) | NMI with balanced k-means | 16/18 | +0.0292 | 0.0159 |
| tree a=0.5 (new) | ARI with Ward | 14/18 | +0.0540 | 0.0056 |
| tree a=0.5 (new) | NMI with Ward | 16/18 | +0.0492 | 0.0036 |
| tree adaptive a | ARI with k-means | 11/18 | +0.0110 | 0.4423 |
| tree adaptive a | NMI with k-means | 9/18 | +0.0026 | 0.7987 |
| tree adaptive a | ARI with balanced k-means | 10/18 | -0.0091 | 0.9661 |
| tree adaptive a | NMI with balanced k-means | 11/18 | -0.0089 | 0.8650 |
| tree adaptive a | ARI with Ward | 11/18 | +0.0209 | 0.0929 |
| tree adaptive a | NMI with Ward | 13/18 | +0.0184 | 0.0539 |

## Seed 1 alpha sweep: agreement with k-means (mean over levels 2-6)

| alpha | ARI with k-means | NMI with k-means | ARI with balanced k-means |
|---|---|---|---|
| 1 | 0.2325 | 0.5056 | 0.2071 |
| 0.75 | 0.2292 | 0.5043 | 0.2280 |
| 0.5 | 0.2631 | 0.5503 | 0.2388 |
| 0.25 | 0.3111 | 0.5777 | 0.2798 |
| 0 | 0.2898 | 0.5642 | 0.2662 |
| adaptive | 0.2217 | 0.4939 | 0.2023 |

