# Option 1 - K-free metric and balanced baselines

5286 papers, 13 NeurIPS primary areas.  Areas and keywords are used only for scoring.

## A) K-free metric (best node per area, intersection over union; higher is better)

For every primary area, every node of the hierarchy is scored and the best one is kept; no K is needed. Macro = mean over areas, micro = weighted by area size. Keywords: those used by >= 10 papers.

| Hierarchy | Areas (macro) | Areas (micro) | Keywords (macro) | Keywords (micro) |
|---|---|---|---|---|
| tree (main) | 0.183 | 0.244 | 0.168 | 0.150 |
| tree (level-aware) | 0.187 | 0.238 | 0.169 | 0.150 |
| tree (centroid+level-aware) | 0.251 | 0.296 | 0.180 | 0.165 |
| Ward | 0.273 | 0.325 | 0.193 | 0.178 |
| random balanced tree | 0.083 | 0.168 | 0.070 | 0.057 |

Per primary area (best IoU; in brackets the size of the best node):

| Primary area | Papers | tree (main) | tree (level-aware) | tree (centroid+level-aware) | Ward | random balanced tree |
|---|---|---|---|---|---|---|
| applications | 982 | 0.23 (514) | 0.19 (5286) | 0.36 (1024) | 0.39 (1291) | 0.19 (5286) |
| deep_learning | 1685 | 0.34 (2208) | 0.34 (2048) | 0.32 (5286) | 0.36 (2337) | 0.32 (5286) |
| evaluation | 56 | 0.09 (16) | 0.07 (8) | 0.07 (8) | 0.07 (48) | 0.04 (8) |
| general_machine_learning | 345 | 0.10 (128) | 0.16 (256) | 0.15 (512) | 0.14 (663) | 0.07 (5286) |
| infrastructure | 54 | 0.09 (64) | 0.12 (128) | 0.13 (16) | 0.29 (35) | 0.03 (16) |
| machine_learning_for_sciences | 325 | 0.25 (256) | 0.14 (132) | 0.37 (160) | 0.30 (125) | 0.06 (3502) |
| neuroscience_and_cognitive_science | 162 | 0.16 (64) | 0.28 (64) | 0.56 (128) | 0.57 (155) | 0.04 (192) |
| optimization | 196 | 0.19 (128) | 0.19 (288) | 0.27 (256) | 0.23 (54) | 0.04 (960) |
| other | 56 | 0.05 (64) | 0.05 (64) | 0.05 (32) | 0.05 (63) | 0.04 (16) |
| probabilistic_methods | 206 | 0.21 (64) | 0.27 (128) | 0.22 (64) | 0.23 (70) | 0.04 (1534) |
| reinforcement_learning | 350 | 0.28 (512) | 0.23 (1026) | 0.41 (512) | 0.38 (342) | 0.07 (3502) |
| social_and_economic_aspects_of_machine_learning | 393 | 0.26 (512) | 0.23 (512) | 0.19 (256) | 0.27 (337) | 0.07 (5286) |
| theory | 476 | 0.13 (512) | 0.17 (512) | 0.17 (256) | 0.28 (803) | 0.09 (5286) |

## B) Balanced baselines (same flat metrics as step 5)

Reference: two random papers have keyword overlap 0.002 (TF-IDF 0.001). Cluster sizes are the smallest / largest cluster.

**K = 5**

| Method | NMI | ARI | Purity | Keyword overlap | Keyword overlap (TF-IDF) | Cluster sizes |
|---|---|---|---|---|---|---|
| tree (main) | 0.096 | 0.054 | 0.345 | 0.004 | 0.002 | 1024-1184 |
| tree (level-aware) | 0.096 | 0.050 | 0.334 | 0.004 | 0.002 | 1024-1188 |
| tree (centroid+level-aware) | 0.138 | 0.077 | 0.358 | 0.004 | 0.003 | 1024-1184 |
| k-means | 0.238 | 0.162 | 0.450 | 0.006 | 0.003 | 504-1409 |
| Ward | 0.214 | 0.123 | 0.418 | 0.004 | 0.003 | 337-1809 |
| balanced k-means | 0.205 | 0.129 | 0.408 | 0.005 | 0.003 | 1054-1058 |
| size-capped Ward (~1.25n/K) | 0.199 | 0.133 | 0.402 | 0.005 | 0.003 | 803-1291 |

**K = 10**

| Method | NMI | ARI | Purity | Keyword overlap | Keyword overlap (TF-IDF) | Cluster sizes |
|---|---|---|---|---|---|---|
| tree (main) | 0.139 | 0.063 | 0.398 | 0.005 | 0.003 | 512-672 |
| tree (level-aware) | 0.131 | 0.054 | 0.364 | 0.005 | 0.003 | 512-640 |
| tree (centroid+level-aware) | 0.171 | 0.077 | 0.398 | 0.007 | 0.004 | 512-672 |
| k-means | 0.229 | 0.111 | 0.470 | 0.007 | 0.005 | 249-897 |
| Ward | 0.240 | 0.099 | 0.455 | 0.005 | 0.004 | 162-1254 |
| balanced k-means | 0.212 | 0.108 | 0.445 | 0.008 | 0.005 | 525-529 |
| size-capped Ward (~1.25n/K) | 0.231 | 0.112 | 0.445 | 0.007 | 0.004 | 329-654 |

**K = 20**

| Method | NMI | ARI | Purity | Keyword overlap | Keyword overlap (TF-IDF) | Cluster sizes |
|---|---|---|---|---|---|---|
| tree (main) | 0.165 | 0.049 | 0.416 | 0.007 | 0.005 | 256-416 |
| tree (level-aware) | 0.155 | 0.046 | 0.410 | 0.007 | 0.005 | 256-384 |
| tree (centroid+level-aware) | 0.205 | 0.065 | 0.443 | 0.008 | 0.006 | 256-416 |
| k-means | 0.265 | 0.105 | 0.503 | 0.010 | 0.006 | 121-458 |
| Ward | 0.265 | 0.102 | 0.488 | 0.010 | 0.006 | 125-484 |
| balanced k-means | 0.260 | 0.092 | 0.502 | 0.010 | 0.006 | 251-265 |
| size-capped Ward (~1.25n/K) | 0.245 | 0.081 | 0.460 | 0.009 | 0.006 | 138-329 |

**K = 41**

| Method | NMI | ARI | Purity | Keyword overlap | Keyword overlap (TF-IDF) | Cluster sizes |
|---|---|---|---|---|---|---|
| tree (main) | 0.189 | 0.035 | 0.452 | 0.009 | 0.006 | 128-160 |
| tree (level-aware) | 0.186 | 0.035 | 0.451 | 0.009 | 0.007 | 128-160 |
| tree (centroid+level-aware) | 0.246 | 0.053 | 0.523 | 0.012 | 0.008 | 128-160 |
| k-means | 0.282 | 0.071 | 0.560 | 0.014 | 0.010 | 59-258 |
| Ward | 0.284 | 0.070 | 0.547 | 0.014 | 0.009 | 29-279 |
| balanced k-means | 0.277 | 0.059 | 0.548 | 0.013 | 0.009 | 127-129 |
| size-capped Ward (~1.25n/K) | 0.267 | 0.056 | 0.533 | 0.012 | 0.008 | 69-162 |

**K = 82**

| Method | NMI | ARI | Purity | Keyword overlap | Keyword overlap (TF-IDF) | Cluster sizes |
|---|---|---|---|---|---|---|
| tree (main) | 0.212 | 0.023 | 0.486 | 0.014 | 0.010 | 64-96 |
| tree (level-aware) | 0.211 | 0.023 | 0.489 | 0.014 | 0.010 | 64-96 |
| tree (centroid+level-aware) | 0.260 | 0.032 | 0.552 | 0.016 | 0.012 | 64-96 |
| k-means | 0.292 | 0.043 | 0.583 | 0.020 | 0.014 | 16-136 |
| Ward | 0.286 | 0.042 | 0.582 | 0.017 | 0.012 | 15-177 |
| balanced k-means | 0.287 | 0.036 | 0.584 | 0.019 | 0.014 | 38-65 |
| size-capped Ward (~1.25n/K) | 0.280 | 0.036 | 0.567 | 0.018 | 0.013 | 40-81 |
