# Judge validation report

Judges found: qwen3b, qwen3b_r2, qwen14b, qwen32b, qwen72b, luna (+ orig3b = scores stored by the original pipeline run)

Calls per judge: orig3b=2294, qwen3b=2398, qwen3b_r2=2398, qwen14b=2398, qwen32b=2398, qwen72b=2398, luna=470

## Agreement with qwen72b (call level)

| judge | score | n | Pearson | Spearman | mean abs diff | mean judge | mean qwen72b |
|---|---|---|---|---|---|---|---|
| orig3b | in-tree entailment (per child) | 496 | 0.137 | 0.157 | 0.069 | 0.788 | 0.798 |
| orig3b | faithfulness | 600 | 0.596 | 0.607 | 0.199 | 0.351 | 0.542 |
| orig3b | informativeness | 600 | 0.679 | 0.713 | 0.278 | 0.268 | 0.526 |
| orig3b | specificity faithfulness | 299 | 0.255 | 0.263 | 0.211 | 0.318 | 0.512 |
| orig3b | specificity informativeness | 299 | 0.461 | 0.488 | 0.330 | 0.208 | 0.517 |
| orig3b | ALL calls | 2294 | 0.683 | 0.697 | 0.210 | 0.401 | 0.586 |
| qwen3b | in-tree entailment (per child) | 600 | 0.418 | 0.482 | 0.056 | 0.794 | 0.777 |
| qwen3b | faithfulness | 600 | 0.557 | 0.566 | 0.204 | 0.349 | 0.542 |
| qwen3b | informativeness | 600 | 0.671 | 0.705 | 0.282 | 0.264 | 0.526 |
| qwen3b | specificity faithfulness | 299 | 0.410 | 0.381 | 0.198 | 0.326 | 0.512 |
| qwen3b | specificity informativeness | 299 | 0.463 | 0.523 | 0.338 | 0.203 | 0.517 |
| qwen3b | ALL calls | 2398 | 0.688 | 0.704 | 0.203 | 0.418 | 0.590 |
| qwen3b_r2 | in-tree entailment (per child) | 600 | 0.458 | 0.497 | 0.055 | 0.794 | 0.777 |
| qwen3b_r2 | faithfulness | 600 | 0.561 | 0.562 | 0.199 | 0.354 | 0.542 |
| qwen3b_r2 | informativeness | 600 | 0.675 | 0.704 | 0.289 | 0.253 | 0.526 |
| qwen3b_r2 | specificity faithfulness | 299 | 0.360 | 0.351 | 0.209 | 0.316 | 0.512 |
| qwen3b_r2 | specificity informativeness | 299 | 0.528 | 0.584 | 0.336 | 0.204 | 0.517 |
| qwen3b_r2 | ALL calls | 2398 | 0.692 | 0.710 | 0.204 | 0.416 | 0.590 |
| qwen14b | in-tree entailment (per child) | 600 | 0.604 | 0.639 | 0.049 | 0.762 | 0.777 |
| qwen14b | faithfulness | 600 | 0.820 | 0.824 | 0.090 | 0.585 | 0.542 |
| qwen14b | informativeness | 600 | 0.838 | 0.858 | 0.102 | 0.465 | 0.526 |
| qwen14b | specificity faithfulness | 299 | 0.732 | 0.747 | 0.113 | 0.586 | 0.512 |
| qwen14b | specificity informativeness | 299 | 0.754 | 0.763 | 0.115 | 0.438 | 0.517 |
| qwen14b | ALL calls | 2398 | 0.815 | 0.804 | 0.089 | 0.581 | 0.590 |
| qwen32b | in-tree entailment (per child) | 600 | 0.618 | 0.670 | 0.076 | 0.714 | 0.777 |
| qwen32b | faithfulness | 600 | 0.861 | 0.868 | 0.065 | 0.558 | 0.542 |
| qwen32b | informativeness | 600 | 0.872 | 0.880 | 0.072 | 0.490 | 0.526 |
| qwen32b | specificity faithfulness | 299 | 0.751 | 0.755 | 0.081 | 0.542 | 0.512 |
| qwen32b | specificity informativeness | 299 | 0.797 | 0.807 | 0.072 | 0.481 | 0.517 |
| qwen32b | ALL calls | 2398 | 0.846 | 0.840 | 0.073 | 0.568 | 0.590 |
| luna | in-tree entailment (per child) | 118 | 0.339 | 0.441 | 0.149 | 0.676 | 0.767 |
| luna | faithfulness | 118 | 0.757 | 0.752 | 0.125 | 0.497 | 0.508 |
| luna | informativeness | 118 | 0.841 | 0.876 | 0.209 | 0.273 | 0.483 |
| luna | specificity faithfulness | 58 | 0.595 | 0.601 | 0.162 | 0.521 | 0.509 |
| luna | specificity informativeness | 58 | 0.768 | 0.788 | 0.239 | 0.266 | 0.504 |
| luna | ALL calls | 470 | 0.727 | 0.722 | 0.171 | 0.460 | 0.566 |

## Agreement with luna (call level)

| judge | score | n | Pearson | Spearman | mean abs diff | mean judge | mean luna |
|---|---|---|---|---|---|---|---|
| orig3b | in-tree entailment (per child) | 106 | 0.135 | 0.181 | 0.179 | 0.781 | 0.671 |
| orig3b | faithfulness | 118 | 0.555 | 0.515 | 0.200 | 0.350 | 0.497 |
| orig3b | informativeness | 118 | 0.672 | 0.687 | 0.149 | 0.222 | 0.273 |
| orig3b | specificity faithfulness | 58 | 0.168 | 0.207 | 0.257 | 0.321 | 0.521 |
| orig3b | specificity informativeness | 58 | 0.619 | 0.593 | 0.129 | 0.200 | 0.266 |
| orig3b | ALL calls | 458 | 0.667 | 0.687 | 0.180 | 0.394 | 0.453 |
| qwen3b | in-tree entailment (per child) | 118 | 0.369 | 0.484 | 0.152 | 0.783 | 0.676 |
| qwen3b | faithfulness | 118 | 0.484 | 0.451 | 0.217 | 0.338 | 0.497 |
| qwen3b | informativeness | 118 | 0.713 | 0.702 | 0.139 | 0.222 | 0.273 |
| qwen3b | specificity faithfulness | 58 | 0.289 | 0.268 | 0.222 | 0.353 | 0.521 |
| qwen3b | specificity informativeness | 58 | 0.701 | 0.688 | 0.115 | 0.184 | 0.266 |
| qwen3b | ALL calls | 470 | 0.706 | 0.719 | 0.169 | 0.403 | 0.460 |
| qwen3b_r2 | in-tree entailment (per child) | 118 | 0.392 | 0.541 | 0.146 | 0.787 | 0.676 |
| qwen3b_r2 | faithfulness | 118 | 0.557 | 0.520 | 0.204 | 0.353 | 0.497 |
| qwen3b_r2 | informativeness | 118 | 0.699 | 0.699 | 0.143 | 0.196 | 0.273 |
| qwen3b_r2 | specificity faithfulness | 58 | 0.117 | 0.109 | 0.240 | 0.333 | 0.521 |
| qwen3b_r2 | specificity informativeness | 58 | 0.613 | 0.652 | 0.137 | 0.213 | 0.266 |
| qwen3b_r2 | ALL calls | 470 | 0.703 | 0.720 | 0.170 | 0.403 | 0.460 |
| qwen14b | in-tree entailment (per child) | 118 | 0.590 | 0.599 | 0.120 | 0.752 | 0.676 |
| qwen14b | faithfulness | 118 | 0.766 | 0.782 | 0.140 | 0.533 | 0.497 |
| qwen14b | informativeness | 118 | 0.820 | 0.805 | 0.153 | 0.412 | 0.273 |
| qwen14b | specificity faithfulness | 58 | 0.736 | 0.751 | 0.154 | 0.594 | 0.521 |
| qwen14b | specificity informativeness | 58 | 0.788 | 0.830 | 0.189 | 0.453 | 0.266 |
| qwen14b | ALL calls | 470 | 0.804 | 0.824 | 0.146 | 0.555 | 0.460 |
| qwen32b | in-tree entailment (per child) | 118 | 0.574 | 0.623 | 0.111 | 0.707 | 0.676 |
| qwen32b | faithfulness | 118 | 0.774 | 0.777 | 0.127 | 0.533 | 0.497 |
| qwen32b | informativeness | 118 | 0.869 | 0.862 | 0.186 | 0.459 | 0.273 |
| qwen32b | specificity faithfulness | 58 | 0.720 | 0.752 | 0.137 | 0.566 | 0.521 |
| qwen32b | specificity informativeness | 58 | 0.865 | 0.872 | 0.226 | 0.491 | 0.266 |
| qwen32b | ALL calls | 470 | 0.792 | 0.792 | 0.151 | 0.557 | 0.460 |
| qwen72b | in-tree entailment (per child) | 118 | 0.339 | 0.441 | 0.149 | 0.767 | 0.676 |
| qwen72b | faithfulness | 118 | 0.757 | 0.752 | 0.125 | 0.508 | 0.497 |
| qwen72b | informativeness | 118 | 0.841 | 0.876 | 0.209 | 0.483 | 0.273 |
| qwen72b | specificity faithfulness | 58 | 0.595 | 0.601 | 0.162 | 0.509 | 0.521 |
| qwen72b | specificity informativeness | 58 | 0.768 | 0.788 | 0.239 | 0.504 | 0.266 |
| qwen72b | ALL calls | 470 | 0.727 | 0.722 | 0.171 | 0.566 | 0.460 |

## Pairwise Spearman, all calls (overlapping calls only)

| | orig3b | qwen3b | qwen3b_r2 | qwen14b | qwen32b | qwen72b | luna |
|---|---|---|---|---|---|---|---|
| orig3b | 1 | 0.88 (n=2294) | 0.89 (n=2294) | 0.68 (n=2294) | 0.64 (n=2294) | 0.70 (n=2294) | 0.69 (n=458) |
| qwen3b | 0.88 (n=2294) | 1 | 0.91 (n=2398) | 0.69 (n=2398) | 0.65 (n=2398) | 0.70 (n=2398) | 0.72 (n=470) |
| qwen3b_r2 | 0.89 (n=2294) | 0.91 (n=2398) | 1 | 0.69 (n=2398) | 0.65 (n=2398) | 0.71 (n=2398) | 0.72 (n=470) |
| qwen14b | 0.68 (n=2294) | 0.69 (n=2398) | 0.69 (n=2398) | 1 | 0.85 (n=2398) | 0.80 (n=2398) | 0.82 (n=470) |
| qwen32b | 0.64 (n=2294) | 0.65 (n=2398) | 0.65 (n=2398) | 0.85 (n=2398) | 1 | 0.84 (n=2398) | 0.79 (n=470) |
| qwen72b | 0.70 (n=2294) | 0.70 (n=2398) | 0.71 (n=2398) | 0.80 (n=2398) | 0.84 (n=2398) | 1 | 0.72 (n=470) |
| luna | 0.69 (n=458) | 0.72 (n=470) | 0.72 (n=470) | 0.82 (n=470) | 0.79 (n=470) | 0.72 (n=470) | 1 |

## Do the paper's conclusions hold under each judge?

Means over the sampled items. Specificity holds if own-subtree informativeness > outsider informativeness.

| judge | items | entail1 | entail2 | faith | info | outsider faith | outsider info | info - outsider info (levels 1-3) | info L1-3 / L4-7 / L8-12 |
|---|---|---|---|---|---|---|---|---|---|
| qwen3b | 300 | 0.794 | 0.757 | 0.349 | 0.264 | 0.326 | 0.203 | +0.177 | 0.43 / 0.16 / 0.10 |
| qwen3b_r2 | 300 | 0.794 | 0.759 | 0.354 | 0.253 | 0.316 | 0.204 | +0.164 | 0.42 / 0.15 / 0.09 |
| qwen14b | 300 | 0.762 | 0.711 | 0.585 | 0.465 | 0.586 | 0.438 | +0.137 | 0.64 / 0.35 / 0.33 |
| qwen32b | 300 | 0.714 | 0.651 | 0.558 | 0.490 | 0.542 | 0.481 | +0.099 | 0.64 / 0.40 / 0.35 |
| qwen72b | 300 | 0.777 | 0.742 | 0.542 | 0.526 | 0.512 | 0.517 | +0.087 | 0.66 / 0.45 / 0.38 |
| luna | 59 | 0.676 | 0.556 | 0.497 | 0.273 | 0.521 | 0.266 | +0.104 | 0.45 / 0.24 / 0.14 |

## Per-level mean entail2

| level | qwen3b | qwen3b_r2 | qwen14b | qwen32b | qwen72b | luna |
|---|---|---|---|---|---|---|
| 1 | 0.72 (n=52) | 0.72 (n=52) | 0.67 (n=52) | 0.56 (n=52) | 0.62 (n=52) | 0.61 (n=6) |
| 2 | 0.76 (n=35) | 0.76 (n=35) | 0.73 (n=35) | 0.63 (n=35) | 0.76 (n=35) | 0.50 (n=6) |
| 3 | 0.77 (n=35) | 0.78 (n=35) | 0.74 (n=35) | 0.68 (n=35) | 0.78 (n=35) | 0.66 (n=6) |
| 4 | 0.80 (n=35) | 0.79 (n=35) | 0.74 (n=35) | 0.69 (n=35) | 0.79 (n=35) | 0.64 (n=6) |
| 5 | 0.76 (n=35) | 0.76 (n=35) | 0.73 (n=35) | 0.68 (n=35) | 0.78 (n=35) | 0.51 (n=6) |
| 6 | 0.77 (n=35) | 0.78 (n=35) | 0.72 (n=35) | 0.70 (n=35) | 0.75 (n=35) | 0.61 (n=6) |
| 7 | 0.76 (n=35) | 0.76 (n=35) | 0.70 (n=35) | 0.67 (n=35) | 0.77 (n=35) | 0.51 (n=6) |
| 8 | 0.73 (n=20) | 0.74 (n=20) | 0.69 (n=20) | 0.65 (n=20) | 0.76 (n=20) | 0.51 (n=6) |
| 9 | 0.73 (n=10) | 0.74 (n=10) | 0.69 (n=10) | 0.67 (n=10) | 0.75 (n=10) | 0.58 (n=4) |
| 10 | 0.67 (n=5) | 0.70 (n=5) | 0.55 (n=5) | 0.56 (n=5) | 0.67 (n=5) | 0.43 (n=4) |
| 11 | 0.80 (n=2) | 0.80 (n=2) | 0.65 (n=2) | 0.68 (n=2) | 0.75 (n=2) | 0.47 (n=2) |
| 12 | 0.75 (n=1) | 0.75 (n=1) | 0.75 (n=1) | 0.75 (n=1) | 0.75 (n=1) | 0.55 (n=1) |
