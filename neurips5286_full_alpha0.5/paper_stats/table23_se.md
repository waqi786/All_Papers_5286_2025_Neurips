# Standard errors for Table 2 and Table 3 (run from neurips5286_full_alpha0.5/)

## Table 2 (bootstrap over papers, 300 resamples; intrusion: binomial, 300 items per cell)
| Level | Tree | NMI (areas) | ARI (k-means) |
|---|---|---|---|
| L5 K=165 | a=1 | 0.240 ± 0.0037 | 0.178 ± 0.0049 |
| L5 K=165 | a=0.5 | 0.270 ± 0.0039 | 0.240 ± 0.0064 |
| L7 K=41 | a=1 | 0.189 ± 0.0044 | 0.170 ± 0.0046 |
| L7 K=41 | a=0.5 | 0.235 ± 0.0043 | 0.223 ± 0.0054 |

Intrusion L3-L7: a=1 papers 0.497 ± 0.029, +sentence 0.710 ± 0.026; a=0.5 papers 0.587 ± 0.028, +sentence 0.760 ± 0.025.

## Table 3 (SE over clusters; top-1 binomial)
| K | Method | Fit | Top-1 |
|---|---|---|---|
| 165 | a=1 node sent. | 0.2352 ± 0.0066 | 0.388 ± 0.038 |
| 165 | a=0.5 node sent. | 0.2418 ± 0.0073 | 0.400 ± 0.038 |
| 165 | a=1 LLM sum. | 0.2354 ± 0.0066 | 0.370 ± 0.038 |
| 165 | a=0.5 LLM sum. | 0.2393 ± 0.0075 | 0.394 ± 0.038 |
| 165 | k-means LLM sum. | 0.2422 ± 0.0082 | 0.394 ± 0.038 |
| 165 | Bal. k-means LLM sum. | 0.2417 ± 0.0078 | 0.382 ± 0.038 |
| 165 | Ward LLM sum. | 0.2372 ± 0.0075 | 0.345 ± 0.037 |
| 41 | a=1 node sent. | 0.2507 ± 0.0104 | 0.561 ± 0.078 |
| 41 | a=0.5 node sent. | 0.2547 ± 0.0123 | 0.366 ± 0.075 |
| 41 | a=1 LLM sum. | 0.2422 ± 0.0116 | 0.341 ± 0.074 |
| 41 | a=0.5 LLM sum. | 0.2456 ± 0.0136 | 0.390 ± 0.076 |
| 41 | k-means LLM sum. | 0.2482 ± 0.0138 | 0.439 ± 0.078 |
| 41 | Bal. k-means LLM sum. | 0.2480 ± 0.0138 | 0.341 ± 0.074 |
| 41 | Ward LLM sum. | 0.2381 ± 0.0129 | 0.341 ± 0.074 |
