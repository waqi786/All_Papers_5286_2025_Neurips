# Paper-intrusion test on the full trees (Qwen2.5-7B-Instruct, greedy); chance = 0.20

2100 prompts, 0 unparsed (counted wrong).

## papers_only

| Level | old tree | new tree | k-means | balanced k-means | Ward |
|---|---|---|---|---|---|
| L3 | 0.650 | 0.717 | 0.633 | 0.633 | 0.600 |
| L4 | 0.550 | 0.617 | 0.633 | 0.683 | 0.717 |
| L5 | 0.467 | 0.633 | 0.667 | 0.750 | 0.683 |
| L6 | 0.400 | 0.583 | 0.650 | 0.483 | 0.667 |
| L7 | 0.417 | 0.383 | 0.450 | 0.500 | 0.517 |
| all | 0.497 | 0.587 | 0.607 | 0.610 | 0.637 |

## with_description

| Level | old tree | new tree |
|---|---|---|
| L3 | 0.867 | 0.917 |
| L4 | 0.883 | 0.800 |
| L5 | 0.650 | 0.800 |
| L6 | 0.533 | 0.700 |
| L7 | 0.617 | 0.583 |
| all | 0.710 | 0.760 |

