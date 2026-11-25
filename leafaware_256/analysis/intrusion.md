# Paper-intrusion test (Qwen2.5-7B-Instruct, greedy), mean accuracy over 3 seeds; chance = 0.20

5784 prompts, 0 answers could not be parsed (counted as wrong).

## papers_only

| Level (K) | tree a=1 (old) | tree a=0.5 (new) | tree adaptive | k-means | balanced k-means | Ward |
|---|---|---|---|---|---|---|
| L2 (64) | 0.567 | 0.556 | 0.594 | 0.608 | 0.422 | 0.594 |
| L3 (32) | 0.456 | 0.511 | 0.506 | 0.529 | 0.450 | 0.488 |
| L4 (16) | 0.312 | 0.438 | 0.375 | 0.369 | 0.417 | 0.469 |
| L5 (8) | 0.167 | 0.250 | 0.104 | 0.271 | 0.271 | 0.354 |
| L6 (4) | 0.167 | 0.250 | 0.292 | 0.375 | 0.417 | 0.375 |
| all levels | 0.428 | 0.477 | 0.466 | 0.496 | 0.417 | 0.504 |

## with_description

| Level (K) | tree a=1 (old) | tree a=0.5 (new) | tree adaptive |
|---|---|---|---|
| L2 (64) | 0.817 | 0.822 | 0.839 |
| L3 (32) | 0.728 | 0.789 | 0.728 |
| L4 (16) | 0.552 | 0.635 | 0.615 |
| L5 (8) | 0.396 | 0.521 | 0.458 |
| L6 (4) | 0.375 | 0.375 | 0.333 |
| all levels | 0.680 | 0.729 | 0.703 |

