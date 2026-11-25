# Branch `neurips5286_full_alpha0.5`: full NeurIPS 2025 tree with the leaf-aware similarity

> This branch builds on the branch [`leafaware_256`](https://github.com/waqi786/All_Papers_5286_2025_Neurips/tree/leafaware_256)
> (256-paper study) and adds the full-corpus experiment in the folder [`neurips5286_full_alpha0.5/`](neurips5286_full_alpha0.5/).
> The rest of the repository is the same as `main`, whose README describes the full system. `main` is untouched.

Requested by Prof. Haw-Shiuan Chang, run by Waqar Ali on Anvil (Purdue, ACCESS) with Slurm.

## What is in this branch

| Folder | Content |
|---|---|
| [`neurips5286_full_alpha0.5/`](neurips5286_full_alpha0.5/) | **new:** the whole tree for all 5,286 papers with a = 0.5, its evaluation, and all metrics (old vs new tree, k-means, balanced k-means, Ward). See its [README](neurips5286_full_alpha0.5/README.md). |
| [`leafaware_256/`](leafaware_256/) | the 256-paper study (3 random subsets, alpha sweep, adaptive alpha) and round 3: Prof. Chang's description metric, intrusion test, Dasgupta. See its [README](leafaware_256/README.md). |
| everything else | unchanged from `main` |

## Main results (all 5,286 papers, new tree a = 0.5 vs old tree a = 1)

| Measure | Result |
|---|---|
| Agreement with k-means (ARI) | **higher at every level 3-10** (L4: 0.224 vs 0.166) |
| Match with OpenReview primary areas (NMI) | **higher at every level 2-11** (L7: 0.235 vs 0.189) |
| Prof. Chang's description metric | higher at L2-L8; above the shuffled baseline: higher at L2-L6 |
| Paper-intrusion test (chance 0.20) | **0.587 vs 0.497** (papers only), **0.760 vs 0.710** (with node summary) |
| Review score eta^2 | better at low levels (rating L2-L3, quality L3-L8), rating worse at L4-L10; k-means / Ward above both trees from L4 |

Full tables: [`neurips5286_full_alpha0.5/analysis/full_metrics.md`](neurips5286_full_alpha0.5/analysis/full_metrics.md),
[`neurips5286_full_alpha0.5/analysis/full_intrusion.md`](neurips5286_full_alpha0.5/analysis/full_intrusion.md).

## Structure of the two experiment folders

```
neurips5286_full_alpha0.5/          full corpus, a = 0.5
├── run_full.sh, run_full_metrics.sh      Slurm jobs (tree + evaluation, then metrics)
├── prepare_full.py, seed_from.py          inputs, shared levels 0-1
├── full_metrics.py, full_intrusion.py     metrics and intrusion test
├── runs/full_a0.5/results/                new tree (tree.json.gz) and its evaluation
└── analysis/                              all result tables

leafaware_256/                      256-paper subsets
├── make_subsets.py, setup_src.py, run_tree.sh, seed_from.py   subsets, patched code, tree jobs
├── analyze.py, summarize.py, compare_kmeans.py                 review scores, summaries, k-means agreement
├── description_metrics.py, intrusion.py                        round 3 metrics
├── runs/                                                       12 tree runs
└── analysis/                                                   all result tables, figures, reports
```
