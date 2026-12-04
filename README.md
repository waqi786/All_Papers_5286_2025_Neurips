# Branch `neurips5286_full_alpha0.5`: full NeurIPS 2025 tree with the leaf-aware similarity

> This branch builds on the branch [`leafaware_256`](https://github.com/waqi786/All_Papers_5286_2025_Neurips/tree/leafaware_256)
> (256-paper study) and adds the full-corpus experiment in the folder [`neurips5286_full_alpha0.5/`](neurips5286_full_alpha0.5/).
> The rest of the repository is the same as `main`, whose README describes the full system. `main` is untouched.
> This branch provides the leaf-aware (α = 0.5) base map used in the ROOTS paper (NAACL 2027 System Demonstrations). The paper's base map is on `main`. The repository name keeps the earlier project name.

Requested by Prof. Haw-Shiuan Chang, done by Waqar Ali (GitHub [`waqi786`](https://github.com/waqi786)) on the Anvil
cluster (Purdue, ACCESS) with Slurm.

## What is in this branch

| Folder | Content |
|---|---|
| [`neurips5286_full_alpha0.5/`](neurips5286_full_alpha0.5/) | **new:** the whole tree for all 5,286 papers with a = 0.5, its evaluation, all metrics (old vs new tree, k-means, balanced k-means, Ward), figures and the report. See its [README](neurips5286_full_alpha0.5/README.md). |
| [`leafaware_256/`](leafaware_256/) | the 256-paper study (3 random subsets, alpha sweep, adaptive alpha) and round 3 on the same trees: Prof. Chang's description metric, intrusion test, Dasgupta. It also holds the Python environment and models used by both folders. See its [README](leafaware_256/README.md). |
| everything else | unchanged from `main` (pipeline in `src/`, original tree in `results/`, data in `data/`) |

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
Report: [`neurips5286_full_alpha0.5/analysis/Report_for_Sir_256_and_5286.pdf`](neurips5286_full_alpha0.5/analysis/Report_for_Sir_256_and_5286.pdf).

## Getting started

```bash
git clone -b neurips5286_full_alpha0.5 https://github.com/waqi786/All_Papers_5286_2025_Neurips.git
cd All_Papers_5286_2025_Neurips
git lfs install && git lfs pull           # data/*.csv and results/**/*.json are stored with Git LFS

# unzip the new full tree and its evaluation (stored gzipped because they are over GitHub's 100 MB limit)
gunzip -k neurips5286_full_alpha0.5/runs/full_a0.5/results/tree.json.gz \
          neurips5286_full_alpha0.5/runs/full_a0.5/results/eval_outputs/tree_eval.json.gz
```

To re-run jobs, create the Python environment and download the models once in `leafaware_256/`
(steps in [its README](leafaware_256/README.md), section 6), then follow [the full folder's README](neurips5286_full_alpha0.5/README.md), section 5.

## Structure of the two experiment folders

```
neurips5286_full_alpha0.5/          full corpus, a = 0.5
├── run_full.sh, run_full_metrics.sh      Slurm jobs (tree + evaluation, then metrics)
├── prepare_full.py, seed_from.py          inputs, shared levels 0-1
├── full_metrics.py, full_intrusion.py     metrics and intrusion test
├── input.json, paper_emb/, src/           papers, embeddings, patched pipeline
├── runs/full_a0.5/results/                new tree (tree.json.gz) and its evaluation (tree_eval.json.gz)
└── analysis/                              result tables, figures, report (+ report_src/)

leafaware_256/                      256-paper subsets
├── make_subsets.py, setup_src.py, run_tree.sh, seed_from.py   subsets, patched code, tree jobs
├── analyze.py, summarize.py, compare_kmeans.py                 review scores, summaries, k-means agreement
├── description_metrics.py, intrusion.py (+ run_*.sh)           round 3 metrics
├── subsets/, src/, runs/ (12 trees)                            inputs, patched pipeline, all tree runs
└── analysis/                                                   result tables, figures, reports
```
