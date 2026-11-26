# neurips5286_full_alpha0.5: full NeurIPS 2025 tree with the leaf-aware similarity (a = 0.5)

This folder holds the **full-corpus experiment** requested by Prof. Haw-Shiuan Chang after the 256-paper study
in [`../leafaware_256`](../leafaware_256): the whole entailment tree for **all 5,286 NeurIPS 2025 papers**, built with
the new leaf-aware merge similarity at its default weight **a = 0.5**, evaluated exactly like the original tree, and
compared with the original tree and with k-means, balanced k-means and Ward. It also contains Prof. Chang's new
**description-aware metric** and a few extra checks.

Author: Waqar Ali (GitHub [`waqi786`](https://github.com/waqi786)). Run on the Anvil cluster (Purdue, ACCESS) with Slurm.

| Quick links | |
|---|---|
| Report sent to Prof. Chang | [`analysis/Report_for_Sir_256_and_5286.docx`](analysis/Report_for_Sir_256_and_5286.docx) ([PDF](analysis/Report_for_Sir_256_and_5286.pdf)) |
| All metric tables | [`analysis/full_metrics.md`](analysis/full_metrics.md) |
| Paper-intrusion test | [`analysis/full_intrusion.md`](analysis/full_intrusion.md) |
| The new tree | `runs/full_a0.5/results/tree.json.gz` (unzip first, see Section 4) |

---

## 1. What was done

1. **New merge similarity** from level 2 upward:

   `sim(A, B) = 0.5 * cos(text_A, text_B) + 0.5 * cos(mean leaf embedding of A, mean leaf embedding of B)`

   The second part is the average embedding of all papers under a node (the same idea as a k-means centroid).
   The job log confirms the setting: `[LEAF-AWARE] level 1: sim = 0.500 * cos(text) + 0.500 * cos(mean leaf emb), 2643 nodes`.
2. **Same pipeline as the original tree** (`../scripts/run_pipeline.sh`): Qwen2.5-7B-Instruct writes the summaries,
   Qwen2.5-3B-Instruct is the judge, all-mpnet-base-v2 gives the embeddings, Blossom matching on a top-30 cosine graph.
   Levels 0-1 are copied from the original tree, so the old and new trees differ **only** through the new similarity.
3. **Fault tolerant job**: the tree is saved after every stage, every 15 minutes and 15 minutes before the 48 h limit;
   the job then resubmits itself and continues where it stopped. After the tree and its evaluation are done,
   the metrics job is submitted automatically.
4. **Evaluation** of every node with Qwen2.5-3B (post-hoc), as for the original tree.
5. **Metrics, old tree (a = 1) vs new tree (a = 0.5)**, plus k-means, balanced k-means and Ward with the same number of groups:
   review-score eta^2 with a random baseline, agreement with k-means (ARI/NMI), match with the OpenReview primary areas (NMI),
   Prof. Chang's description metric with a shuffled baseline, contrastive score, top-1 area, description retrieval,
   Dasgupta cost, and a paper-intrusion test with Qwen2.5-7B.

**Sanity check:** the old tree's level-4 rating eta^2 comes out at **0.0865**, the same value as in the earlier full-corpus study,
so data, paper order and code match.

### Terms

| Term | Meaning |
|---|---|
| Level (K) | a layer of the tree; K = number of groups (L2 = 1,321 groups ... L10 = 5) |
| eta^2 | share of the review-score variance explained by the groups of a level (higher = better) |
| random baseline / excess | mean eta^2 of 1,000 random groupings with the same sizes; excess = eta^2 - random |
| ARI | similarity of two groupings (0 = chance, 1 = identical), used to compare the tree with k-means |
| NMI | how well the groups match a labelling, here the OpenReview primary area |
| Prof. Chang's metric | `mean_c sum_g p(g|c) cos(summary_c, name_g)`, p(g|c) = share of papers in group c with primary area g (13 areas) |
| shuffled baseline | the same metric with summaries swapped randomly between groups (1,000 times): the chance level |
| paper intrusion | the LLM sees 4 papers from one group + 1 from another and must find the odd one (chance = 0.20) |
| Dasgupta cost | standard score of a whole hierarchy: similar papers should join low in the tree (lower = better) |

## 2. Main results (all 5,286 papers)

| Measure | New tree (a = 0.5) vs old tree (a = 1) |
|---|---|
| Agreement with k-means (ARI) | **higher at every level 3-10** (L4: 0.224 vs 0.166) |
| Match with OpenReview primary areas (NMI) | **higher at every level 2-11** (L7: 0.235 vs 0.189) |
| Prof. Chang's description metric | higher at L2-L8; above the shuffled baseline: higher at L2-L6; lower at L9-L10 |
| Paper-intrusion test (chance 0.20) | **0.587 vs 0.497** (papers only), **0.760 vs 0.710** (with the node summary); k-means 0.607, balanced 0.610, Ward 0.637 |
| Review score eta^2 | better at the low levels (rating L2-L3, where it also beats k-means; quality L3-L8); rating worse at L4-L10; k-means and Ward stay above both trees from L4 |
| Dasgupta cost / random tree | about the same: 0.9963 vs 0.9949 (Ward 0.9421) |

In short: the new similarity makes the tree **closer to k-means and more topical**, and makes the node summaries
**more useful** (intrusion test, description metric), but the review-score signal improves only at the lower levels.

## 2b. Prof. Chang's metric for k-means, balanced k-means and Ward

Every cluster of every method (both trees included) is described the same way by Qwen2.5-7B-Instruct from its 20 most
central papers, then scored with Prof. Chang's metric (levels L3-L10, same K for every method).

| Average over L3-L10 | old tree | new tree | k-means | balanced k-means | Ward |
|---|---|---|---|---|---|
| Prof. Chang's metric | 0.2407 | 0.2445 | **0.2482** | 0.2431 | 0.2435 |

The five methods are close (within about 0.01). The new tree beats the old tree in excess over shuffled at all 8 levels and
has the best top-1 of all methods at 5 of 8 levels. Files: `analysis/full_baseline_desc_metric.md` (+ .json, descriptions in
`full_baseline_desc_cache.json`). Script: `full_baseline_desc_metric.py` with `desc_core.py` (Slurm: `run_full_baseline_desc.sh`,
about 1 h on one GPU). Short report: `analysis/Report_for_Sir_Baselines_New_Metric.docx` (source in `analysis/report_src/`).

## 3. Folder structure

```
neurips5286_full_alpha0.5/
├── README.md                       this file
├── .gitignore                      keeps the two raw >100 MB JSON files and caches out of git (gzipped copies are committed)
│
├── run_full.sh                     Slurm GPU job (48 h, self-resubmitting): inputs, shared levels 0-1, tree, evaluation, then the metrics job
├── prepare_full.py                 writes input.json (level 0 of the original tree) and copies the paper embeddings to paper_emb/
├── seed_from.py                    copies levels 0-1 of the original full tree into the new tree
├── run_full_metrics.sh             Slurm GPU job: full_metrics.py, then full_intrusion.py
├── full_metrics.py                 all metrics for old vs new tree and the baselines (writes analysis/full_metrics.*)
├── full_intrusion.py               paper-intrusion test with Qwen2.5-7B (writes analysis/full_intrusion.*)
├── tree_lib.py                     shared helpers: read a tree, balanced k-means (same as ../leafaware_256)
├── input.json                      level 0 of the original tree: 5,286 papers (id, title + abstract)
├── paper_emb/
│   ├── paper_embeddings.npy        all-mpnet-base-v2 embeddings of the 5,286 papers (15.5 MB)
│   └── partitions.json             paper ids in the same order as the embeddings
├── src/                            copy of the patched pipeline (only retrieval/blossom_matching.py differs from ../src)
├── runs/full_a0.5/
│   ├── config.json                 name, alpha, source of levels 0-1
│   ├── results/
│   │   ├── tree.json.gz            THE NEW FULL TREE (gzipped, 20 MB; 104.5 MB unzipped)
│   │   ├── eval_outputs/
│   │   │   └── tree_eval.json.gz   post-hoc evaluation of every node (gzipped, 24 MB; 112.2 MB unzipped)
│   │   ├── UF_random_prompts_all_base.json   pipeline input copy
│   │   └── .tree_done, .eval_done  completion markers
│   └── logs/                       vLLM server logs (7B and 3B)
├── logs/                           Slurm logs: tree job (.log/.err) and metrics job
└── analysis/
    ├── full_metrics.md / .json     all tables: eta^2 (5 scores) + baselines, description metrics, NMI, ARI, Dasgupta
    ├── full_intrusion.md / .json   paper-intrusion test
    ├── fig1_kmeans_nmi.png         agreement with k-means (ARI) and NMI with primary areas (900 dpi)
    ├── fig2_rating.png             rating eta^2 per level, trees vs baselines
    ├── fig3_intrusion.png          paper-intrusion accuracy
    ├── Report_for_Sir_256_and_5286.docx / .pdf   report for Prof. Chang
    └── report_src/                 data.py (numbers from the tables), figs.py (the 3 figures), make_report3.js (the .docx)
```

**Not in git** (re-created by the scripts or too large): the raw `tree.json` / `tree_eval.json` (gzipped copies are in),
`runs/full_a0.5/outputs/` (embedding cache, ignored by the repository's `.gitignore`), the Python environment and the
model cache (they live in `../leafaware_256/.venv` and `../leafaware_256/hf_cache`).

## 4. Getting started after cloning

```bash
git clone -b neurips5286_full_alpha0.5 https://github.com/waqi786/All_Papers_5286_2025_Neurips.git
cd All_Papers_5286_2025_Neurips
git lfs install && git lfs pull           # the repository stores data/*.csv and results/**/*.json with Git LFS

cd neurips5286_full_alpha0.5
gunzip -k runs/full_a0.5/results/tree.json.gz runs/full_a0.5/results/eval_outputs/tree_eval.json.gz
```

After this you can read every result directly (`analysis/*.md`) and load the new tree (`runs/full_a0.5/results/tree.json`).

**To re-run the metrics or the tree** you also need the Python environment and the three models. They are shared with
the 256-paper study, so set them up once in `../leafaware_256` (see its README, "Getting started"):

```bash
cd ../leafaware_256
module load anaconda                      # on Anvil; any Python 3.11 works
python3.11 -m venv .venv && PIP_CACHE_DIR=./.pip_cache .venv/bin/pip install -r ../requirements.txt
.venv/bin/python download_models.py       # Qwen2.5-7B, Qwen2.5-3B, all-mpnet-base-v2 into ./hf_cache (about 24 GB)
```

If your environment or models are somewhere else, point the jobs to them with
`SHARED_DIR=/path/with/.venv/and/hf_cache`, or `PY=/path/to/python` and `HF_CACHE_DIR=/path/to/hf_cache`.
The Slurm headers use the account `cis261763-gpu` and the partition `gpu` (Anvil); change them for your cluster.

## 5. How to run

```bash
cd neurips5286_full_alpha0.5
sbatch run_full.sh            # tree + evaluation (resubmits itself until done), then submits run_full_metrics.sh
sbatch run_full_metrics.sh    # only the metrics (needs runs/full_a0.5/results/tree.json, i.e. unzip first)
```

Inputs that are read but never changed: `../results/UF_random_prompts_all_base_blossom.json` (the original tree, Git LFS),
`../data/neurips_all.csv` and `../data/openreview_meta.json` (review scores and primary areas).

Slurm jobs used for the results here: tree + evaluation **22346759** (one A100-40GB), metrics **22386256**
(8 min). Both finished as COMPLETED with exit code 0:0.
