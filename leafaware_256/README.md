# leafaware_256: Leaf-aware similarity on 256-paper NeurIPS 2025 subsets

This folder (branch `leafaware_256`) holds one self-contained experiment for the NeurIPS 2025 entailment hierarchy (Blossom tree). It was requested by Prof. Haw-Shiuan Chang and run by Waqar Ali (GitHub [`waqi786`](https://github.com/waqi786)) on the Anvil cluster (Purdue, ACCESS) with Slurm. Nothing outside this folder was changed. The follow-up on all 5,286 papers is in the branch [`neurips5286_full_alpha0.5`](https://github.com/waqi786/All_Papers_5286_2025_Neurips/tree/neurips5286_full_alpha0.5).

**Report:** [`analysis/LeafAware_256_Report.docx`](analysis/LeafAware_256_Report.docx) (PDF: [`analysis/LeafAware_256_Report.pdf`](analysis/LeafAware_256_Report.pdf))
**All tables:** [`analysis/summary.md`](analysis/summary.md)

## 1. What was asked

1. Subsample 256 NeurIPS papers and redo the review-score experiment on that subset.
2. From the second layer on, change the merge similarity between nodes A and B from `cos(E_A_text, E_B_text)` to
   `0.5 * cos(E_A_text, E_B_text) + 0.5 * cos(avg(E_leaf_descendants_A), avg(E_leaf_descendants_B))`,
   so that merging also looks at the leaf papers and behaves more like k-means.

Extra checks added on top: an alpha sweep, an adaptive alpha, 3 random subsets, text quality, and topic agreement (NMI and dendrogram purity against the OpenReview primary area).

## 2. Setup in short

| Item | Value |
|---|---|
| Papers | 3 random subsets of 256 from the 5,286 NeurIPS 2025 papers (seeds 1, 2, 3) |
| Embeddings | `all-mpnet-base-v2` |
| Summaries / judge | Qwen2.5-7B-Instruct / Qwen2.5-3B-Instruct (vLLM 0.11) |
| Tree levels | L1 to L7 with 128, 64, 32, 16, 8, 4, 2 nodes (equal sizes at each level) |
| New similarity | `a * cos(text) + (1 - a) * cos(mean leaf embedding)`, from level 1 to 2 upward |
| Runs | seed 1: a = 1, 0.75, 0.5, 0.25, 0, adaptive. Seeds 2 and 3: a = 1, 0.5, adaptive (12 runs) |
| Adaptive a | `a = max(0, 1 - level / 8)` |
| Baselines | k-means, Ward, balanced k-means (same embeddings, same K, balanced = same sizes as the tree) |
| Review scores | rating, quality, clarity, significance, originality (mean over reviewers) |
| Metric | eta^2 per level, random baseline from 1,000 shuffles with the same cluster sizes, excess = eta^2 - random, permutation z and p |

Levels 0-1 are built once per seed and shared by all runs of that seed (`seed_from.py`, keep = 1), so differences between runs come only from the new similarity. L1 is therefore identical across alpha by design.

## 3. Main results (mean over 3 seeds)

Rating eta^2 per level:

| Level (K) | Tree a=1 (old) | Tree a=0.5 (new) | Tree adaptive a | k-means | Ward | Balanced k-means |
|---|---|---|---|---|---|---|
| L2 (64) | 0.2868 | **0.3048** | 0.2987 | 0.2915 | 0.2744 | 0.2801 |
| L3 (32) | 0.1502 | 0.1535 | **0.1780** | 0.1503 | 0.1412 | 0.1651 |
| L4 (16) | 0.0740 | 0.0924 | 0.0861 | 0.0849 | 0.0679 | **0.0960** |
| L5 (8) | 0.0505 | **0.0649** | 0.0500 | 0.0471 | 0.0411 | 0.0509 |
| L6 (4) | 0.0216 | **0.0421** | 0.0322 | 0.0367 | 0.0286 | 0.0280 |
| L7 (2) | 0.0054 | 0.0151 | 0.0132 | **0.0231** | 0.0140 | 0.0094 |

Head-to-head over 3 seeds x levels 2-7 x 5 scores (90 cases):

| Comparison | A has higher eta^2 |
|---|---|
| Tree a=0.5 > Tree a=1 | 64 / 90 (rating: 16 / 18, Wilcoxon p = 0.0003) |
| Tree a=1 > k-means / Ward / balanced k-means | 35 / 39 / 35 of 90 |
| Tree a=0.5 > k-means / Ward / balanced k-means | 50 / 56 / 51 of 90 |
| Tree a=0.5 agrees more with k-means than Tree a=1 (direct check) | ARI 14 / 18 (p = 0.014), NMI 16 / 18 (p = 0.009) |

- **Part 1:** on 256 papers the old tree (a = 1) is close to the clustering baselines but usually below them, the same picture as on all 5,286 papers.
- **Part 2:** a = 0.5 improves the review-score signal over the old tree and closes the gap to the baselines. NMI with the primary area rises at every level from L2 to L7, and the direct ARI/NMI agreement with k-means, balanced k-means and Ward is higher at L2-L6 (not at L7). See `analysis/kmeans_agreement.md`. Summary quality is not hurt (entail_2 0.7077 vs 0.7035).
- **Adaptive alpha** is best at L3 but not better than a = 0.5 overall (40 / 90).
- **Alpha sweep** (seed 1 only): a = 0.5 gives the largest mean excess eta^2; the curve is not smooth.
- **Limitations:** 256 papers is noisy (seed 2 is weak for every method), significance and originality carry little signal for any method, the alpha sweep is one seed, and the tree is still less similar to k-means than k-means is to itself. The full 5,286-paper run with a = 0.5 is now done (branch `neurips5286_full_alpha0.5`).

## 4. Round 3: description-aware evaluation (Prof. Chang's metric and extra checks)

After the first report, Prof. Chang asked to keep a = 0.5 as the default, to compute a new metric that also looks at the cluster description, and to build the full tree with a = 0.5 (that is in the branch / folder `neurips5286_full_alpha0.5`). On these 256-paper trees we computed:

| Metric | What it measures | Result, new (a = 0.5) vs old (a = 1), mean of 3 seeds |
|---|---|---|
| Prof. Chang's metric `mean_c sum_g p(g\|c) cos(desc_c, name_g)` | do the node summaries match the primary areas of their papers? | higher at L2-L6 (e.g. L6: 0.2761 vs 0.2431) |
| same metric minus shuffled descriptions (1,000 shuffles) | the part above chance and above the area mix | about the same (lower at L3-L4): on 256 papers the gain comes mainly from purer groups |
| contrastive, top-1 area, description -> own cluster (Recall@1, MRR) | how specific the summaries are | mixed; Recall@1 is 0.83-1.00 for both trees |
| paper-intrusion test (Qwen2.5-7B, 4 papers + 1 intruder) | are the groups coherent? | 0.477 vs 0.428 (papers only), 0.729 vs 0.680 (with summary); k-means 0.496, Ward 0.504 |
| Dasgupta cost / random tree (lower = better) | quality of the whole hierarchy | new 0.951 vs old 0.955 (new better in 2 of 3 seeds); Ward 0.936 |

Files: `analysis/description_metrics.md`, `analysis/intrusion.md` (+ .json). Scripts: `description_metrics.py` (Slurm: `run_desc_metrics.sh`), `intrusion.py` (Slurm: `run_intrusion.sh`), shared helpers in `tree_lib.py`.

## 4b. Round 4: Prof. Chang's metric for k-means, balanced k-means and Ward

Prof. Chang asked to compute the same description metric for the baselines. Baselines have no descriptions, so every
cluster of every method (both trees included) gets one written the same way: Qwen2.5-7B-Instruct reads the 20 papers
closest to the cluster centre and writes a 2-3 sentence topic description. Levels L2-L6, mean of 3 seeds.

| Average over L2-L6 | old tree | new tree | k-means | balanced k-means | Ward |
|---|---|---|---|---|---|
| Prof. Chang's metric | 0.2467 | 0.2463 | 0.2408 | **0.2490** | 0.2438 |

All five are within about 0.01 (inside the seed spread). k-means has the highest excess over shuffled; the new tree has the
best top-1 at L5. Files: `analysis/baseline_desc_metric.md` (+ .json, all descriptions in `baseline_desc_cache.json`).
Script: `baseline_desc_metric.py` with `desc_core.py` (Slurm: `run_baseline_desc.sh`, gpu-debug, about 15 min).
Short report: `analysis/Report_for_Sir_Baselines_New_Metric.docx`.

## 5. Folder structure

```
leafaware_256/
├── README.md                 this file
├── .gitignore                keeps the venv, model cache and pip cache out of git
│
├── make_subsets.py           step 1: draw the 256-paper subsets (seeds 1-3) from the full corpus
├── setup_src.py              step 2: copy ../src into ./src and add the leaf-aware similarity (env ALPHA)
├── seed_from.py              step 3: reuse levels 0-1 of the a=1 run of the same seed (keep=1)
├── download_models.py        downloads the 3 models into ./hf_cache (not in git)
├── run_tree.sh               Slurm job: start vLLM, build one tree, evaluate it (env NAME, SEED, ALPHA, FROM)
├── submit_all.sh             the submit pattern for all 12 runs (baseline first, others reuse its levels 0-1)
├── analyze.py                CPU: eta^2 / random / z / p for 5 scores, NMI, purity, text quality, baselines
├── summarize.py              CPU: all summary tables (mean over seeds, wins, paired tests) and figures
├── compare_kmeans.py         CPU: direct ARI/NMI agreement of every tree level with k-means / balanced k-means / Ward
├── tree_lib.py               shared helpers: read a tree, balanced k-means (same logic as analyze.py)
├── description_metrics.py    round 3: Prof. Chang's description metric + shuffled baseline + extra checks + Dasgupta
├── run_desc_metrics.sh       Slurm job for description_metrics.py
├── intrusion.py              round 3: paper-intrusion test with Qwen2.5-7B (trees and baselines)
├── run_intrusion.sh          Slurm job for intrusion.py
├── make_report.js            builds the technical .docx report
├── make_report_sir.js        builds the report written for Prof. Chang
├── make_diagrams.py          draws the two report diagrams (experiment design, merge similarity)
│
├── src/                      patched copy of the main pipeline (only retrieval/blossom_matching.py changed)
├── subsets/
│   └── s1/ s2/ s3/           input.json, orig_ids.json (positions in the 5,286 list), paper_emb/
├── runs/
│   └── s{seed}_a{alpha}/     one folder per run: config.json, results/ (tree.json, evaluation), logs/ (vLLM), outputs/
├── logs/                     Slurm logs of every job (tree jobs, analysis, description metrics, intrusion)
└── analysis/
    ├── results.json          raw numbers from analyze.py (every run, level, score, baseline)
    ├── tables.md             first rating tables printed by analyze.py
    ├── summary.md            all tables (5 scores, per seed, mean +- SD, wins, significance, paired tests)
    ├── summary_tables.json   the same numbers in JSON
    ├── fig_eta2_s{1,2,3}.png per-seed rating figures
    ├── fig_rating_mean.png   rating, mean over seeds
    ├── fig_mean_eta2.png     all 5 scores, mean over seeds
    ├── fig_alpha_sweep_s1.png
    ├── fig_nmi_levels.png    NMI with primary area per level
    ├── fig_diagram_design.png / fig_diagram_similarity.png (+ .svg)   the two diagrams
    ├── kmeans_agreement.md / .json, fig_kmeans_agreement.png         direct agreement with k-means
    ├── description_metrics.md / .json    round 3: Prof. Chang's metric and the description checks
    ├── intrusion.md / .json              round 3: paper-intrusion test
    ├── Report_for_Sir_LeafAware_256.docx / .pdf   report written for Prof. Chang
    └── LeafAware_256_Report.docx / .pdf
```

Not in git (too large, recreated by the scripts): `.venv/`, `hf_cache/` (about 24 GB of models), `.pip_cache/`.

## 6. Getting started after cloning

Everything needed to read the results is in git: all 12 trees (`runs/*/results/tree.json`), their evaluations, the
three subsets and every table and figure in `analysis/`.

```bash
git clone -b leafaware_256 https://github.com/waqi786/All_Papers_5286_2025_Neurips.git
cd All_Papers_5286_2025_Neurips
git lfs install && git lfs pull           # the repository stores data/*.csv and results/**/*.json with Git LFS
cd leafaware_256
```

To **re-run** anything you need a Python environment and the three models (not in git because of their size):

```bash
module load anaconda                      # on Anvil; any Python 3.11 works
python3.11 -m venv .venv && PIP_CACHE_DIR=./.pip_cache .venv/bin/pip install -r ../requirements.txt
.venv/bin/python download_models.py       # Qwen2.5-7B, Qwen2.5-3B, all-mpnet-base-v2 into ./hf_cache (about 24 GB)
```

Not in git and re-created by the scripts: `.venv/`, `hf_cache/`, `.pip_cache/`, and `runs/*/outputs/` (embedding
caches, ignored by the repository's `.gitignore`). The Slurm headers use the account `cis261763-gpu` and the
partition `gpu` / `gpu-debug` (Anvil); change them for your cluster.

## 7. How to reproduce on Anvil

All heavy work runs as Slurm jobs, never on the login node. Submit every job from inside this folder.

```bash
cd leafaware_256
.venv/bin/python make_subsets.py          # 256-paper subsets, seeds 1-3 (already in git)
.venv/bin/python setup_src.py             # patched copy of ../src into ./src (already in git)

# one tree per job (1 GPU); FROM = the a=1 run of the same seed, whose levels 0-1 are reused
sbatch -J la_s1_a1   --export=ALL,NAME=s1_a1,SEED=1,ALPHA=1,FROM= run_tree.sh
sbatch -J la_s1_a0.5 --export=ALL,NAME=s1_a0.5,SEED=1,ALPHA=0.5,FROM=s1_a1 --dependency=afterok:<baseline job id> run_tree.sh
# submit_all.sh shows the same pattern for all 12 runs

.venv/bin/python analyze.py --perm 1000   # review scores, text quality, NMI, baselines (run it as a short Slurm job)
.venv/bin/python summarize.py && .venv/bin/python compare_kmeans.py
sbatch run_desc_metrics.sh                # round 3: Prof. Chang's metric, extra checks, Dasgupta (a few minutes)
sbatch run_intrusion.sh                   # round 3: paper-intrusion test with Qwen2.5-7B (a few minutes)
```

Slurm job IDs of the runs used here: baselines 22266264, 22266265, 22266266; seed 1 sweep 22266270-22266274;
seeds 2-3 22266275-22266278; analysis 22316671; round 3: description metrics 22346760, intrusion 22335862.
All finished as COMPLETED with exit code 0:0.
