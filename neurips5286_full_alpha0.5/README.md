# neurips5286_full_alpha0.5: full NeurIPS 2025 tree with the leaf-aware similarity (a = 0.5)

This folder holds the full-corpus experiment requested by Prof. Haw-Shiuan Chang after the 256-paper study
(`../leafaware_256`): build the whole entailment tree for **all 5,286 NeurIPS 2025 papers** with the new merge
similarity at its default weight **a = 0.5**, evaluate it like the original tree, and compute his new
**description-aware metric** together with a few extra checks. Run by Waqar Ali on Anvil with Slurm.

**All result tables:** [`analysis/full_metrics.md`](analysis/full_metrics.md), [`analysis/full_intrusion.md`](analysis/full_intrusion.md)

## 1. What was done

1. **New similarity** from level 2 upward: `sim(A, B) = 0.5 * cos(text_A, text_B) + 0.5 * cos(mean leaf embedding A, mean leaf embedding B)`.
   The job log confirms it: `[LEAF-AWARE] level 1: sim = 0.500 * cos(text) + 0.500 * cos(mean leaf emb), 2643 nodes`.
2. **Same pipeline as the original tree** (`../scripts/run_pipeline.sh`): Qwen2.5-7B summaries, Qwen2.5-3B judge, all-mpnet-base-v2,
   Blossom matching on a top-30 cosine graph. Levels 0-1 are shared with the original tree, so the two trees differ only
   through the new similarity. The tree is saved every 15 minutes and before the 48 h limit, and the job resubmits itself.
3. **Evaluation** (post-hoc, Qwen2.5-3B) of every node, as for the original tree.
4. **Metrics, old tree (a = 1) vs new tree (a = 0.5)**, plus k-means, balanced k-means and Ward with the same number of groups:
   review-score eta^2 with a random baseline, ARI/NMI agreement with k-means, NMI with the OpenReview primary area,
   Prof. Chang's description metric with a shuffled baseline, contrastive, top-1 area, description retrieval,
   Dasgupta cost, and a paper-intrusion test with Qwen2.5-7B.

Sanity check: the old tree's level-4 rating eta^2 is 0.0865, the same value as in the earlier full-corpus study.

## 2. Main results (all 5,286 papers)

| Measure | New tree (a = 0.5) vs old tree (a = 1) |
|---|---|
| Agreement with k-means (ARI) | **higher at every level 3-10** (e.g. L4: 0.224 vs 0.166) |
| Match with OpenReview primary areas (NMI) | **higher at every level 2-11** (e.g. L7: 0.235 vs 0.189) |
| Prof. Chang's description metric | higher at L2-L8; minus shuffled: higher at L2-L6 |
| Paper-intrusion test (chance 0.20) | **0.587 vs 0.497** (papers only), **0.760 vs 0.710** (with node summary); k-means 0.607, balanced 0.610, Ward 0.637 |
| Review score eta^2 | better at low levels (rating L2-L3, quality L3-L8); rating worse at L4-L10; k-means / Ward still above both trees from L4 |
| Dasgupta cost / random tree | about the same: 0.9963 vs 0.9949 (Ward 0.9421) |

## 3. Folder structure

```
neurips5286_full_alpha0.5/
├── README.md                       this file
├── .gitignore                      keeps the two raw >100 MB JSON files and caches out of git (gzipped copies are in)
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
│   ├── paper_embeddings.npy        all-mpnet-base-v2 embeddings of the 5,286 papers
│   └── partitions.json             paper ids in the same order as the embeddings
├── src/                            copy of the patched pipeline (only retrieval/blossom_matching.py differs from ../src)
├── runs/full_a0.5/
│   ├── config.json                 name, alpha, source of levels 0-1
│   ├── results/
│   │   ├── tree.json.gz            THE NEW FULL TREE (gzipped; 104.5 MB unzipped)
│   │   ├── eval_outputs/
│   │   │   └── tree_eval.json.gz   post-hoc evaluation of every node (gzipped; 112.2 MB unzipped)
│   │   ├── UF_random_prompts_all_base.json   pipeline input copy
│   │   └── .tree_done, .eval_done  completion markers
│   ├── outputs/                    embedding cache of the node texts
│   └── logs/                       vLLM server logs (7B and 3B)
├── logs/                           Slurm logs of the tree job and the metrics job
└── analysis/
    ├── full_metrics.md / .json     all tables: eta^2 (5 scores), description metrics, NMI, ARI, Dasgupta
    └── full_intrusion.md / .json   paper-intrusion test
```

To get the raw JSON files back:

```bash
gunzip -k runs/full_a0.5/results/tree.json.gz runs/full_a0.5/results/eval_outputs/tree_eval.json.gz
```

Shared, read only: `../results/UF_random_prompts_all_base_blossom.json` (original tree), `../results/experiments/baselines/`
(paper embeddings), `../leafaware_256/.venv` and `../leafaware_256/hf_cache` (Python env and models, not in git).

## 4. How to run (Anvil)

```bash
cd neurips5286_full_alpha0.5
sbatch run_full.sh            # tree + evaluation (resubmits itself), then submits run_full_metrics.sh automatically
sbatch run_full_metrics.sh    # only the metrics, if the tree already exists
```

Slurm jobs used here: tree + evaluation 22346759, metrics 22386256 (both COMPLETED, exit 0:0).
