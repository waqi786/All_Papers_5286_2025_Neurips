# Review Score vs. Cluster Size

This branch contains the files supplied in the `Revision 2` folder, arranged as a self-contained research snapshot. The notebook and comparison outputs study how review scores relate to cluster size and compare Blossom tree, k-means, Ward, and balanced k-means results.

## Repository structure

```text
.
├── README.md                                      # Project overview, file guide, and usage notes
├── .gitattributes                                 # Git LFS rules for large JSON files
├── neurips_2025.csv                               # NeurIPS 2025 paper and review-score dataset
├── paper_embeddings.npy                           # Numpy paper embedding matrix
├── UF_random_prompts_all_base_blossom.json        # Blossom hierarchy used by the analysis
├── review-scores-blossom-tree-vs-k-means-vs-ward.ipynb # Main analysis notebook
└── review_score_outputs/                          # Packaged analysis code, intermediate data, and results
    ├── compare.py                                 # Comparison analysis script
    ├── review_score_outputs.zip                   # Archive supplied with the output folder
    ├── .virtual_documents/                        # Notebook source metadata
    │   └── __notebook_source__.ipynb              # Notebook source snapshot
    ├── figures/                                   # Generated plots
    │   ├── fig1_score_vs_cluster_size.png          # Review score by cluster size
    │   ├── fig2_cluster_mean_vs_size_L3.png        # Mean score vs. cluster size, level 3
    │   ├── fig2_cluster_mean_vs_size_L4.png        # Mean score vs. cluster size, level 4
    │   ├── fig2_cluster_mean_vs_size_L5.png        # Mean score vs. cluster size, level 5
    │   └── fig3_variance_share_by_size.png          # Variance share across cluster sizes
    ├── repo/                                      # Inputs arranged in the layout expected by compare.py
    │   ├── data/                                  # Analysis input data
    │   │   └── neurips_all.csv                    # NeurIPS paper and review-score table
    │   └── results/                               # Tree and model artifacts used by the script
    │       ├── UF_random_prompts_all_base_blossom.json # Blossom hierarchy input
    │       └── experiments/baselines/
    │           └── paper_embeddings.npy            # Embeddings in the script's expected location
    └── results/                                   # Derived analysis outputs
        ├── clusters.json                           # Cluster membership data
        ├── compare.py                              # Copy of the comparison script
        ├── comparison.json                         # Comparison metrics
        └── partitions_L3_L10.json                  # Partitions for tree levels 3 through 10
```

## Running the comparison script

From the repository root, install the Python packages used by the notebook/script (`numpy`, `pandas`, and `scikit-learn`), then run:

```bash
python review_score_outputs/compare.py review_score_outputs/repo --perm 1000
```

The script reads the supplied dataset, hierarchy, and embeddings from the `repo/` directory and writes derived results and plots under `review_score_outputs/`. The notebook is the primary interactive analysis entry point.

## Large files

`UF_random_prompts_all_base_blossom.json` is larger than GitHub's regular per-file limit, so JSON files are tracked using Git LFS. Install Git LFS and pull the LFS objects after cloning:

```bash
git lfs install
git lfs pull
```
