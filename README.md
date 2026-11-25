# Branch `leafaware_256`: leaf-aware similarity on 256-paper NeurIPS 2025 subsets

> This branch adds one experiment on top of `main`. All new work is in the folder [`leafaware_256/`](leafaware_256/);
> its [README](leafaware_256/README.md) explains the setup, all results, the full folder structure and how to re-run everything.
> The rest of the repository is the same as `main`, which is untouched.
> The full 5,286-paper tree with a = 0.5 is in the branch [`neurips5286_full_alpha0.5`](https://github.com/waqi786/All_Papers_5286_2025_Neurips/tree/neurips5286_full_alpha0.5).

Requested by Prof. Haw-Shiuan Chang, done by Waqar Ali (GitHub [`waqi786`](https://github.com/waqi786)) on the Anvil
cluster (Purdue, ACCESS) with Slurm.

| What | Where |
|---|---|
| Setup, results, folder structure, how to re-run | [`leafaware_256/README.md`](leafaware_256/README.md) |
| All tables (rounds 1-2) | [`leafaware_256/analysis/summary.md`](leafaware_256/analysis/summary.md) |
| Agreement with k-means (ARI/NMI) | [`leafaware_256/analysis/kmeans_agreement.md`](leafaware_256/analysis/kmeans_agreement.md) |
| Round 3: Prof. Chang's description metric and extra checks | [`leafaware_256/analysis/description_metrics.md`](leafaware_256/analysis/description_metrics.md) |
| Round 3: paper-intrusion test | [`leafaware_256/analysis/intrusion.md`](leafaware_256/analysis/intrusion.md) |
| Reports | [`leafaware_256/analysis/`](leafaware_256/analysis/) (.docx and .pdf) |

## Getting started

```bash
git clone -b leafaware_256 https://github.com/waqi786/All_Papers_5286_2025_Neurips.git
cd All_Papers_5286_2025_Neurips
git lfs install && git lfs pull           # data/*.csv and results/**/*.json are stored with Git LFS
cd leafaware_256                          # then see README.md there, sections 6-7
```
