# Beat the baselines: two new experiments (full 5,286 papers)

Two separate Slurm jobs (gpu partition, account cis261763-gpu). Submit both from this folder:

    sbatch run_hybrid.sh    # Experiment A: Hybrid ROOTS upper levels + intrusion test + navigation (about 2-3 h, limit 5 h)
    sbatch run_nav.sh       # Experiment B: navigation test on the existing trees and Ward (about 1 h, limit 3 h)

**Experiment A (`hybrid_tree.py`).** Keeps the leaf-aware tree (a=0.5) up to a start level and rebuilds the levels
above it with size-aware Ward-Blossom matching on paper centroids (variants starting at L4, L2, L1) or with top-down
balanced bisection (from L2). Topic sentences of the new nodes are written bottom-up with the same common-sentence
prompt and level-aware guidance, so the map stays an entailment hierarchy. Then the intrusion test (same items and code
as `../analysis/full_intrusion_desc.md`) on all methods and the navigation test on every variant.
Results: `results/hybrid_results.md`, `results/hyb_*_tree.json`.

**Experiment B (`nav_test.py`).** Qwen2.5-7B reads a paper and finds it in the map: pick one of the 5 groups of
level 10, then one sub-group at every level down to level 3. Compared: the trees with their own sentences, and the
trees and Ward (nested cuts) with the same LLM descriptions. Results: `results/nav_results.md`.

Both jobs are resumable (generated texts are cached in `results/`).
