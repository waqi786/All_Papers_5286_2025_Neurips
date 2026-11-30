# Paper-intrusion test with text descriptions: trees vs. clustering baselines

**Task.** Qwen2.5-7B-Instruct (greedy) sees 5 papers: 4 from one group and 1 from another group, and must name the intruder. Chance = 0.20.
Every method is tested on the same items. Three conditions:

- **Papers only**: titles and abstracts.
- **With LLM description**: the same prompt writes a description of each group (20 most central papers) for *every* method, so all methods get the same kind of text.
- **With the tree's own summary**: the topic sentence from the map (only possible for the trees).

Methods at the same number of groups K: old tree (α=1), new leaf-aware tree (α=0.5), k-means, balanced k-means (equal-size groups), Ward.

## 1. Full map, 5,286 papers (levels L3-L10, 8,880 prompts, 0 unparsed)

![overall](fig_intrusion_desc_overall.png)

| Method | Papers only | With LLM description | With tree's own summary | Gain from description |
|---|---|---|---|---|
| Old tree (α=1) | 0.436 [0.400, 0.472] | 0.626 [0.592, 0.662] | 0.658 [0.623, 0.692] | +0.189 |
| New tree (α=0.5) | 0.484 [0.447, 0.519] | 0.697 [0.665, 0.731] | 0.693 [0.659, 0.727] | +0.214 |
| k-means | 0.578 [0.541, 0.615] | 0.784 [0.753, 0.814] | - | +0.205 |
| Balanced k-means | 0.554 [0.519, 0.588] | 0.759 [0.728, 0.789] | - | +0.205 |
| Ward | 0.572 [0.532, 0.607] | 0.793 [0.764, 0.822] | - | +0.222 |

Accuracy with 95% bootstrap CI. Per level:

![levels](fig_intrusion_desc_levels.png)

## 2. 256-paper subsets (levels L2-L6, 3 seeds, 12,576 prompts, 0 unparsed)

| Method | Papers only | With LLM description | With tree's own summary | Gain from description |
|---|---|---|---|---|
| Old tree (α=1) | 0.415 [0.384, 0.444] | 0.758 [0.731, 0.782] | 0.674 [0.645, 0.702] | +0.343 |
| New tree (α=0.5) | 0.475 [0.446, 0.507] | 0.795 [0.770, 0.817] | 0.737 [0.709, 0.765] | +0.319 |
| k-means | 0.472 [0.439, 0.502] | 0.783 [0.758, 0.808] | - | +0.312 |
| Balanced k-means | 0.455 [0.424, 0.484] | 0.776 [0.750, 0.801] | - | +0.321 |
| Ward | 0.500 [0.468, 0.531] | 0.828 [0.805, 0.851] | - | +0.328 |

## What the numbers say

1. **Leaf-aware similarity helps in both settings**: new tree > old tree, papers only (+0.048 full, +0.060 subsets) and with descriptions (+0.071 full, +0.037 subsets).
2. **Text descriptions help every method by a similar amount** (about +0.2 on the full map, about +0.3 on the subsets).
3. **On 256 papers the new tree is on par with k-means and balanced k-means** (CIs overlap); Ward is best.
4. **On the full map the flat baselines are higher** (with description: 0.76-0.79 vs. 0.70). The gap is close to zero at L3-L4 and grows from L5 up. Balanced k-means also has equal-size groups and is still higher, so group size is not the reason; the likely reason is that each tree level must pair groups from the level below, while flat clustering re-partitions from scratch at every K.

Full per-level tables: [full_intrusion_desc.md](full_intrusion_desc.md) · [256 subsets](../../leafaware_256/analysis/intrusion_desc.md) · raw numbers: [full JSON](full_intrusion_desc.json), [256 JSON](../../leafaware_256/analysis/intrusion_desc.json) · code: [full_intrusion_desc.py](../full_intrusion_desc.py), [intrusion_desc.py](../../leafaware_256/intrusion_desc.py), [plot script](../plot_intrusion_desc.py)
