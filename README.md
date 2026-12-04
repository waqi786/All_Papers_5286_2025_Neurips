
<div align="center">

<img src="docs/diagrams/banner.svg" width="100%" alt="ROOTS"/>

# 🌸 ROOTS: An Ultra-Fine-Grained Entailment Map of Papers with Reviewer Scores

> **ROOTS** is the code for the NAACL 2027 System Demonstrations paper *ROOTS: An Ultra-Fine-Grained Entailment Map of Papers with Reviewer Scores*. It builds the entailment map over 5,286 NeurIPS 2025 papers. The repository name and some file paths keep the earlier project name (Paper Tree / Blossom). The paper's base map is on `main`. The leaf-aware similarity (α = 0.5) and the level-aware prompt are on branch `neurips5286_full_alpha0.5`.

### Hierarchical Clustering with Blossom Matching · LLM Common Summaries · LLM Evaluation · Interactive Viewer

🎓 **Carried out under the supervision and kind guidance of [Professor Haw-Shiuan Chang](https://www.linkedin.com/in/haw-shiuan-chang-95172874/)**

**A complete, resumable research pipeline that organises 5,286 NeurIPS papers into a bottom-up tree. Similar papers are paired with Edmonds' Blossom algorithm on a Top-K similarity graph, every parent node is a common summary of its children written by Qwen2.5-7B, every summary is scored by Qwen2.5-3B, the official NeurIPS review scores are attached to every paper, and the whole tree can be explored in an interactive browser viewer. The main pipeline uses only locally served open models.**

![Papers](https://img.shields.io/badge/Papers-5%2C286-2a78d6?style=for-the-badge)
![Models](https://img.shields.io/badge/Qwen2.5-7B%20%2B%203B-eb6834?style=for-the-badge)
![Open models](https://img.shields.io/badge/Main%20pipeline-open%20models-008300?style=for-the-badge)
![Resumable](https://img.shields.io/badge/Runs-resumable-6250d6?style=for-the-badge)

![Python](https://img.shields.io/badge/Python-3.11-2a78d6?logo=python&logoColor=white)
![vLLM](https://img.shields.io/badge/Serving-vLLM%200.11-eb6834)
![SLURM](https://img.shields.io/badge/HPC-SLURM%20%7C%20Purdue%20Anvil-2a78d6)
![Matching](https://img.shields.io/badge/Matching-Edmonds%20Blossom-eb6834)
![Git LFS](https://img.shields.io/badge/Large%20files-Git%20LFS-6250d6?logo=git&logoColor=white)

**[Results](#-results)** · **[Figures](#-figures)** · **[How it works](#-end-to-end-pipeline)** · **[Run it](#-installation)** · **[Viewer](#-the-viewer)**

</div>

---

> **Judge-validation branch.** This branch adds the judge-validation check in [`judge_validation/`](judge_validation/). It compares the Qwen2.5 judges (3B, 14B, 32B, 72B) and GPT-6 Luna on the 59-node subset described in the paper (Appendix E). The report in `judge_validation/results/report.md` uses Qwen2.5-72B as the reference. The GPT-6 Luna API key is not in this repository. The main pipeline and the paper use the base map on `main`.

## 📑 Table of Contents

1. [Overview](#-overview)
2. [Highlights](#-highlights)
3. [Design Principles](#-design-principles)
4. [Results](#-results)
5. [Figures](#-figures)
6. [From One Paper to the Root](#-from-one-paper-to-the-root)
7. [The Summary Prompt](#-the-summary-prompt)
8. [Metrics](#-metrics)
9. [System Architecture](#-system-architecture)
10. [End-to-End Pipeline](#-end-to-end-pipeline)
11. [Stage-by-Stage Breakdown](#-stage-by-stage-breakdown)
12. [Saving, Resuming and Auto-Resubmission](#-saving-resuming-and-auto-resubmission)
13. [HPC Execution (SLURM + vLLM)](#-hpc-execution-slurm--vllm)
14. [Repository Structure](#-repository-structure)
15. [File-by-File Reference](#-file-by-file-reference)
16. [Data Flow: Inputs & Outputs](#-data-flow-inputs--outputs)
17. [Tree Data Model](#-tree-data-model)
18. [The Viewer](#-the-viewer)
19. [Two Ways to Use This Repository](#-two-ways-to-use-this-repository)
20. [Installation](#-installation)
21. [How to Run](#-how-to-run)
22. [Monitoring a Run](#-monitoring-a-run)
23. [Troubleshooting](#-troubleshooting)
24. [Large Files & Git LFS](#-large-files--git-lfs)
25. [Follow-up Experiments](#-follow-up-experiments)
26. [Limitations & Next Steps](#-limitations--next-steps)
27. [Reproducibility Checklist](#-reproducibility-checklist)
28. [Acknowledgements](#-acknowledgements)
29. [Supervision & Author](#-supervision--author)

---

## 🔭 Overview

### The problem

Every year thousands of papers are accepted at NeurIPS. Reading them one by one is impossible, and flat keyword clustering loses the **hierarchy** of research: broad areas contain sub-areas, which contain tight groups of closely related papers.

### The idea

Build a **tree** from the bottom up:

| Part of the tree | What it contains |
|---|---|
| 🍃 **Leaves** | Individual papers (title + abstract) |
| 🌿 **Internal nodes** | An **LLM-written common summary** of what its children share |
| 🌳 **Higher levels** | Progressively broader, more abstract research themes |
| 🌸 **Root** | One summary of the entire NeurIPS collection |

At every level, nodes are paired with **maximum-weight matching** (Edmonds' Blossom algorithm), so that the total similarity of all pairs is as high as possible. Each pair becomes one parent node, and the process repeats until a single root remains. A node that cannot be matched on an odd level is attached to the parent whose sentence the LLM judge ranks closest, so that parent has three children. Five parents in the tree have three children, and the third child of each is not scored separately.

<p align="center"><img src="docs/diagrams/tree_levels.svg" width="100%" alt="From papers to one root"/></p>

### What makes it work at this scale

```mermaid
mindmap
  root(("ROOTS"))
    Data
      5,286 papers
      Titles and abstracts
      Official review scores
    Retrieval
      Sentence embeddings
      Top-30 sparse graph
      About 175x fewer edges
    Pairing
      Edmonds Blossom
      Maximum-weight matching
      Bottom-up levels
    LLM
      Qwen2.5-7B writes summaries
      Qwen2.5-3B evaluates
      Served locally with vLLM
    Robustness
      Saved every 15 minutes
      Exact resume
      Automatic SLURM resubmission
    Visualisation
      Real review score colours
      LLM metric colours
      Radial and top-down views
```

---

## ✨ Highlights

| | Metric | Value |
|---|---|---|
| 📄 | Papers (leaf nodes) | **5,286** (every NeurIPS paper with at least 3 reviews) |
| 🌳 | Tree | Built bottom-up, **12 merge levels** (level 0 = papers, level 12 = root) |
| 🔗 | Similarity graph | Top-**30** neighbours per node (~**175×** fewer edges than a complete graph) |
| ✍️ | Summary model | **Qwen2.5-7B-Instruct**, local vLLM server (port 8000) |
| 🧪 | Evaluation model | **Qwen2.5-3B-Instruct**, local vLLM server (port 8001) |
| 💸 | Paid APIs | **None in the main pipeline.** GPT-6 Luna was used only for an optional judge-validation check on 59 nodes (paper Appendix E). Its key is not in this repository |
| 📏 | LLM metrics | Entailment (in-tree), specificity, faithfulness, informativeness (post-hoc) |
| ⭐ | Review dimensions | Rating, quality, clarity, significance, originality (mean and variance) |
| 💾 | Safety | Saved after every stage, every 15 min and before the SLURM time limit |
| 🔁 | Resume | Restarts at the exact level and stage where a job stopped |
| 🖥️ | Compute | One GPU node on Purdue **Anvil** (SLURM); tree ≈ 35 h, evaluation ≈ 13 h |

---

## 🧭 Design Principles

| Goal | How the pipeline achieves it |
|---|---|
| Nodes become **more abstract** toward the root | One NeurIPS common-abstract prompt, **identical at every level**, asks only for what both inputs share ("This work …"); a summary is rewritten once when it is not supported by both children |
| Parents should not just **repeat one child** | The prompt requires a common abstract of both inputs; entailment by **both** children (entail_2 = weaker child) is checked for every summary |
| **Trustworthy numbers** | A judge call is retried up to 5 times; if it still fails, the step stops - no score is ever invented |
| **Real review scores** in the viewer | Every paper is matched to `data/neurips_all.csv` by its whole title (abstract as fallback); internal nodes show the average of their papers |
| **Free and local** | Qwen2.5-7B (summaries) and Qwen2.5-3B (evaluation) served with vLLM on the same GPU; no API keys in the main pipeline |
| **Long runs never lose work** | Saved after every stage, every 15 minutes and before the SLURM time limit; exact resume and automatic resubmission |

---

## 📊 Results

Everything in this section is **generated by `scripts/make_figures.py` from the result files** (`results/`, `data/`, `src/`) and stored in `docs/run_stats.json` - no number is typed in by hand.

<!-- REVIEWS_START (generated by scripts/make_figures.py - do not edit by hand) -->
**5,286** papers · mean rating min **3.00**, median **4.25**, max **6.00** · 5 review dimensions
<!-- REVIEWS_END -->

**How to read the table**

| Column | Meaning |
|---|---|
| Papers / node | Average number of papers in the subtree of a node at that level |
| Words (mean) | Average length of the node text (abstract for level 0, common summary above) |
| entail₁ / entail₂ | In-tree support of a summary by its children: mean over the children / the weaker child (Qwen2.5-3B, 0-1) |
| Faithful. / Informat. | Post-hoc: is the summary true for / informative about papers sampled from its subtree (Qwen2.5-3B, 0-1) |
| Spec. faithful. / informat. | The same two questions for a close **outside** paper; **lower = more specific** |
| Near / exact copies | Parents whose text is > 80 % identical / exactly identical to one child's text |

<!-- STATS_START (generated by scripts/make_figures.py - do not edit by hand) -->
**Per-level results** (also in `docs/run_stats.json`)

| Level | Nodes | Papers / node | Words (mean) | entail₁ | entail₂ | Faithful. | Informat. | Spec. faithful. | Spec. informat. | Near / exact copies |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0** (papers) | 5,286 | 1 | 190.8 | – | – | – | – | – | – | – |
| **1** | 2,643 | 2 | 31.6 | 0.74 | 0.69 | 0.48 | 0.54 | 0.31 | 0.20 | 0 / 0 |
| **2** | 1,321 | 4.0 | 25.2 | 0.79 | 0.75 | 0.40 | 0.37 | 0.34 | 0.25 | 24 / 0 |
| **3** | 660 | 8.0 | 24.0 | 0.80 | 0.76 | 0.37 | 0.28 | 0.35 | 0.26 | 35 / 0 |
| **4** | 330 | 16.0 | 24.0 | 0.81 | 0.79 | 0.34 | 0.22 | 0.33 | 0.23 | 23 / 0 |
| **5** | 165 | 32.0 | 24.2 | 0.80 | 0.76 | 0.33 | 0.19 | 0.32 | 0.23 | 13 / 0 |
| **6** | 82 | 64.5 | 25.6 | 0.80 | 0.77 | 0.29 | 0.14 | 0.32 | 0.22 | 7 / 0 |
| **7** | 41 | 128.9 | 25.0 | 0.79 | 0.74 | 0.23 | 0.08 | 0.28 | 0.15 | 2 / 0 |
| **8** | 20 | 264.3 | 24.6 | 0.77 | 0.73 | 0.29 | 0.08 | 0.26 | 0.10 | 1 / 0 |
| **9** | 10 | 528.6 | 24.5 | 0.74 | 0.68 | 0.18 | 0.09 | 0.33 | 0.13 | 1 / 0 |
| **10** | 5 | 1,057.2 | 26.4 | 0.62 | 0.48 | 0.27 | 0.12 | 0.18 | 0.12 | 1 / 0 |
| **11** | 2 | 2,643 | 30.0 | 0.85 | 0.85 | 0.23 | 0.03 | 0.00 | 0.00 | 0 / 0 |
| **12** (root) | 1 | 5,286 | 28.0 | 0.80 | 0.75 | 0.30 | 0.10 | – | – | 0 / 0 |
| **all summaries** | **5,280** | | | | **0.72** | **0.42** | **0.42** | **0.33** | **0.22** | **107 / 0** |

**Root summary** (level 12, all 5,286 papers):

> This work and related studies develop computational and machine learning methods for enhancing performance and decision-making in dynamic environments, incorporating techniques such as reinforcement learning, optimization, and regularization.

**The 2 summaries directly below the root** (level 11):

> *(2,208 papers)* This work investigates methods to enhance and optimize performance, robustness, and efficiency in neural networks and natural language processing models using techniques such as optimization, attention mechanisms, training methodologies, and reinforcement learning.
>
> *(3,078 papers)* This work and related studies develop computational and machine learning methods for enhancing understanding and decision-making in dynamic environments, incorporating techniques such as reinforcement learning and regularization methods.
<!-- STATS_END -->

---

## 📈 Figures

All figures are drawn from the real result files by `scripts/make_figures.py` - vector **SVG** (sharp at any zoom) plus a **3840 × 2160 PNG** in `docs/figures/png/`.

<p align="center"><img src="docs/figures/overview.svg" width="100%" alt="Figure 1 - overview"/></p>

> **Figure 1 - The tree at a glance.** (a) Every level roughly halves the number of nodes until one root remains. (b) Summary length (mean, median and 10th-90th percentile) per level - summaries stay short and general all the way up. (c) In-tree entailment: how well each summary is supported by its children; summaries with entail₂ ≤ 0.4 are rewritten once. (d) Post-hoc faithfulness / informativeness against papers sampled from the subtree, and specificity against a close outside paper.

<p align="center"><img src="docs/figures/metrics_heatmap.svg" width="100%" alt="Figure 2 - metric heat map"/></p>

> **Figure 2 - Every LLM metric at every level.** One cell per level and metric (mean score); orange = low, blue = high. For the two specificity rows a lower value is better - the summary fits its own subtree, not an outside paper.

<p align="center"><img src="docs/figures/review_scores.svg" width="100%" alt="Figure 3 - review scores"/></p>

> **Figure 3 - Official NeurIPS review scores.** (a) Mean reviewer rating per paper. (b) The four review dimensions. These scores colour the nodes of the interactive viewer.

---

## 🧵 From One Paper to the Root

How the text becomes more general level by level - one real paper and every node above it, taken from the finished tree:

<!-- PATH_START (generated by scripts/make_figures.py - do not edit by hand) -->
One real paper followed from its leaf to the root (each row is the node's own text):

| Level | Papers below | Text |
|---:|---:|---|
| 0 | 1 | Conditional Distribution Compression via the Kernel Conditional Mean Embedding. Existing distribution compression methods, like Kernel Herding (KH), were originally developed for unlabelled data. However, no existing approach directly compresses the conditional distribution of *labelled* data. To address this gap, we first introduce the *Average Maximum Conditional Mean Discrepancy* (AMCMD), a metric for comparing co… |
| 1 | 2 | This work focuses on developing scalable and model-agnostic methods for data-related tasks in machine learning, including distribution compression and data valuation. |
| 2 | 4 | This work develops scalable and efficient methods for data-related tasks in machine learning, including distribution compression, data valuation, and feature importance estimation, ensuring provable accuracy and computational efficiency. |
| 3 | 8 | This work addresses computational efficiency and performance in machine learning through scalable methods for various tasks such as distribution compression, data valuation, and feature importance estimation, while ensuring provable accuracy and managing computational budgets and memory. |
| 4 | 16 | This work focuses on scalable methods for improving computational efficiency and performance in machine learning, including aspects such as distribution compression, data valuation, feature importance estimation, and data attribution, while maintaining provable accuracy and scalability. |
| 5 | 32 | This work focuses on developing methods to enhance computational efficiency and performance in machine learning while preserving accuracy and uncertainty estimation. |
| 6 | 64 | This work investigates strategies to improve computational efficiency and performance in machine learning tasks while maintaining accuracy and uncertainty estimation through enhanced data handling, feedback mechanisms, and advanced training techniques. |
| 7 | 160 | This work investigates machine learning techniques to enhance computational efficiency and decision-making in complex systems while maintaining accuracy and safety. |
| 8 | 416 | This work investigates techniques to improve efficiency, stability, robustness, and performance in complex systems and machine learning applications. |
| 9 | 672 | This work investigates techniques to enhance efficiency, performance, and robustness in complex systems and neural networks across various applications and environments. |
| 10 | 1,184 | This work investigates methods to enhance efficiency, performance, and robustness in various applications and fields including neural networks and natural language processing. |
| 11 | 2,208 | This work investigates methods to enhance and optimize performance, robustness, and efficiency in neural networks and natural language processing models using techniques such as optimization, attention mechanisms, training methodologies, and reinforcement learning. |
| 12 | 5,286 | This work and related studies develop computational and machine learning methods for enhancing performance and decision-making in dynamic environments, incorporating techniques such as reinforcement learning, optimization, and regularization. |
<!-- PATH_END -->

---

## ✍️ The Summary Prompt

The **same prompt is used at every level** of the tree (Qwen2.5-7B, `src/common_summary_generation/summarize.py`). The model's answer between `(start)` and `(end)` becomes the parent's text.

<!-- PROMPT_START (generated by scripts/make_figures.py - do not edit by hand) -->
**System prompt**

```text
You are a scientific editor who writes concise, faithful summaries that generalize two scientific abstracts A and B. Every claim must be supported by both abstracts.
```

**User prompt** - `{story1}` and `{story2}` are the texts of the two children:

```text
You will be given two scientific abstracts (Abstract A and Abstract B). Your task is to generate a common Abstract C where Abstract C is implied by BOTH Abstract A and Abstract B. Every detail in Abstract C must be directly supported by BOTH Abstract A and Abstract B.

Rules:
- Abstract C must be a scientific summary sentence or paragraph, NOT a writing task, instruction, or request.
- The more similar Abstract A and B are, the longer Abstract C can be. The more different they are, the more general Abstract C should be.
- If A and B share no specific finding, method, or topic, write ONE concise sentence capturing their shared broader research area.
- NEVER invent facts, methods, numbers, datasets, or findings not present in both abstracts.
- Begin your Abstract C with "(start)" and end with "(end)."

Example 1 (Dissimilar subfields):
Abstract A: "This paper presents the first machine translation system for English-Pnar, achieving BLEU 14.97 Pnar-to-English."
Abstract B: "We propose a sentiment analysis model for Hausa using AfriBERTa, outperforming baselines on NaijaSenti."
Abstract C: (start) This work develops natural language processing systems for under-resourced languages. (end)

Example 2 (Moderately similar):
Abstract A: "We fine-tune mBERT for POS tagging on Kyrgyz, achieving 91% accuracy."
Abstract B: "We pretrain maiBERT for Maithili, achieving 87.02% on news classification."
Abstract C: (start) This work develops language-specific BERT models for under-resourced South and Central Asian languages and evaluates them on downstream NLP tasks. (end)

Example 3 (Very similar):
Abstract A: "We compare rule-based, MT, and LLM approaches for Zarma GEC, with M2M100 achieving 95.82% detection rate."
Abstract B: "We study GEC for Zarma using rule-based, MT, and LLM approaches, validating on Bambara."
Abstract C: (start) This work compares rule-based, machine translation, and large language model approaches for grammatical error correction in West African low-resource languages. (end)

Now carry out this task and output Abstract C for the following:

Abstract A: {story1}
Abstract B: {story2}
```
<!-- PROMPT_END -->

---

## 📐 Metrics

| Metric | Computed | Judge input | Score | Better |
|---|---|---|---|---|
| **entail₁** | in-tree, every level | the summary vs. each child | mean over the children | higher |
| **entail₂** | in-tree, every level | the summary vs. each child | the weaker child | higher |
| **Specificity** | in-tree, every level | the summary vs. a close outside node ("third" neighbour) | 0-1 | lower |
| **Faithfulness** | post-hoc, finished tree | the summary vs. papers sampled from its subtree | 0-1 | higher |
| **Informativeness** | post-hoc, finished tree | the summary vs. papers sampled from its subtree | 0-1 | higher |
| **Specificity (faithfulness / informativeness)** | post-hoc, finished tree | the summary vs. a close outside paper | 0-1 | lower |

All judgements are made by **Qwen2.5-3B-Instruct** (local vLLM, port 8001). Each judge answer contains a `Score:` and a `Reason:`; both are stored on the node (`evaluation*` fields) so every number can be traced back to the model's explanation.

---

## 🏛️ System Architecture

```mermaid
flowchart TB
    subgraph L1["📦 Data Layer"]
        D1[("data/neurips_all.csv")]
        D2[("results/UF_random_prompts_all_base.json")]
    end

    subgraph L2["🧠 Core Layer (src/)"]
        R["retrieval/<br/>embeddings · Top-K graph · Blossom · third neighbour"]
        S["common_summary_generation/<br/>common summaries (7B)"]
        E["evaluation/<br/>in-tree + post-hoc scoring (3B)"]
        T["tree.py<br/>Tree · Level · Node"]
    end

    subgraph L3["⚙️ Orchestration (src/main_all_base.py + scripts/)"]
        M["main_all_base.py<br/>resumable tree builder"]
        J["run_pipeline.sh<br/>SLURM job · auto-resubmit"]
        H["status.sh<br/>health check"]
    end

    subgraph L4["🤖 Local Model Serving (vLLM)"]
        V1(["Qwen2.5-7B · port 8000"])
        V2(["Qwen2.5-3B · port 8001"])
    end

    subgraph L5["🎨 Presentation (visualisation/ + docs/)"]
        B["build_viewer.py<br/>real review scores"]
        W[["viewer_5286.html"]]
        F["make_figures.py<br/>figures + tables"]
    end

    J --> M
    M --> R & S & E & T
    S <--> V1
    R <--> V1
    E <--> V2
    D1 --> D2 --> M
    M --> B --> W
    D1 --> B
    M --> F
    H -.-> J

    classDef data fill:#E8F1FF,stroke:#2F6FDB,color:#0B2A5B
    classDef core fill:#FFF4E5,stroke:#E08A00,color:#4A2C00
    classDef orch fill:#FDECEC,stroke:#D64545,color:#5B0B0B
    classDef llm fill:#F3E8FF,stroke:#7B3FE4,color:#2E0B5B
    classDef ui fill:#E9F9EE,stroke:#1E9E50,color:#0B3D1E
    class D1,D2 data
    class R,S,E,T core
    class M,J,H orch
    class V1,V2 llm
    class B,W,F ui
```

---

## 🗺️ End-to-End Pipeline

<p align="center"><img src="docs/diagrams/pipeline.svg" width="100%" alt="How the tree is built"/></p>

<details>
<summary><b>Detailed flowchart (every script and file)</b></summary>

```mermaid
flowchart TD
    subgraph S1["🧾 Stage 1 · Data Preparation"]
        A1[("data/neurips_all.csv")]
        A2["scripts/make_input.py<br/>papers with ≥ 3 reviews, shuffled (seed 42)"]
        A3[("results/UF_random_prompts_all_base.json")]
        A1 --> A2 --> A3
    end

    subgraph S2["🌳 Stage 2 · One Level of the Tree (repeated)"]
        B1["third_neighbor.py<br/>embeddings + outside neighbour"]
        B2["blossom_matching.py + topk_graph.py<br/>Top-30 graph · max-weight matching"]
        B3["summarize.py<br/>common summary per pair (7B)"]
        B4["simple_eval.py<br/>entailment (3B) · rewrite weak pairs once"]
        B5["simple_eval.py<br/>specificity (3B)"]
        B6["promote + reassign unmatched"]
        B7{"More than one<br/>node left?"}
        B1 --> B2 --> B3 --> B4 --> B5 --> B6 --> B7
    end

    subgraph S3["🧪 Stage 3 · Post-hoc Evaluation"]
        E1["evaluate.py<br/>faithfulness · informativeness · specificity (3B)"]
        E2[("results/eval_outputs/…_eval.json")]
        E1 --> E2
    end

    subgraph S4["🎨 Stage 4 · Viewer and Figures"]
        F1["build_viewer.py<br/>real review scores + LLM metrics"]
        F2[["visualisation/viewer_5286.html"]]
        F3["make_figures.py"]
        F4[("docs/figures · docs/diagrams · run_stats.json · README tables")]
        F1 --> F2
        F3 --> F4
    end

    A3 --> B1
    B7 -- "Yes · next level" --> B1
    B7 -- "No · root reached" --> T[("results/UF_random_prompts_all_base_blossom.json")]
    T --> E1
    E2 --> F1
    A1 -. "official review scores" .-> F1
    E2 --> F3

    classDef data fill:#E8F1FF,stroke:#2F6FDB,color:#0B2A5B
    classDef proc fill:#FFF4E5,stroke:#E08A00,color:#4A2C00
    classDef out fill:#E9F9EE,stroke:#1E9E50,color:#0B3D1E
    class A1,A3,E2,T,F4 data
    class A2,B1,B2,B3,B4,B5,B6,E1,F1,F3 proc
    class F2 out
```


</details>

---

## 🔬 Stage-by-Stage Breakdown

### Stage 1 - Data Preparation

**Goal:** turn the NeurIPS table into the list of leaf nodes the tree builder reads.

```mermaid
flowchart LR
    R[("neurips_all.csv")] --> P1["Keep papers with<br/>≥ 3 reviews"]
    P1 --> P2["Text = title + '. ' + abstract"]
    P2 --> P3["Shuffle with<br/>seed 42"]
    P3 --> J[("UF_random_prompts_all_base.json<br/>level 0 · 5,286 leaves")]
```

| Script | Reads | Writes |
|---|---|---|
| `scripts/make_input.py` | `data/neurips_all.csv` | `results/UF_random_prompts_all_base.json` |

The input file in this repository is exactly the file used for the run, so this step only needs to be repeated for a new dataset.

---

### Stage 2 - Retrieval & the Top-K Similarity Graph

Matching on a **complete graph** is expensive: every node is connected to every other node. The retrieval stage embeds every node with `all-mpnet-base-v2` and keeps only the **30 strongest edges per node**.

```
Complete graph   = n(n − 1) / 2   = 5,286 × 5,285 / 2   = 13,968,255 edges
Top-30 graph     (undirected, merged neighbour lists) =     79,889 edges
Reduction        ≈ 13,968,255 / 79,889                  ≈ 175×
```

```mermaid
flowchart LR
    subgraph Full["❌ Complete graph - every pair"]
        direction TB
        f1((A)) --- f2((B))
        f1 --- f3((C))
        f1 --- f4((D))
        f1 --- f5((E))
        f2 --- f3
        f2 --- f4
        f2 --- f5
        f3 --- f4
        f3 --- f5
        f4 --- f5
    end
    subgraph Sparse["✅ Top-K graph - nearest only"]
        direction TB
        s1((A)) --- s2((B))
        s2 --- s3((C))
        s3 --- s4((D))
        s4 --- s5((E))
        s1 --- s3
    end
    Full -- "keep K strongest<br/>edges per node" --> Sparse
```

`third_neighbor.py` also picks, for every node, a close **outside** node (the "third" neighbour). It is used later to measure **specificity**: a good summary should describe its own children better than this outside node.

| File | Role |
|---|---|
| `src/retrieval/third_neighbor.py` | Embeddings (cached in `outputs/`) and the outside "third" neighbour of every node |
| `src/retrieval/topk_graph.py` | Builds the sparse Top-K similarity graph |
| `src/retrieval/blossom_matching.py` | Max-weight matching; at level 0 the papers are compared through short main ideas written by Qwen2.5-7B |

---

### Stage 3 - Blossom Matching & Bottom-Up Tree Building

`blossom_matching.py` runs **maximum-weight matching** (Edmonds' Blossom algorithm). Every node gets **at most one partner**, chosen so that the **sum of similarities across all pairs is maximised** - not just the greedy best pair first.

```mermaid
sequenceDiagram
    autonumber
    participant M as main_all_base.py
    participant R as retrieval/
    participant S as summarize.py
    participant Q7 as vLLM Qwen2.5-7B
    participant E as simple_eval.py
    participant Q3 as vLLM Qwen2.5-3B
    participant T as tree.py

    M->>T: Level 0 = 5,286 papers
    loop Until a single root remains
        M->>R: third neighbour + Top-30 graph + Blossom
        R-->>M: Pairs
        M->>S: Common summary for every pair
        S->>Q7: Prompt with both texts
        Q7-->>S: "This work …" summary
        M->>E: Entailment of every summary
        E->>Q3: Judge prompts
        Q3-->>E: Scores
        Note over M,S: pairs with entail_2 ≤ 0.4 are rewritten once and re-judged
        M->>E: Specificity against the third neighbour
        M->>T: Promote parents · reassign unmatched node · save
    end
    M-->>M: Root reached → post-hoc evaluation
```

**How a tree grows:**

```mermaid
flowchart BT
    P1["📄 Paper 1"] --> N1["Summary A"]
    P2["📄 Paper 2"] --> N1
    P3["📄 Paper 3"] --> N2["Summary B"]
    P4["📄 Paper 4"] --> N2
    P5["📄 Paper 5"] --> N3["Summary C"]
    P6["📄 Paper 6"] --> N3
    P7["📄 Paper 7"] --> N4["Summary D"]
    P8["📄 Paper 8"] --> N4
    N1 --> M1["Theme AB"]
    N2 --> M1
    N3 --> M2["Theme CD"]
    N4 --> M2
    M1 --> ROOT["🌸 Root"]
    M2 --> ROOT

    classDef leaf fill:#E8F1FF,stroke:#2F6FDB,color:#0B2A5B
    classDef mid fill:#FFF4E5,stroke:#E08A00,color:#4A2C00
    classDef top fill:#F3E8FF,stroke:#7B3FE4,color:#2E0B5B
    class P1,P2,P3,P4,P5,P6,P7,P8 leaf
    class N1,N2,N3,N4,M1,M2 mid
    class ROOT top
```

The exact number of nodes at every level is in the [Results](#-results) table.

---

### Stage 4 - Common Summary Generation

```mermaid
flowchart LR
    A["Child A text"] --> PR["NeurIPS common-abstract prompt<br/>(same at every level)"]
    B["Child B text"] --> PR
    PR --> API["Qwen2.5-7B<br/>vLLM · port 8000"]
    API --> X["Text between (start) … (end)"]
    X --> NODE["Stored as the parent's text"]
```

* The prompt asks for **one common abstract** of the two inputs that starts with "This work …" and contains only what both share.
* The **same prompt is used at every level** - no level-specific wording.
* Requests run in parallel threads with a 300 s timeout per call and a tqdm progress bar (`L<level> summaries (7B)`).

| File | Role |
|---|---|
| `src/common_summary_generation/summarize.py` | Prompt, generation, extraction of the summary, entail_2 helper |

---

### Stage 5 - LLM Evaluation

| Metric | When | Question it answers |
|---|---|---|
| **entail_1 / entail_2** | in-tree, every level | Is the common summary supported by each child? (mean / weaker child) |
| **Specificity** | in-tree, every level | Does the summary fit its children better than a close outside paper? |
| **Faithfulness** | post-hoc | Is the summary true for papers sampled from its subtree? |
| **Informativeness** | post-hoc | Does the summary tell you what those papers are about? |
| **Specificity (faithfulness / informativeness)** | post-hoc | The same two questions for an outside paper (lower = more specific) |

Every judge call is retried with back-off, so one slow request cannot stall a job running over thousands of nodes - and a call that still fails stops the step instead of writing an invented score:

```mermaid
flowchart TD
    S["Send scoring request (3B)"] --> W{"Answer within<br/>timeout?"}
    W -- Yes --> V{"Valid score?"}
    V -- Yes --> SAVE["✅ Save score on node"]
    V -- No --> R
    W -- No --> R{"Attempts left?<br/>(5 in total)"}
    R -- Yes --> BK["⏳ Wait, retry"] --> S
    R -- No --> F["⛔ Raise error<br/>(job saves and resubmits - no fake 0.0)"]
```

| File | Role |
|---|---|
| `src/evaluation/simple_eval.py` | In-tree judge prompts, retries, promotion and reassignment of unmatched nodes |
| `src/evaluation/evaluate.py` | Post-hoc evaluation of the finished tree (resumable, saved continuously) |

---

### Stage 6 - Review Scores & Viewer

```mermaid
flowchart LR
    CSV[("neurips_all.csv<br/>reviewer scores")] --> J["Match every paper<br/>by whole title (abstract fallback)"]
    TREE[("Tree + post-hoc evaluation")] --> J
    J --> AVG["Mean and variance per paper<br/>rating · quality · clarity ·<br/>significance · originality"]
    AVG --> UP["Internal nodes: average<br/>over their papers"]
    UP --> V[["viewer_5286.html"]]
    TPL["viewer_template.html"] --> V
```

`visualisation/build_viewer.py` prints how many papers were matched and the min / median / max rating, so a wrong match is visible immediately.

---

## 💾 Saving, Resuming and Auto-Resubmission

A full run takes about two days, longer than one SLURM job may run. The pipeline is therefore built to stop and continue at any moment without losing work.

<p align="center"><img src="docs/diagrams/level_stages.svg" width="100%" alt="One level, five saved steps"/></p>

```mermaid
stateDiagram-v2
    [*] --> start
    start --> matched: third neighbour + Blossom
    matched --> summarized: summaries (2 passes) + entailment
    summarized --> specificity: specificity judged
    specificity --> promoted: parents promoted
    promoted --> start: unmatched reassigned · next level
    promoted --> finished: root reached
    finished --> [*]
```

| Mechanism | Where |
|---|---|
| Progress (`done_levels`, `level`, `stage`, `iter`) stored inside the tree file | `tree.config["progress"]` |
| Save after every stage | `src/main_all_base.py` |
| Background save every **15 minutes** | autosave thread in `src/main_all_base.py` |
| Atomic writes (temporary file + rename) - a crash never leaves a half-written JSON | `src/tree.py`, `src/evaluation/evaluate.py` |
| SLURM sends **USR1 15 min before the time limit** → Python saves and exits with code 99 | `#SBATCH --signal=B:USR1@900` in `scripts/run_pipeline.sh` |
| Job resubmits itself (at most `MAX_RESUBMITS`, default 8) and continues at the saved level and stage | `scripts/run_pipeline.sh` |
| Pairs that already have a summary / score are skipped on resume | `summarize.py`, `simple_eval.py`, `evaluate.py` |
| Marker files `results/.all_base_tree_done` and `results/.all_base_eval_done` | finished steps are never repeated |
| A step that fails within 30 min is treated as a bug and is **not** resubmitted | `scripts/run_pipeline.sh` |

---

## 🖥️ HPC Execution (SLURM + vLLM)

<p align="center"><img src="docs/diagrams/runtime.svg" width="100%" alt="One GPU node runs everything"/></p>

```mermaid
sequenceDiagram
    autonumber
    actor U as Researcher
    participant SL as SLURM
    participant N as GPU node
    participant V7 as vLLM Qwen2.5-7B
    participant V3 as vLLM Qwen2.5-3B
    participant P as Python steps

    U->>SL: sbatch scripts/run_pipeline.sh
    SL->>N: Allocate one GPU
    N->>V7: Start server (port 8000, 50 % GPU memory)
    N->>V3: Start server (port 8001, 30 % GPU memory)
    N->>P: main_all_base.py (tree, resumable)
    P->>V7: summaries
    P->>V3: judgements
    N->>P: evaluate.py (post-hoc, resumable)
    N->>P: build_viewer.py + make_figures.py
    alt 15 min before the time limit
        SL-->>N: USR1
        N->>P: save and exit 99
        N->>SL: sbatch (same script, continues)
    end
```

**Job lifecycle:**

```mermaid
stateDiagram-v2
    [*] --> Pending: sbatch
    Pending --> Running: GPU allocated
    Running --> ServersUp: both vLLM servers ready
    ServersUp --> Tree: main_all_base.py
    Tree --> PostHoc: tree done marker
    PostHoc --> Viewer: eval done marker
    Viewer --> Completed
    Tree --> Resubmitted: time limit (saved)
    PostHoc --> Resubmitted: time limit (saved)
    Resubmitted --> Pending
    Completed --> [*]
```

---

## 📂 Repository Structure

```text
All_Papers_5286_2025_Neurips/
│
├── 📁 data/
│   └── neurips_all.csv                               # Official NeurIPS data: titles, abstracts, reviewer scores (Git LFS)
│
├── 📁 results/                                       # Pipeline outputs (Git LFS)
│   ├── UF_random_prompts_all_base.json               # Level 0: the 5,286 papers (input of the tree)
│   ├── UF_random_prompts_all_base_blossom.json       # ⭐ The finished tree with in-tree metrics
│   ├── 📁 eval_outputs/
│   │   └── UF_random_prompts_all_base_blossom_eval.json  # ⭐ Tree + post-hoc evaluation
│   └── 📁 experiments/                               # Follow-up experiments
│       ├── level_aware/                              # Step 1: tree, evaluation and viewer with the level-aware prompt
│       ├── baselines/                                # Step 3: embeddings, partitions, summaries, evaluations
│       └── report.json                               # All experiment numbers
│
├── 📁 src/                                           # Core code
│   ├── main_all_base.py                              # ⭐ Resumable tree builder
│   ├── tree.py                                       # Tree · Level · Node, atomic save / load
│   ├── 📁 retrieval/
│   │   ├── third_neighbor.py                         # Embeddings + outside "third" neighbour
│   │   ├── topk_graph.py                             # Top-K sparse similarity graph
│   │   └── blossom_matching.py                       # Edmonds' Blossom max-weight matching
│   ├── 📁 common_summary_generation/
│   │   └── summarize.py                              # NeurIPS common-summary prompt (Qwen2.5-7B)
│   └── 📁 evaluation/
│       ├── simple_eval.py                            # In-tree judging, promotion, reassignment (Qwen2.5-3B)
│       └── evaluate.py                               # Post-hoc evaluation of the finished tree (Qwen2.5-3B)
│
├── 📁 scripts/
│   ├── run_pipeline.sh                               # ⭐ SLURM job: vLLM servers, tree, evaluation, viewer, figures
│   ├── config.sh                                     # Paths, models, GPU memory, resubmit limit
│   ├── setup_env.sh                                  # One-time setup: venv, requirements, model download
│   ├── status.sh                                     # Health check of a running job
│   ├── make_input.py                                 # Builds level 0 from the CSV
│   ├── make_figures.py                               # Result figures, README tables, docs/run_stats.json
│   ├── make_diagrams.py                              # Illustrated diagrams (numbers read from the tree)
│   ├── seed_experiment.py                            # Start an experiment tree from the main tree's lower levels
│   ├── baselines.py                                  # Step 3: k-means / Ward / c-TF-IDF baselines
│   ├── run_baselines.sh                              # Step 3 SLURM job (vLLM + baselines + evaluation)
│   ├── experiments_report.py                         # Steps 1, 4, 3: tables, figures, docs/EXPERIMENTS.md
│   └── exp_status.sh                                 # Progress of the experiment jobs
│
├── 📁 visualisation/
│   ├── build_viewer.py                               # Attaches real review scores, builds the viewer
│   ├── viewer_template.html                          # Viewer HTML / CSS / JS
│   └── viewer_5286.html                              # ⭐ Final interactive viewer (open in a browser)
│
├── 📁 docs/
│   ├── EXPERIMENTS.md                                # Follow-up experiments: full write-up (generated)
│   ├── 📁 experiments/                               # Experiment figures (SVG + 3840x2160 PNG)
│   ├── run_stats.json                                # All numbers of the README tables
│   ├── 📁 diagrams/                                  # Illustrated diagrams (SVG + 3840x2160 PNG in png/)
│   │   ├── banner.svg                                # Title banner with the real top of the tree
│   │   ├── pipeline.svg                              # How the tree is built
│   │   ├── tree_levels.svg                           # Nodes per level, papers → root
│   │   ├── level_stages.svg                          # The five saved steps of one level
│   │   ├── runtime.svg                               # One GPU node, two vLLM servers, resubmission
│   │   └── user_journeys.svg                         # Explore vs. rebuild
│   └── 📁 figures/                                   # Result figures (SVG + 3840x2160 PNG in png/)
│       ├── overview.svg                              # Figure 1
│       ├── metrics_heatmap.svg                       # Figure 2
│       └── review_scores.svg                         # Figure 3
│
├── 📁 logs/                                          # SLURM and vLLM logs (created at run time)
├── requirements.txt                                  # Python dependencies (pinned)
├── .env.example                                      # Local vLLM endpoints (no keys needed)
├── .gitattributes                                    # Git LFS rules
├── .gitignore                                        # Excludes .env, environments, caches, logs
└── README.md                                         # This document
```

---

## 📘 File-by-File Reference

### `scripts/`

| File | Purpose | Run with |
|---|---|---|
| `run_pipeline.sh` | Whole pipeline on one GPU node, resumable, resubmits itself | `sbatch scripts/run_pipeline.sh` |
| `config.sh` | Settings shared by all scripts; personal overrides go in `scripts/config.local.sh` | sourced |
| `setup_env.sh` | Creates `.venv`, installs `requirements.txt`, downloads the three models | `bash scripts/setup_env.sh` |
| `status.sh` | Job state, level / stage, progress bar, errors, GPU, quality per level | `bash scripts/status.sh` |
| `make_input.py` | Builds `results/UF_random_prompts_all_base.json` | `python scripts/make_input.py` |
| `make_figures.py` | Result figures, `docs/run_stats.json`, README tables | `python scripts/make_figures.py` |
| `make_diagrams.py` | Illustrated diagrams (numbers read from the tree) | `python scripts/make_diagrams.py` |

### `src/`

| File | Purpose |
|---|---|
| `main_all_base.py` | Level loop with stages, autosave, USR1 handling, vLLM health check; allows only the two local models |
| `tree.py` | Data structures and JSON (de)serialisation |
| `retrieval/*.py` | Embeddings, third neighbour, Top-K graph, Blossom matching |
| `common_summary_generation/summarize.py` | Common summaries with Qwen2.5-7B |
| `evaluation/simple_eval.py` | In-tree judge (entailment, specificity), promotion, reassignment |
| `evaluation/evaluate.py` | Post-hoc faithfulness / informativeness / specificity |

### `data/` and `results/`

| File | Size | Produced by | Used by |
|---|---|---|---|
| `data/neurips_all.csv` | ~10 MB | source data | `make_input.py`, `build_viewer.py`, `make_figures.py` |
| `results/UF_random_prompts_all_base.json` | ~8 MB | `make_input.py` | `main_all_base.py` |
| `results/UF_random_prompts_all_base_blossom.json` | ~110 MB | `main_all_base.py` | `evaluate.py`, viewer, figures |
| `results/eval_outputs/UF_random_prompts_all_base_blossom_eval.json` | ~118 MB | `evaluate.py` | viewer, figures |

### `visualisation/`

| File | Purpose |
|---|---|
| `build_viewer.py` | Joins tree, post-hoc evaluation and review scores, writes the viewer |
| `viewer_template.html` | Viewer skeleton |
| `viewer_5286.html` | The finished viewer for this run |

---

## 🔄 Data Flow: Inputs & Outputs

```mermaid
flowchart LR
    I1[("neurips_all.csv")] -->|make_input.py| O1[("UF_random_prompts_all_base.json")]
    O1 -->|main_all_base.py| O2[("…_blossom.json")]
    O2 -->|evaluate.py| O3[("…_blossom_eval.json")]
    O3 -->|build_viewer.py| O4[["viewer_5286.html"]]
    I1 -.->|review scores| O4
    O3 -->|make_figures.py + make_diagrams.py| O5[("docs/figures · docs/diagrams · run_stats.json")]
```

| # | Command | Input | Output |
|---|---|---|---|
| 1 | `python scripts/make_input.py` | `data/neurips_all.csv` | `results/UF_random_prompts_all_base.json` |
| 2 | `python src/main_all_base.py run` | level 0 | `results/UF_random_prompts_all_base_blossom.json` |
| 3 | `python src/evaluation/evaluate.py results/UF_random_prompts_all_base_blossom.json --model gemma_eval` | tree | `results/eval_outputs/…_eval.json` |
| 4 | `python visualisation/build_viewer.py` | tree + evaluation + CSV | `visualisation/viewer_5286.html` |
| 5 | `python scripts/make_figures.py` | tree + evaluation + CSV | `docs/figures/*`, `docs/run_stats.json`, README tables |
| 6 | `python scripts/make_diagrams.py` | tree | `docs/diagrams/*` |

Steps 2-6 are what `sbatch scripts/run_pipeline.sh` runs; steps 2 and 3 need the vLLM servers.

---

## 🧬 Tree Data Model

```mermaid
classDiagram
    class Tree {
        +levels : List~Level~
        +config : method, models, progress
    }
    class Level {
        +nodes : List~Node~
    }
    class Node {
        +id : int
        +prompt : paper text or common summary
        +children : List~int~
        +parent : List~int~
        +summary : summary written with its partner
        +entail_1, entail_2, specificity
        +faithfulness1, informativeness1
        +specificity_faithfulness, specificity_informativeness
        +alive, unmatched, third
    }
    Tree "1" --> "many" Level
    Level "1" --> "many" Node
    Node "1" --> "0..3" Node : children
```

> `prompt` holds the node's own text (a paper for leaves, the common summary for internal nodes). See `src/tree.py` for every attribute.

---

## 🎨 The Viewer

Open `visualisation/viewer_5286.html` in any modern browser (it is self-contained; download it from GitHub or copy it from the cluster).

| Action | Result |
|---|---|
| Colour-by menu | Real reviewer scores (mean or variance of rating, quality, clarity, significance, originality) or LLM metrics |
| Hover a node | Its scores and the start of its text |
| Click a node | Full abstract or summary, children and metrics |
| Layout toggle | Radial ↔ Top-Down |
| Scroll / drag | Zoom and pan |

Colours: a mean score goes from red (low) to green (high); a variance goes from green (reviewers agree) to red (reviewers disagree).

```mermaid
stateDiagram-v2
    [*] --> Overview: open viewer
    Overview --> Hover: mouse over node
    Hover --> Overview
    Overview --> Details: click node
    Details --> Overview: close
    Overview --> Recolour: change score / metric
    Recolour --> Overview
    Overview --> Layout: switch layout
    Layout --> Overview
```

---

## 🧭 Two Ways to Use This Repository

<p align="center"><img src="docs/diagrams/user_journeys.svg" width="100%" alt="Two ways to use this repository"/></p>

| I want to … | Do this |
|---|---|
| **Explore** the tree | Download `visualisation/viewer_5286.html` and open it in a browser - no installation needed |
| **Read the numbers** | See [Results](#-results) or `docs/run_stats.json` |
| **Rebuild** the tree | Follow [Installation](#-installation) and [How to Run](#-how-to-run) on a GPU cluster |
| **Change the prompt / models** | `src/common_summary_generation/summarize.py`, `scripts/config.sh`, `.env.example` |

---

## ⚙️ Installation

```bash
# 1. Clone (Git LFS is needed for the data, result files and viewer)
git lfs install
git clone https://github.com/waqi786/All_Papers_5286_2025_Neurips.git
cd All_Papers_5286_2025_Neurips
git lfs pull

# 2. Environment + models (on a login node with internet; Python 3.10-3.12)
bash scripts/setup_env.sh
#   -> .venv/ with requirements.txt
#   -> .cache_hf/ with Qwen2.5-7B-Instruct (~15 GB), Qwen2.5-3B-Instruct (~6 GB), all-mpnet-base-v2
#   -> src/.env from .env.example (local endpoints, no keys)
```

**Using an existing environment or model cache:** create `scripts/config.local.sh` (git-ignored), for example

```bash
PYENV=/path/to/your/python/env
HF_CACHE=/path/to/huggingface/cache
MODULES="anaconda"          # cluster modules to load, may be empty
```

**Another cluster:** change `--partition` and `--account` at the top of `scripts/run_pipeline.sh`. One GPU with about 40 GB of memory holds both models.

---

## 🚀 How to Run

```bash
# Step 1 - input (already included; only needed for new data)
.venv/bin/python scripts/make_input.py

# Step 2 - everything else on a GPU node: tree -> post-hoc evaluation -> viewer -> figures
sbatch scripts/run_pipeline.sh          # run from the repository root
```

To build everything again from scratch, move the existing outputs aside first:

```bash
mkdir -p saved_run && mv results/UF_random_prompts_all_base_blossom.json results/eval_outputs saved_run/
rm -f results/.all_base_*
```

Re-run single steps (vLLM servers needed for the first two):

```bash
python src/main_all_base.py run
python src/evaluation/evaluate.py results/UF_random_prompts_all_base_blossom.json --model gemma_eval
python visualisation/build_viewer.py
python scripts/make_figures.py
python scripts/make_diagrams.py
```

---

## 🩺 Monitoring a Run

```bash
squeue -u $USER                          # is the job pending / running?
bash scripts/status.sh                   # full health check
tail -f logs/slurm_all_base_<jobid>.log  # what it is doing
tail -c 3000 logs/slurm_all_base_<jobid>.err | tr '\r' '\n' | tail -3   # tqdm progress bar
```

`status.sh` shows six sections: the SLURM job, current level and stage, the latest progress bar with speed, an alive / stuck verdict, recent errors, the GPU on the compute node and the average summary length of every finished level.

---

## 🛠️ Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `no Python environment at …` | setup not run | `bash scripts/setup_env.sh` or set `PYENV` in `scripts/config.local.sh` |
| `run sbatch from the repository root` | submitted from another folder | `cd` into the repository, then `sbatch scripts/run_pipeline.sh` |
| vLLM `did not start` | model not downloaded / GPU too small | check `logs/vllm_*_all_base.log`; run `setup_env.sh`; lower `GPU_MEM_*` in `config.sh` |
| CUDA out of memory | both models on a small GPU | lower `GPU_MEM_SUMMARY` / `GPU_MEM_EVAL` or `MAX_MODEL_LEN` |
| `[RESUBMIT] limit … reached` | more than `MAX_RESUBMITS` restarts | read the last `.err` log, fix, `rm results/.all_base_resubmits`, submit again |
| `failed after only … s` | a real error, not a time-out | read the traceback in `logs/slurm_all_base_<jobid>.err` |
| Viewer has no score colours | CSV missing / not LFS-pulled | `git lfs pull`, then `python visualisation/build_viewer.py` |
| JSON / CSV files are tiny text pointers | LFS files not downloaded | `git lfs pull` |

---

## 📦 Large Files & Git LFS

| File | Size |
|---|---|
| `results/eval_outputs/UF_random_prompts_all_base_blossom_eval.json` | ~118 MB |
| `results/UF_random_prompts_all_base_blossom.json` | ~110 MB |
| `visualisation/viewer_5286.html` | ~23 MB |
| `data/neurips_all.csv` | ~10 MB |
| `results/UF_random_prompts_all_base.json` | ~8 MB |

```bash
git lfs install
git lfs pull
git lfs ls-files       # list LFS files
```

Not committed: `src/.env`, `scripts/config.local.sh`, Python environments, the model cache, `outputs/` (embedding cache, rebuilt automatically) and logs.

---

## 🧪 Follow-up Experiments

Next steps agreed with the supervisor, run in the order **1 → 4 → 3** with the same models, data and evaluation:

| Step | Question | How |
|---:|---|---|
| **1** | Does a **level-aware prompt** keep the top of the tree general and balanced? | Same pipeline; from level 2 on the prompt states how many papers each input covers and asks for a sub-field → research area → one general theme, giving both children equal weight. Levels 0-2 are shared with the main tree. |
| **4** | Do the **research areas** of the tree differ in **NeurIPS review scores**? | Papers under each node of a level form an area; η² of the review scores vs. 1,000 random relabellings; level-1 pairs vs. random pairs. |
| **3** | Is the tree better than **flat clustering**? | k-means and Ward on the same embeddings (K = node count of a tree level), described by a Qwen2.5-7B summary or BERTopic-style c-TF-IDF keywords, judged by the same Qwen2.5-3B evaluation. |

<!-- EXPERIMENTS_START (generated by scripts/experiments_report.py - do not edit by hand) -->
| Step | Experiment | Status | Headline |
|---:|---|---|---|
| 1 | Level-aware prompt | finished | root: 13 words (main tree: 28) |
| 4 | Areas vs. review scores | finished | strongest signal at level 6: η² rating 0.031 (random 0.015, p = 0.001) |
| 3 | k-means / Ward / keyword baselines | finished | see the full report |
| 5 | Clusters vs. NeurIPS primary areas + keywords | finished | dendrogram purity: tree 0.296, Ward 0.350, random 0.247 |

Full write-up with figures and tables: **[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)**
<!-- EXPERIMENTS_END -->

---

## 🔍 Limitations & Next Steps

* **Faithfulness and informativeness fall toward the root.** Summaries stay short and general, but a top-level summary covers a very large subtree, so for a randomly sampled paper below it the judge finds it less faithful / informative.
* **Some top summaries still name techniques**, e.g. the root mentions reinforcement learning, optimization and regularization, and it leans toward one of its two children.
* **A small number of phrasing artifacts** (about 0.3 % of the summaries), such as "and related studies" or a leftover "(end)".
* **Follow-up experiments** (level-aware prompt, review scores per research area, flat clustering baselines) are described in [Follow-up Experiments](#-follow-up-experiments) and [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

---

## ✅ Reproducibility Checklist

- [ ] `git lfs pull` completed and the JSON / CSV files are full size
- [ ] `bash scripts/setup_env.sh` finished (or `scripts/config.local.sh` points to an existing environment and cache)
- [ ] `src/.env` exists (copied from `.env.example`)
- [ ] `--partition` / `--account` in `scripts/run_pipeline.sh` match your cluster
- [ ] `sbatch scripts/run_pipeline.sh` submitted from the repository root
- [ ] `results/.all_base_tree_done` and `results/.all_base_eval_done` exist at the end
- [ ] `visualisation/viewer_5286.html` opens in a browser and shows score colours

---

## 🙏 Acknowledgements

### 💐 A Note of Gratitude

> **This project would not have been possible without [Professor Haw-Shiuan Chang](https://www.linkedin.com/in/haw-shiuan-chang-95172874/).**

I am sincerely and deeply grateful to **[Professor Haw-Shiuan Chang](https://www.linkedin.com/in/haw-shiuan-chang-95172874/)** for the supervision, patience and kind guidance given throughout this work. The research direction, the key ideas behind this pipeline, and the confidence to take on a problem of this scale all came from [Professor Haw-Shiuan Chang](https://www.linkedin.com/in/haw-shiuan-chang-95172874/)'s mentorship.

Whenever I was stuck, [Professor Haw-Shiuan Chang](https://www.linkedin.com/in/haw-shiuan-chang-95172874/) was always generous with time, thoughtful feedback and encouragement, and explained difficult concepts with remarkable clarity and kindness. Everything achieved in this repository reflects that support; on my own, I could not have come this far.

Working under [Professor Haw-Shiuan Chang](https://www.linkedin.com/in/haw-shiuan-chang-95172874/)'s guidance has been one of the most valuable learning experiences of my academic journey. Thank you, Professor, for your trust, your patience, and for giving me this opportunity to learn and grow. 🙏

*- [Waqar Ali](https://www.linkedin.com/in/waqi786/)*

### Other Acknowledgements

- Builds on the **COMPREHEND** public codebase.
- Compute provided by **Purdue Anvil** (ACCESS).
- LLM serving with **vLLM**; models from the **Qwen2.5** family; embeddings from **sentence-transformers**.

---

## 👤 Supervision & Author

| Role | Name | Contribution |
|---|---|---|
| 🎓 **Supervisor** | **[Professor Haw-Shiuan Chang](https://www.linkedin.com/in/haw-shiuan-chang-95172874/)** | Research direction, core ideas, mentorship and continuous guidance throughout the project |
| 👨‍💻 **Author** | **[Waqar Ali](https://www.linkedin.com/in/waqi786/)** | Implementation, experiments, HPC runs, visualisation and documentation, under [Professor Haw-Shiuan Chang](https://www.linkedin.com/in/haw-shiuan-chang-95172874/)'s guidance |

<p align="left">
  <a href="https://www.linkedin.com/in/haw-shiuan-chang-95172874/"><img src="https://img.shields.io/badge/LinkedIn-Professor%20Haw--Shiuan%20Chang-0A66C2?logo=linkedin&logoColor=white" alt="Professor Haw-Shiuan Chang on LinkedIn"/></a>
  <a href="https://www.linkedin.com/in/waqi786/"><img src="https://img.shields.io/badge/LinkedIn-Waqar%20Ali-0A66C2?logo=linkedin&logoColor=white" alt="Waqar Ali on LinkedIn"/></a>
</p>

Research interests (author): AI · Machine Learning · Deep Learning · NLP · LLMs · Computer Vision · Data Science

<div align="center">

⭐ If you find this useful, please star the repository.

</div>
