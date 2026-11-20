// Builds analysis/LeafAware_256_Report.docx from analysis/summary_tables.json (all table numbers read from file).
const fs = require("fs"), path = require("path");
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun, AlignmentType,
  HeadingLevel, WidthType, ShadingType, BorderStyle, LevelFormat } = require("docx");
const D = process.argv[2] || path.join(__dirname, "analysis");
const O = JSON.parse(fs.readFileSync(path.join(D, "summary_tables.json")));
const F = ["rating", "quality", "clarity", "significance", "originality"];
const M = ["a1", "a0.5", "aadaptive", "kmeans", "ward", "balanced_kmeans"];
const NM = { a1: "Tree a=1 (old)", "a0.5": "Tree a=0.5 (new)", aadaptive: "Tree adaptive a", kmeans: "k-means", ward: "Ward", balanced_kmeans: "Balanced k-means" };
const K = { 1: 128, 2: 64, 3: 32, 4: 16, 5: 8, 6: 4, 7: 2 };
const W = 9360, FONT = "Arial";
const bd = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
const borders = { top: bd, bottom: bd, left: bd, right: bd };

const P = (t, o = {}) => new Paragraph({ spacing: { after: 120 }, ...o, children: (Array.isArray(t) ? t : [t]).map(x => typeof x === "string" ? new TextRun(x) : x) });
const B = t => new TextRun({ text: t, bold: true });
const H1 = t => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const H2 = t => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const BL = t => new Paragraph({ numbering: { reference: "b", level: 0 }, spacing: { after: 80 }, children: (Array.isArray(t) ? t : [t]).map(x => typeof x === "string" ? new TextRun(x) : x) });
const CAP = t => new Paragraph({ spacing: { after: 200 }, children: [new TextRun({ text: t, italics: true, size: 18 })] });

function table(head, rows, widths, boldCells = new Set()) {
  const cell = (t, w, hdr, bold) => new TableCell({
    borders, width: { size: w, type: WidthType.DXA }, margins: { top: 50, bottom: 50, left: 80, right: 80 },
    shading: hdr ? { fill: "DCE6F1", type: ShadingType.CLEAR, color: "auto" } : undefined,
    children: [new Paragraph({ keepNext: true, alignment: hdr ? AlignmentType.CENTER : AlignmentType.LEFT, children: [new TextRun({ text: t, bold: hdr || bold, size: 17 })] })]
  });
  return new Table({
    width: { size: W, type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: head.map((h, i) => cell(h, widths[i], true)) }),
    ...rows.map((r, ri) => new TableRow({ children: r.map((c, i) => cell(c, widths[i], false, boldCells.has(ri + ":" + i))) }))]
  });
}
const img = (f, w, h) => new Paragraph({ alignment: AlignmentType.CENTER, children: [new ImageRun({ type: "png", data: fs.readFileSync(path.join(D, f)), transformation: { width: w, height: h } })] });
const f4 = x => x.toFixed(4);
const sp = () => new Paragraph({ children: [] });

// Table 1: rating eta2 mean +- sd; bold the best per level (levels 2-7)
const t1rows = [], t1b = new Set();
for (let k = 1; k <= 7; k++) {
  const v = M.map(m => O.mean.rating[m][k]);
  if (k > 1) { const best = v.reduce((bi, x, i) => x.eta2_mean > v[bi].eta2_mean ? i : bi, 0); t1b.add((k - 1) + ":" + (best + 1)); }
  t1rows.push([`L${k} (${K[k]})`, ...v.map(x => `${f4(x.eta2_mean)} ± ${f4(x.eta2_sd)}`)]);
}
// Table 2: wins
const pairs = [["a0.5", "a1"], ["aadaptive", "a1"], ["aadaptive", "a0.5"], ["a1", "kmeans"], ["a0.5", "kmeans"], ["a1", "ward"], ["a0.5", "ward"], ["a1", "balanced_kmeans"], ["a0.5", "balanced_kmeans"]];
const t2rows = pairs.map(([a, b]) => {
  const w = O.wins[`${a}>${b}`]; let s = 0, n = 0;
  const c = F.map(f => { s += w[f][0]; n += w[f][1]; return `${w[f][0]}/${w[f][1]}`; });
  return [`${NM[a]} > ${NM[b]}`, ...c, `${s}/${n}`];
});
// Table 3: significance
const t3rows = M.map(m => [NM[m], ...F.map(f => `${O.significant[m][f]}/21`)]);
// Table 4: paired
const t4rows = Object.entries(O.paired).map(([k, v]) => { const [cmp, meas] = k.split(" | "); return [cmp.replace("a0.5", "a=0.5").replace("aadaptive", "adaptive").replace("vs a1", "vs a=1"), meas, `${v.pos}/${v.n}`, (v.mean >= 0 ? "+" : "") + f4(v.mean), v.p.toFixed(4)]; });
// Table 5: text quality
const TQ = [["entail_2", "entail_2"], ["faithfulness", "faithfulness"], ["informativeness", "informativeness"], ["spec_informativeness", "spec. inform."], ["nmi_area", "NMI area"], ["purity", "dendr. purity"]];
const t5rows = ["a1", "a0.5", "aadaptive"].map(m => [NM[m], ...TQ.map(([q]) => `${f4(O.text_quality[m][q][0])} ± ${f4(O.text_quality[m][q][1])}`)]);
// Table 6: NMI per level
const t6rows = []; for (let k = 1; k <= 7; k++) t6rows.push([`L${k} (${K[k]})`, ...M.map(m => f4(O.nmi[m][k]))]);
// Table 7: alpha sweep
const A = O.alpha_sweep_s1;
const t7rows = ["a1", "a0.75", "a0.5", "a0.25", "a0", "aadaptive"].filter(a => A[a]).map(a => [a.slice(1), ...F.map(f => (A[a].excess[f] >= 0 ? "+" : "") + f4(A[a].excess[f])), (A[a].mean_excess >= 0 ? "+" : "") + f4(A[a].mean_excess), f4(A[a].entail_2), f4(A[a].nmi_area)]);
// Appendix: other four scores, eta2 mean
const appx = [];
for (const f of F.slice(1)) {
  const rows = []; for (let k = 1; k <= 7; k++) rows.push([`L${k} (${K[k]})`, ...M.map(m => `${f4(O.mean[f][m][k].eta2_mean)} / ${(O.mean[f][m][k].excess_mean >= 0 ? "+" : "") + f4(O.mean[f][m][k].excess_mean)}`)]);
  appx.push(H2(`${f[0].toUpperCase() + f.slice(1)}: η² / excess, mean over 3 seeds`), table(["Level (K)", ...M.map(m => NM[m])], rows, [1110, 1375, 1375, 1375, 1375, 1375, 1375]), sp());
}
const w7 = [1110, 1375, 1375, 1375, 1375, 1375, 1375];

const KA = JSON.parse(fs.readFileSync(path.join(D, "kmeans_agreement.json")));
const kaRows = [];
for (const k of ["2","3","4","5","6","7"]) {
  const S = KA.summary;
  kaRows.push([`L${k} (${K[k]})`, f4(S.ari.kmeans.a1[k]), f4(S.ari.kmeans["a0.5"][k]), f4(S.ari.kmeans.aadaptive[k]),
    f4(S.ari.balanced_kmeans.a1[k]), f4(S.ari.balanced_kmeans["a0.5"][k]), f4(S.ari.ref_kmeans_vs_ward[k]), f4(S.ari.ref_kmeans_self[k])]);
}
const kaP = [];
for (const [m, mn] of [["kmeans","k-means"],["balanced_kmeans","balanced k-means"],["ward","Ward"]]) for (const met of ["ari","nmi"]) {
  const v = KA.paired[`a0.5|${m}|${met}`]; kaP.push([`${met.toUpperCase()} with ${mn}`, `${v.pos}/${v.n}`, (v.mean>=0?"+":"")+f4(v.mean), v.p.toFixed(4)]);
}
const children = [
  new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun("Leaf-Aware Similarity for the Blossom Tree: 256-Paper Subset Experiments")] }),
  P([new TextRun({ text: "Waqar Ali  |  For Prof. Haw-Shiuan Chang  |  NeurIPS 2025 entailment hierarchy", color: "555555" })]),

  H1("1. What was asked and what was done"),
  P("Two requests:"),
  BL([B("Part 1. "), "Subsample 256 NeurIPS 2025 papers and redo the review-score experiment on that subset."]),
  BL([B("Part 2. "), "From the second layer on, replace the merge similarity cos(E_A,text, E_B,text) by 0.5·cos(E_A,text, E_B,text) + 0.5·cos(avg E_leaf(A), avg E_leaf(B)), so that merges also look at the leaf papers, closer to k-means."]),
  P("Both are done. I used 3 random subsets (seeds 1, 2, 3) so that the result does not depend on one draw. I also added a few extra checks of my own: an alpha sweep, an adaptive alpha, text quality, and topic agreement."),

  H1("2. Setup"),
  BL("Data: 5,286 NeurIPS 2025 papers. Each subset has 256 papers, chosen at random with seeds 1, 2 and 3. Paper embeddings: all-mpnet-base-v2. Review scores: rating, quality, clarity, significance, originality (the mean over reviewers)."),
  BL("Tree: the same Blossom pipeline as the main system (Qwen2.5-7B writes the summaries, Qwen2.5-3B is the judge, top-30 cosine graph). 256 papers give 7 levels above the leaves with 128, 64, 32, 16, 8, 4 and 2 nodes, and every node at a level has the same number of papers."),
  BL("New similarity: sim = a·cos(text) + (1−a)·cos(mean leaf embedding). It is used when level 1 is merged into level 2 and at every level above. Levels 0-1 are built once per seed and shared by all runs of that seed, so any difference comes only from the new similarity. L1 is therefore identical across alpha by design."),
  BL("Runs (12 in total): seed 1 has a = 1 (old), 0.75, 0.5, 0.25, 0 and adaptive. Seeds 2 and 3 have a = 1, 0.5 and adaptive. Adaptive is a = max(0, 1 − level/8), so it starts close to text-only and moves toward leaf-only higher up."),
  BL("Baselines: k-means, Ward, and balanced k-means (k-means forced to the tree's equal cluster sizes), all on the same 256 embeddings with the same K per level."),
  BL("Metric: η², the share of score variance explained by the clusters of a level. Random baseline: the mean η² of 1,000 random partitions with the same cluster sizes. Excess = η² − random. z and p come from that permutation test."),
  BL("All jobs ran on Anvil through Slurm (12 tree jobs and 1 analysis job, all COMPLETED with exit 0:0). The tables in this report were computed from the analysis output (results.json)."),

  img("fig_diagram_design.png", 624, 273),
  CAP("Diagram 1. Experiment design: 3 random 256-paper subsets, shared levels 0-1 per subset, trees with different a (levels 2-7 differ), and the same baselines and evaluation for every tree."),
  img("fig_diagram_similarity.png", 624, 250),
  CAP("Diagram 2. Merge similarity. (a) Old: cosine between the two summary embeddings. (b) New: 0.5 × that + 0.5 × cosine between the average leaf-paper embeddings of the two nodes."),

  H1("3. Part 1: review scores on the 256-paper subsets (old tree, a = 1)"),
  P("Table 1 gives the rating η² as the mean ± SD over the 3 seeds. The best value per level (L2-L7) is in bold."),
  table(["Level (K)", ...M.map(m => NM[m])], t1rows, w7, t1b),
  CAP("Table 1. Rating η², mean ± SD over 3 seeds."),
  P([B("Finding. "), "On 256 papers the old tree is close to the clustering baselines but usually not above them. Its rating η² ties k-means at L3 (0.1502 vs 0.1503) and is lower at L4 (0.0740 vs 0.0849). Over all five scores at L2-L7, it beats k-means in only 35 of 90 cases, balanced k-means in 35/90 and Ward in 39/90 (Table 2). This agrees with the full 5,286-paper experiment, where k-means and Ward were above the tree at every level."]),

  H1("4. Part 2: the new leaf-aware similarity (a = 0.5)"),
  img("fig_rating_mean.png", 624, 229),
  CAP("Figure 1. Rating, mean over 3 seeds. Left: η². Right: η² minus the random baseline with the same cluster sizes. Solid lines are trees; dashed lines are baselines. The same plot for all five scores is in analysis/fig_mean_eta2.png."),
  table(["A > B", "rating", "quality", "clarity", "signif.", "orig.", "all 5"], t2rows, [2760, 1100, 1100, 1100, 1100, 1100, 1100]),
  CAP("Table 2. Head-to-head: how often A has a higher η² than B, over 3 seeds × levels 2-7 = 18 cases per score."),
  table(["Comparison", "Measure", "A better", "Mean diff.", "Wilcoxon p"], t4rows, [3160, 2400, 1200, 1300, 1300]),
  CAP("Table 3. Paired test against the old tree on the same subsets (18 pairs). The levels of one tree are nested, so the pairs are not fully independent and the p-values are only a rough guide."),
  table(["Method", "rating", "quality", "clarity", "signif.", "orig."], t3rows, [2460, 1380, 1380, 1380, 1380, 1380]),
  CAP("Table 4. Number of (seed, level) cases with p < 0.05 in the permutation test (7 levels × 3 seeds = 21 per score)."),
  P([B("Findings.")]),
  BL([B("The new similarity improves the review-score signal over the old tree. "), "For rating it is higher in 16 of 18 cases (p = 0.0003), and at L4, L5 and L6 it is higher in all 3 seeds. Across all five scores it is higher in 64 of 90 cases. The mean excess over the five scores is higher in 13 of 18 pairs, but that difference is not significant (p = 0.08)."]),
  BL([B("It closes the gap to the baselines. "), "The old tree beat k-means, Ward and balanced k-means in 35-39 of 90 cases. With a = 0.5 these counts become 50, 56 and 51 of 90. For rating, its mean η² is the highest of all six methods at L5 and L6. It is also significant in 13 of 21 rating cases, against 6 of 21 for the old tree and 9 of 21 for k-means."]),
  BL([B("Topics move toward k-means, as intended. "), "NMI with the OpenReview primary area is higher with a = 0.5 than with a = 1 at every level from L2 to L7 (Table 7). It is still somewhat below k-means and Ward at L2-L6."]),
  BL([B("Summary quality is not hurt. "), "entail_2 is 0.7077 vs 0.7035 and faithfulness is 0.3335 vs 0.3164, both averaged over seeds (Table 6)."]),

  H1("5. Extra experiments"),
  H2("5.1 Adaptive alpha"),
  P("Adaptive alpha gives the best rating η² at L3 (0.1780, higher than the old tree in all 3 seeds). Over all scores and levels, however, it is not better than a = 0.5: it wins only 40 of 90 head-to-head cases against a = 0.5 and 54 of 90 against a = 1, and its five-score paired difference with the old tree is not significant (p = 0.28). Fixed a = 0.5 is the stronger and simpler choice."),
  H2("5.2 Alpha sweep (seed 1 only)"),
  img("fig_alpha_sweep_s1.png", 600, 210),
  CAP("Figure 2. Seed 1. Left: excess η², mean of the 5 scores over L2-L6. Right: text quality and NMI."),
  table(["a", "rating", "quality", "clarity", "signif.", "orig.", "mean", "entail_2", "NMI"], t7rows, [560, 1100, 1100, 1100, 1250, 1200, 1000, 1050, 1000]),
  CAP("Table 5. Alpha sweep on seed 1: excess η² per score (mean over L2-L6), plus mean text quality and NMI over L1-L7."),
  P("On seed 1, a = 0.5 gives the largest mean excess (0.0329, against 0.0089 for a = 1). The curve is not smooth: a = 0.75 is clearly worse than both a = 1 and a = 0.5 on rating. Because this is a single subset, I read it only as \"some leaf information helps, and 0.5 is a good default\", not as an exact optimum."),
  H2("5.3 Text quality and topic agreement"),
  table(["Tree", ...TQ.map(x => x[1])], t5rows, [1680, 1280, 1280, 1280, 1280, 1280, 1280]),
  CAP("Table 6. Text quality and topic agreement: mean over levels 1-7, then mean ± SD over 3 seeds."),
  table(["Level (K)", ...M.map(m => NM[m])], t6rows, w7),
  CAP("Table 7. NMI between each level's clusters and the OpenReview primary area, mean over 3 seeds."),

  H2("5.4 Direct agreement with k-means (ARI / NMI)"),
  P("To test \"closer to k-means\" directly, compare_kmeans.py measures ARI and NMI between every tree level and the k-means, balanced k-means and Ward partitions with the same K. It first recomputes the rating η² of every partition and checks it against results.json: 145 of 147 values match exactly. The 2 that differ are k-means (K = 128) and the balanced k-means built from it at level 1 of seed 3, where floating-point differences between machines move a few papers, so level 1 is left out. Level 1 is identical for all trees anyway."),
  img("fig_kmeans_agreement.png", 624, 224),
  CAP("Figure 3. ARI between tree levels and k-means (left) or balanced k-means (right), mean over 3 seeds, with reference lines (k-means vs Ward, k-means vs itself from 5 other random starts)."),
  table(["Level (K)", "old vs k-means", "new vs k-means", "adaptive vs k-means", "old vs bal.", "new vs bal.", "k-means vs Ward", "k-means vs itself"], kaRows, [1080, 1180, 1180, 1220, 1180, 1180, 1170, 1170]),
  CAP("Table 8. ARI, mean over 3 seeds."),
  table(["Agreement of a = 0.5 with", "new > old", "mean diff.", "Wilcoxon p"], kaP, [3660, 1900, 1900, 1900]),
  CAP("Table 9. a = 0.5 vs a = 1, 18 pairs (3 seeds × levels 2-7)."),
  P("a = 0.5 agrees more with k-means than a = 1 in 14/18 cases by ARI (p = 0.014) and 16/18 by NMI (p = 0.009), and is higher on average at every level from 2 to 6. Level 7 is the exception (0.1286 vs 0.2016). Adaptive alpha is not clearly closer than a = 1 (11/18, p = 0.44). In the seed 1 sweep, a = 0.25 gives the highest ARI with k-means (0.3111, against 0.2631 for a = 0.5)."),

  H1("6. Limitations (stated plainly)"),
  BL("256 papers is small, so the noise is large. In seed 2, most tree levels are not significant even for rating (|z| < 2), for every method."),
  BL("Significance and originality carry very little cluster signal for any method (0-4 significant cases out of 21). Most of the gain is in rating, with some in quality and clarity."),
  BL("The alpha sweep was run on one seed only."),
  BL("The direct agreement with k-means (Section 5.4) improves at levels 2-6 but not at level 7 (2 groups), and the tree is still less similar to k-means than k-means is to itself from other random starts."),
  BL("These results are for 256-paper subsets. The new similarity has not yet been run on all 5,286 papers."),

  H1("7. Suggested next steps"),
  BL("Run a = 0.5 on the full 5,286 papers and repeat the L3-L10 comparison against k-means, Ward and balanced k-means."),
  BL("Also try a = 0.25 on the full data: it gave the highest agreement with k-means in the seed 1 sweep."),
  BL("If time allows, add 2-3 more seeds for a = 1 and a = 0.5 to tighten the paired test."),

  H1("8. Files"),
  P("Everything is in the new folder leafaware_256/ in the repository (on HPC, and on the GitHub branch leafaware-256). Nothing outside that folder was changed."),
  BL("analysis/results.json: the raw per-run, per-level numbers (η², random, excess, z, p for 5 scores; text quality; NMI; purity; baselines)."),
  BL("analysis/summary.md and summary_tables.json: every table in this report, plus per-seed tables for all 5 scores."),
  BL("analysis/kmeans_agreement.md / .json: direct ARI/NMI agreement with k-means, balanced k-means and Ward."),
  BL("analysis/fig_*.png: the figures. Scripts: make_subsets.py, setup_src.py, run_tree.sh, analyze.py, summarize.py, compare_kmeans.py, make_report.js."),

  H1("Appendix: the other four scores (η² / excess, mean over 3 seeds)"),
  ...appx,
];

const doc = new Document({
  styles: {
    default: { document: { run: { font: FONT, size: 21 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { font: FONT, size: 34, bold: true }, paragraph: { spacing: { before: 0, after: 120 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 27, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 280, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 23, bold: true }, paragraph: { spacing: { before: 200, after: 100 }, keepNext: true, outlineLevel: 1 } },
    ]
  },
  numbering: { config: [{ reference: "b", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  sections: [{ properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } } }, children }]
});
Packer.toBuffer(doc).then(b => { fs.writeFileSync(path.join(D, "LeafAware_256_Report.docx"), b); console.log("REPORT_DONE"); });
