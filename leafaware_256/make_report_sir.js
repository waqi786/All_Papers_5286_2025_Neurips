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
  appx.push(H2(`${f[0].toUpperCase() + f.slice(1)}: η² / excess, mean over 3 subsets`), table(["Level (K)", ...M.map(m => NM[m])], rows, [1110, 1375, 1375, 1375, 1375, 1375, 1375]), sp());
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
  new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun("Report: Leaf-Aware Similarity on 256-Paper Subsets")] }),
  P([new TextRun({ text: "Waqar Ali  |  NeurIPS 2025 entailment hierarchy (Blossom tree)", color: "555555" })]),

  P("Dear Sir,"),
  P("Thank you for your feedback on the last evaluation. In this report I explain what I did for the two tasks you gave me, and the results. While I was working on them, a few more questions came to my mind, so I also ran some extra experiments on my own to check them. I explain those too: why I thought of them, how I ran them, and what I found."),
  P("I have tried to report everything honestly. Where a result is strong I say so, and where it is weak or noisy I say that too. Every number in this report comes directly from the experiment output files."),

  H1("1. Short summary"),
  BL([B("Your task 1 (redo the review-score experiment on 256 papers): "), "done on 3 random subsets. On 256 papers the old tree is close to k-means, Ward and balanced k-means, but usually a little below them. This matches what we saw on all 5,286 papers."]),
  BL([B("Your task 2 (new similarity with 0.5 text + 0.5 leaf average): "), "done. It clearly helps. For the rating score the new tree is better than the old tree in 16 of 18 cases (p = 0.0003). It now beats k-means, Ward and balanced k-means in more than half of the cases, while the old tree beat them in only about 40%. I also measured directly how similar the tree groups are to the k-means groups (ARI and NMI). With your similarity the tree agrees more with k-means in 14 of 18 cases (ARI, p = 0.014), so it really does move closer to k-means, as you expected."]),
  BL([B("My extra experiments: "), "three subsets instead of one, an alpha sweep, an adaptive alpha, a fair random baseline, a check of summary quality, topic agreement (NMI and purity), and a direct comparison of the tree groups with the k-means groups. The main extra finding is that 0.5 looks like a good weight, and that the new similarity does not hurt the quality of the summaries."]),

  H1("2. A few terms used in this report"),
  P("Sir, I put these here so that anyone reading the report for the first time can follow it."),
  BL([B("Level: "), "with 256 papers the tree has 7 levels above the papers. Level 1 has 128 groups of 2 papers, level 2 has 64 groups of 4, and so on up to level 7, which has 2 groups of 128 papers. All groups at the same level have the same size."]),
  BL([B("η² (eta squared): "), "how much of the difference in review scores between papers is explained by the groups at a level. If papers with similar scores end up in the same group, η² is high. It goes from 0 to 1, and higher is better."]),
  BL([B("Random baseline: "), "η² is naturally higher when there are many small groups, even if the groups are random. So for every level I made 1,000 random groupings with the same group sizes and took their average η². This is the score you get by pure chance."]),
  BL([B("Excess: "), "η² minus the random baseline. This is the fair number when two methods have different group sizes, because it removes the part that comes only from the group sizes."]),
  BL([B("z and p: "), "how far the real η² is above the 1,000 random ones. p < 0.05 means the grouping is very unlikely to be that good by chance."]),
  BL([B("Baselines: "), "k-means and Ward are standard clustering methods on the same paper embeddings, with the same number of groups as the tree level. Their groups can have any size. Balanced k-means is k-means forced to have exactly the same group sizes as the tree, so it is the most direct comparison."]),

  img("fig_diagram_design.png", 624, 273),
  CAP("Diagram 1. How the experiment was set up. (1) Three random subsets of 256 papers are drawn from the 5,286 papers. (2) For each subset, the two lowest levels of the tree are built once and shared, so every run of that subset starts from the same point. (3) Trees are then built with different weights a; only levels 2-7 differ. (4) Every tree is compared with k-means, Ward and balanced k-means using the same evaluation."),

  H1("3. What you asked me to do"),
  H2("3.1 Task 1: redo the review-score experiment on a 256-paper subset"),
  P([B("How I did it. "), "I picked 256 papers at random from the 5,286 NeurIPS 2025 papers. I built the tree on them with the same pipeline as the main system: all-mpnet-base-v2 embeddings, Qwen2.5-7B for the summaries, Qwen2.5-3B as the judge, and Blossom matching on a top-30 cosine graph. Then, for every level, I computed η² for the five review scores (rating, quality, clarity, significance, originality) and compared it with k-means, Ward and balanced k-means."]),
  P([B("What I found. "), "Table 1 shows the rating score (mean ± standard deviation over the 3 subsets). The old tree (first column) is about equal to k-means at level 3 (0.1502 vs 0.1503) and below it at level 4 (0.0740 vs 0.0849). It is above Ward at levels 2 to 5. Over all five scores and levels 2-7, the old tree beats k-means in 35 of 90 cases, Ward in 39 of 90 and balanced k-means in 35 of 90 (Table 2). So the picture is the same as on the full data: the old tree is close to the baselines, but not above them."]),

  H2("3.2 Task 2: change the merge similarity from the second layer on"),
  P([B("How I did it. "), "When the tree merges nodes, it used to compare only their summary text: sim(A, B) = cos(E_A,text, E_B,text). As you suggested, I changed this to:"]),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 120 }, children: [new TextRun({ text: "sim(A, B) = 0.5 × cos(E_A,text, E_B,text) + 0.5 × cos(avg leaf embedding of A, avg leaf embedding of B)", italics: true })] }),
  img("fig_diagram_similarity.png", 624, 250),
  CAP("Diagram 2. How the tree decides which two nodes to merge. (a) The old method compares only the two summary texts. (b) The new method also takes the papers under each node, averages their embeddings (the same idea as a k-means centroid), and compares these averages. The two similarities (1) and (2) are added with weight 0.5 each, and the pairs with the highest score are merged."),
  P("The second part is the average embedding of all the papers under each node, which is the same idea as a k-means centroid. I added it to one function in the matching code (retrieval/blossom_matching.py) with a weight a that I can set from outside, so a = 1 is the old method and a = 0.5 is your new one. It is used from the merge of level 1 into level 2 and at every level above."),
  P("To make the comparison fair, levels 0 and 1 are built once for each subset and shared by all runs of that subset. So any difference between the old and new tree comes only from the new similarity, and level 1 is the same for all of them."),
  P([B("What I found. "), "The new similarity helps, especially for rating:"]),
  BL("For rating, the new tree has a higher η² than the old tree in 16 of 18 cases (3 subsets × levels 2-7), and in all 3 subsets at levels 4, 5 and 6. The paired Wilcoxon test gives p = 0.0003 (Table 3)."),
  BL("Over all five scores together it is higher in 64 of 90 cases. The mean excess of the five scores is higher in 13 of 18 pairs, but this difference is not significant (p = 0.08), so most of the gain is in rating."),
  BL("Against the baselines, the new tree beats k-means in 50 of 90 cases, Ward in 56 of 90 and balanced k-means in 51 of 90. For the old tree these numbers were 35, 39 and 35. For rating, its mean η² is the highest of all six methods at levels 5 and 6."),
  BL("It is significant (p < 0.05) in 13 of 21 rating cases, against 6 of 21 for the old tree and 9 of 21 for k-means (Table 4)."),
  BL("Most importantly for your goal: when I compare the tree groups directly with the k-means groups, the new tree agrees with k-means more than the old tree does at levels 2 to 6 (Section 4.7). So the tree does move closer to k-means, as you expected."),
  BL("Agreement with the OpenReview primary areas (NMI) is also higher than the old tree at every level from 2 to 7 (Figure 3, Table 7)."),

  img("fig_rating_mean.png", 624, 229),
  CAP("Figure 1. Rating score, mean over 3 subsets. Left: η². Right: η² minus the random baseline. Solid lines are trees and dashed lines are baselines. The red line is your new similarity."),
  table(["Level (groups)", ...M.map(m => NM[m])], t1rows, w7, t1b),
  CAP("Table 1. Rating η², mean ± SD over 3 subsets. The best value at each level (2-7) is in bold. Level 1 is the same for all trees by design."),
  table(["A beats B", "rating", "quality", "clarity", "signif.", "orig.", "all 5"], t2rows, [2760, 1100, 1100, 1100, 1100, 1100, 1100]),
  CAP("Table 2. How often method A has a higher η² than method B. For each score there are 18 cases (3 subsets × levels 2-7)."),
  table(["Comparison", "Measure", "A better", "Mean diff.", "Wilcoxon p"], t4rows, [3160, 2400, 1200, 1300, 1300]),
  CAP("Table 3. Paired test of the new trees against the old tree on the same subsets (18 pairs). The levels of one tree are nested inside each other, so the pairs are not fully independent and the p-values are only a rough guide."),
  table(["Method", "rating", "quality", "clarity", "signif.", "orig."], t3rows, [2460, 1380, 1380, 1380, 1380, 1380]),
  CAP("Table 4. Number of cases with p < 0.05 against the random baseline (7 levels × 3 subsets = 21 cases per score)."),

  H1("4. Extra experiments I did on my own"),
  P("Sir, while I was running your two tasks, some questions kept coming to my mind. I thought it was better to test them than to guess, so I added the experiments below. They used the same code and the same jobs, so they did not need much extra time."),

  H2("4.1 Three random subsets instead of one"),
  P([B("Why. "), "With only 256 papers, one random subset could be lucky or unlucky, and I did not want a conclusion that depends on one draw."]),
  P([B("How. "), "I made 3 subsets with random seeds 1, 2 and 3, and ran the old tree, the new tree (a = 0.5) and the adaptive tree on each one. All tables show the mean over the 3 subsets."]),
  P([B("What I found. "), "This turned out to be important. Subset 2 is much noisier than the other two: there, most levels are not significant for any method, even for rating. With only one subset I could have reached a wrong conclusion in either direction."]),

  H2("4.2 Alpha sweep: is 0.5 the right weight?"),
  P([B("Why. "), "You suggested 0.5 for text and 0.5 for the leaves. I wondered whether more weight on the leaves, or even only the leaves, would be better or worse."]),
  P([B("How. "), "On subset 1, I ran the tree with a = 1 (old), 0.75, 0.5, 0.25 and 0 (leaves only). For each one I took the excess η² averaged over levels 2-6 and over the five scores, and also the summary quality and NMI."]),
  img("fig_alpha_sweep_s1.png", 600, 210),
  CAP("Figure 2. Alpha sweep on subset 1. Left: excess η² (mean of the five scores, levels 2-6). The green dashed line is the adaptive alpha. Right: summary quality and NMI."),
  table(["a", "rating", "quality", "clarity", "signif.", "orig.", "mean", "entail_2", "NMI"], t7rows, [560, 1100, 1100, 1100, 1250, 1200, 1000, 1050, 1000]),
  CAP("Table 5. Alpha sweep on subset 1: excess η² per score (mean over levels 2-6), with mean summary quality (entail_2) and NMI over levels 1-7."),
  P([B("What I found. "), "a = 0.5 gave the highest mean excess (0.0329, against 0.0089 for the old a = 1), so your choice of 0.5 was the best of the values I tried. But the curve is not smooth: a = 0.75 was clearly worse than both 1 and 0.5 on rating. Because this is only one subset, I read it as \"adding leaf information helps, and 0.5 is a good default\", not as an exact best value."]),

  H2("4.3 Adaptive alpha"),
  P([B("Why. "), "Near the bottom of the tree the summaries are short and specific, so the text is a good guide. Higher up, the summaries become more general and can lose detail, while the leaf papers still carry the real content. So I thought the weight on the leaves should grow as we go up."]),
  P([B("How. "), "I used a = max(0, 1 - level/8). It starts close to text-only (a = 0.875 at level 1) and moves toward leaves-only higher up. I ran it on all 3 subsets."]),
  P([B("What I found. "), "Adaptive alpha gave the best rating η² of all methods at level 3 (0.1780), and it was better than the old tree at level 3 in all 3 subsets. Overall, however, it was not better than the fixed a = 0.5: it wins only 40 of 90 cases against a = 0.5, and its gain over the old tree across the five scores is not significant (p = 0.28). So the fixed 0.5 is both simpler and stronger. My idea worked at the middle levels but did not beat your version overall."]),

  H2("4.4 A fair random baseline, and balanced k-means"),
  P([B("Why. "), "In the earlier experiment I saw that k-means often makes very small clusters (some with a single paper), and small clusters push η² up by themselves. The tree always has equal-size groups, so comparing raw η² can be unfair to the tree."]),
  P([B("How. "), "For every method and level I computed the random baseline with the same group sizes (1,000 shuffles) and reported the excess. I also added balanced k-means, which has exactly the tree's group sizes."]),
  P([B("What I found. "), "The excess numbers are in Figure 1 (right) and in the appendix. Even with this correction, the new tree does better than before against all three baselines, so the improvement is not caused by group sizes."]),

  H2("4.5 Does the new similarity hurt the summaries?"),
  P([B("Why. "), "If the merges look more at the leaf papers and less at the summary text, two nodes with quite different summaries might get merged. Then the parent summary could become worse. I wanted to make sure the review-score gain did not come at that cost."]),
  P([B("How. "), "I used the same evaluation scores as in the main system: entail_2 (does the parent summary cover its children), faithfulness, informativeness and specific informativeness. I averaged them over levels 1-7 and then over the 3 subsets."]),
  table(["Tree", ...TQ.map(x => x[1])], t5rows, [1680, 1280, 1280, 1280, 1280, 1280, 1280]),
  CAP("Table 6. Summary quality and topic agreement: mean over levels 1-7, then mean ± SD over 3 subsets."),
  P([B("What I found. "), "The summaries did not get worse. entail_2 is 0.7077 for the new tree vs 0.7035 for the old one, and faithfulness is 0.3335 vs 0.3164. Informativeness is about the same. Specific informativeness is lower for the adaptive tree (0.0901), but not for a = 0.5."]),

  H2("4.6 Topic agreement with OpenReview primary areas"),
  P([B("Why. "), "You said the goal is to make the tree closer to k-means. Review scores are only one way to look at that. I wanted a second, independent check: whether the groups match the research areas the authors chose."]),
  P([B("How. "), "For each level I computed the NMI between the groups and the OpenReview primary areas. I also computed dendrogram purity, which checks whether papers from the same area meet low in the tree."]),
  img("fig_nmi_levels.png", 540, 309),
  CAP("Figure 3. NMI between the groups and the OpenReview primary areas, mean over 3 subsets. Higher means the groups match the research areas better."),
  table(["Level (groups)", ...M.map(m => NM[m])], t6rows, w7),
  CAP("Table 7. NMI with the primary area at each level, mean over 3 subsets."),
  P([B("What I found. "), "The new tree (red line) is above the old tree (blue line) at every level from 2 to 7, and it moves toward k-means and Ward. Dendrogram purity also goes up, from 0.3584 to 0.3769. The gap to k-means and Ward is smaller now but not closed yet."]),

  H2("4.7 Direct check: is the tree really closer to k-means?"),
  P([B("Why. "), "Your main goal for the new similarity was to make the tree closer to k-means. The review scores and the primary areas only show this indirectly, so I wanted to measure it directly: how similar are the tree's groups to the k-means groups at the same level?"]),
  P([B("How. "), "For every tree and every level, I compared its groups with the k-means, balanced k-means and Ward groups that have the same number of groups. I used two standard scores. ARI (adjusted Rand index) is 0 when the agreement is no better than chance and 1 when the two groupings are identical. NMI is a second, similar score. To give the numbers a scale, I also compared k-means with Ward, and k-means with itself when it starts from 5 other random points."]),
  P("Before computing anything, I checked that I was using exactly the same groups as in the rest of this report. I recomputed the rating η² of every tree level and every baseline and compared it with the saved results. 145 of 147 values match exactly. The 2 that do not are both at level 1 of subset 3 (k-means with 128 groups on 256 papers, where tiny rounding differences between computers move a few papers). So I left level 1 out. This loses nothing, because level 1 is the same for all trees anyway."),
  img("fig_kmeans_agreement.png", 624, 224),
  CAP("Figure 4. ARI between each tree level and k-means (left) or balanced k-means (right), mean over 3 subsets. Higher means the tree groups are more similar to the k-means groups. The dashed and dotted lines on the left are references."),
  table(["Level (groups)", "old vs k-means", "new vs k-means", "adaptive vs k-means", "old vs bal. k-means", "new vs bal. k-means", "k-means vs Ward", "k-means vs itself"], kaRows, [1080, 1180, 1180, 1220, 1180, 1180, 1170, 1170]),
  CAP("Table 8. ARI with k-means and balanced k-means, mean over 3 subsets. The last two columns are references: how much k-means agrees with Ward, and with itself from other random starts."),
  table(["Agreement of the new tree (a = 0.5) with", "new higher than old", "mean difference", "Wilcoxon p"], kaP, [3660, 1900, 1900, 1900]),
  CAP("Table 9. New tree vs old tree, 18 pairs (3 subsets × levels 2-7). As before, the levels are nested, so the p-values are only a rough guide."),
  P([B("What I found. "), "This gives the clearest answer to your question. The new tree agrees more with k-means than the old tree in 14 of 18 cases by ARI (p = 0.014) and in 16 of 18 by NMI (p = 0.009). The same holds for balanced k-means (15/18 and 16/18) and for Ward (14/18 and 16/18). On average it is higher at every level from 2 to 6. For example, at level 4 the ARI with k-means goes from 0.2049 to 0.2656, and with balanced k-means from 0.1745 to 0.2446."]),
  P("There is one exception: at level 7 (only 2 groups) the new tree agrees less with k-means than the old one (0.1286 vs 0.2016). With just 2 groups, one different split changes the score a lot, so I would not read much into it, but I want you to know about it."),
  P("It also helps to keep the scale in mind. k-means agrees with itself only about 0.37-0.46 (ARI) at levels 2-5 when it starts from different random points, so even k-means is not one fixed answer. The new tree (about 0.27-0.30) has closed part of the gap between the old tree (about 0.20-0.27) and that level. The adaptive tree is not clearly closer to k-means than the old tree (11 of 18 by ARI, p = 0.44). In the seed 1 alpha sweep, a = 0.25 gave the highest agreement with k-means (0.3111 against 0.2631 for a = 0.5), so more weight on the leaves moves the tree even closer to k-means, although 0.5 was still better for the review scores."),

  H1("5. Limitations"),
  P("Sir, I want to be clear about what these results can and cannot show:"),
  BL("256 papers is a small sample, so the results are noisy. In subset 2 most levels are not significant for any method."),
  BL("Significance and originality show very little group structure for any method (0 to 4 significant cases out of 21). The gain is mostly in rating, with some in quality and clarity."),
  BL("The alpha sweep was done on one subset only."),
  BL("The direct agreement with k-means improved at levels 2-6 but not at level 7, and the tree is still clearly less similar to k-means than k-means is to itself."),
  BL("All of this is on 256-paper subsets. The new similarity has not been run on the full 5,286 papers yet."),

  H1("6. What I think we should do next"),
  P("Sir, based on these results, these are the next steps I think would be most useful. I have put them in the order I would do them."),
  P([B("Step 1. Run the new similarity on all 5,286 papers. ")], { keepNext: true, spacing: { before: 120, after: 60 } }),
  P("This is the most important one. All results so far are on 256 papers, and the main question is whether the gain holds on the full corpus, where the old tree was below k-means and Ward at every level. I would build the full tree with a = 0.5 (sharing levels 0-1 with the current tree, as I did here) and repeat the level 3-10 review-score comparison with k-means, Ward and balanced k-means, plus the direct ARI/NMI agreement with k-means. If the full tree also closes the gap, I think this is strong enough to go into the paper."),
  P([B("Step 2. Choose the weight more carefully on the small subsets first. ")], { keepNext: true, spacing: { before: 120, after: 60 } }),
  P("The sweep on subset 1 showed that a = 0.5 was best for the review scores, but a = 0.25 was closest to k-means, and the curve was not smooth. Since 256-paper runs take only about 1.5 hours each, I would run a = 0.75 and 0.25 on subsets 2 and 3 as well, so that each weight has 3 subsets. Then we can pick the weight from 3 subsets instead of 1, before spending a full-corpus run on it."),
  P([B("Step 3. Let the summaries also see the leaf papers. ")], { keepNext: true, spacing: { before: 120, after: 60 } }),
  P("Right now the leaf papers are used only to decide which nodes to merge. The summary of a merged node is written from its children's summaries, so at the higher levels the text can drift away from the actual papers. My idea is to also give the summary model a few leaf papers that are closest to the node's average embedding (the same centroid we already compute). I expect this to keep the upper-level summaries closer to the real content, and it may also improve the merges, because the next level's text similarity would then be based on better summaries. I would test it on the same 256-paper subsets so we can compare directly with these results."),
  P([B("Step 4. Look more closely at the top levels. ")], { keepNext: true, spacing: { before: 120, after: 60 } }),
  P("At level 7 (2 groups) the new tree agreed less with k-means than the old tree, and in general the top levels are very noisy with only 256 papers. I would check whether this is just noise or a real weakness, by running the a = 1 and a = 0.5 trees on 2-3 subsets of 512 papers. These are still cheap, and they give one more level and larger groups at the top. If the top levels still behave differently, we could try a stronger leaf weight only for the last few merges."),
  P("Sir, what do you think about these steps? If you prefer a different order, or a different direction altogether, please tell me and I will do it that way."),

  H1("7. Where everything is"),
  P("All the code, outputs and tables are in the new folder leafaware_256/ on the GitHub branch leafaware_256 (main was not changed):"),
  P([new TextRun({ text: "https://github.com/waqi786/All_Papers_5286_2025_Neurips/tree/leafaware_256", color: "1F4E79", underline: {} })]),
  BL("leafaware_256/analysis/results.json: all raw numbers (every run, level, score and baseline)."),
  BL("leafaware_256/analysis/summary.md: every table, including per-subset tables for all five scores."),
  BL("leafaware_256/analysis/kmeans_agreement.md: the direct comparison with k-means (ARI and NMI, all levels and baselines)."),
  BL("leafaware_256/analysis/*.png: all figures."),
  BL("Scripts: make_subsets.py (subsets), setup_src.py (adds the new similarity), run_tree.sh (one Slurm job per tree), analyze.py, summarize.py and compare_kmeans.py (analysis)."),
  P("All runs were done on Anvil with Slurm: 12 tree jobs and 1 analysis job, all finished with exit code 0."),
  P("Best regards,"),
  P("Waqar Ali"),

  H1("Appendix: the other four review scores, and more figures"),
  ...appx,
  H2("Rating figures for each subset"),
  P("These are the same plots as Figure 1, but for each subset on its own. They show how much the results change from one subset to another."),
  img("fig_eta2_s1.png", 610, 214), CAP("Subset 1 (all six trees of the alpha sweep). Left: rating η². Right: η² minus the random baseline."),
  img("fig_eta2_s2.png", 610, 214), CAP("Subset 2 (the noisiest subset)."),
  img("fig_eta2_s3.png", 610, 214), CAP("Subset 3."),
  H2("All five review scores, mean over 3 subsets"),
  img("fig_mean_eta2.png", 624, 227), CAP("Top row: η² for each score. Bottom row: η² minus the random baseline. Solid lines are trees, dashed lines are baselines."),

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
Packer.toBuffer(doc).then(b => { fs.writeFileSync(path.join(D, "Report_for_Sir_LeafAware_256.docx"), b); console.log("REPORT_DONE"); });
