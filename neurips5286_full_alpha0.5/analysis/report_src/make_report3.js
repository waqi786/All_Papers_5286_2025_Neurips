// Report for Prof. Chang: full 5,286-paper tree with a = 0.5, his description metric, and the extra checks.
const fs = require("fs"), path = require("path");
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun, AlignmentType,
  HeadingLevel, WidthType, ShadingType, BorderStyle, LevelFormat } = require("docx");
const D = __dirname, W = 9360, FONT = "Arial";
const bd = { style: BorderStyle.SINGLE, size: 4, color: "9E9E9E" }; const borders = { top: bd, bottom: bd, left: bd, right: bd };
const run = x => typeof x === "string" ? new TextRun(x) : x;
const P = (t, o = {}) => new Paragraph({ spacing: { after: 120 }, ...o, children: (Array.isArray(t) ? t : [t]).map(run) });
const B = t => new TextRun({ text: t, bold: true });
const U = t => new TextRun({ text: t, bold: true, underline: {} });
const I = t => new TextRun({ text: t, italics: true });
const H1 = t => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const H2 = t => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const BL = t => new Paragraph({ numbering: { reference: "b", level: 0 }, spacing: { after: 80 }, children: (Array.isArray(t) ? t : [t]).map(run) });
const CAP = t => new Paragraph({ spacing: { after: 220 }, children: [new TextRun({ text: t, italics: true, size: 18 })] });
const img = (f, w, h) => new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, children: [new ImageRun({ type: "png", data: fs.readFileSync(path.join(D, f)), transformation: { width: w, height: h } })] });
function table(head, rows, widths, bold = new Set(), green = new Set()) {
  const cell = (t, w, hdr, b, g) => new TableCell({
    borders, width: { size: w, type: WidthType.DXA }, margins: { top: 45, bottom: 45, left: 80, right: 80 },
    shading: hdr ? { fill: "D9E2F3", type: ShadingType.CLEAR, color: "auto" } : (g ? { fill: "E2EFDA", type: ShadingType.CLEAR, color: "auto" } : undefined),
    children: [new Paragraph({ keepNext: true, alignment: hdr ? AlignmentType.CENTER : AlignmentType.LEFT, children: [new TextRun({ text: t, bold: hdr || b, size: 17 })] })]
  });
  return new Table({ width: { size: W, type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: head.map((h, i) => cell(h, widths[i], true)) }),
      ...rows.map((r, ri) => new TableRow({ children: r.map((c, i) => cell(c, widths[i], false, bold.has(ri + ":" + i), green.has(ri + ":" + i))) }))] });
}
const f4 = x => x.toFixed(4), f3 = x => x.toFixed(3);
const K = { 2: 1321, 3: 660, 4: 330, 5: 165, 6: 82, 7: 41, 8: 20, 9: 10, 10: 5 };
const rating = { old: { 2: .2765, 3: .1469, 4: .0865, 5: .0538, 6: .0311, 7: .0192, 8: .0130, 9: .0104, 10: .0075 },
  new: { 2: .2878, 3: .1555, 4: .0837, 5: .0486, 6: .0296, 7: .0188, 8: .0122, 9: .0053, 10: .0034 },
  km: { 3: .1514, 4: .1103, 5: .0632, 6: .0369, 7: .0212, 8: .0191, 9: .0154, 10: .0128 },
  bal: { 3: .1532, 4: .0916, 5: .0600, 6: .0341, 7: .0180, 8: .0179, 9: .0115, 10: .0092 },
  ward: { 3: .1634, 4: .0950, 5: .0601, 6: .0382, 7: .0250, 8: .0174, 9: .0114, 10: .0098 } };
const sir = { old: { 2: .2228, 3: .2284, 4: .2305, 5: .2352, 6: .2406, 7: .2507, 8: .2508, 9: .2578, 10: .2617 },
  new: { 2: .2230, 3: .2296, 4: .2362, 5: .2418, 6: .2490, 7: .2547, 8: .2583, 9: .2469, 10: .2475 } };
const sirx = { old: { 2: .0465, 3: .0436, 4: .0427, 5: .0409, 6: .0366, 7: .0363, 8: .0350, 9: .0289, 10: .0218 },
  new: { 2: .0476, 3: .0475, 4: .0472, 5: .0444, 6: .0407, 7: .0322, 8: .0301, 9: .0250, 10: .0226 } };

// Table: rating
const tR = [], bR = new Set(), gR = new Set();
[2, 3, 4, 5, 6, 7, 8, 9, 10].forEach((k, ri) => {
  const v = ["old", "new", "km", "bal", "ward"].map(m => rating[m][k]);
  const best = v.reduce((bi, x, i) => (x !== undefined && (v[bi] === undefined || x > v[bi])) ? i : bi, 0); bR.add(ri + ":" + (best + 1));
  if (rating.new[k] > rating.old[k]) gR.add(ri + ":2");
  tR.push([`L${k} (${K[k]})`, ...v.map(x => x === undefined ? "-" : f4(x))]);
});
// Table: Sir metric
const tS = [], gS = new Set();
[2, 3, 4, 5, 6, 7, 8, 9, 10].forEach((k, ri) => {
  if (sir.new[k] > sir.old[k]) gS.add(ri + ":2"); if (sirx.new[k] > sirx.old[k]) gS.add(ri + ":4");
  tS.push([`L${k} (${K[k]})`, f4(sir.old[k]), f4(sir.new[k]), f4(sirx.old[k]), f4(sirx.new[k])]);
});

const children = [
  new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun("Leaf-Aware Similarity: Description-Aware Evaluation on the 256-Paper Subsets and the Full 5,286-Paper Tree")] }),
  P([new TextRun({ text: "Waqar Ali  |  Report for Prof. Haw-Shiuan Chang", color: "555555" })]),
  P("Dear Professor Chang,"),
  P(["Thank you for your feedback on the last report. In your message you asked me for ", B("three things"), ": (1) to keep ", B("a = 0.5 as the default"), ", (2) to compute your new ", B("description-aware metric"), ", and (3) to build the ", B("whole tree for all 5,286 papers"), " with a = 0.5. I did all three, on both the ", B("256-paper subsets"), " (3 random seeds) and the ", B("full 5,286-paper tree"), ". While working on them, I also tried a few extra checks of my own, which I describe separately in Section 4. Every number in this report comes from the result files on Anvil and was checked against them."]),

  H1("Answers to your three points"),
  table(["You asked", "What I did", "256-paper subsets", "Full 5,286 papers"], [
    ["Keep a = 0.5 as the default", "All new runs and analyses use a = 0.5; the adaptive version is dropped.", "a = 0.5 trees of seeds 1-3 (already built)", "new full tree built with a = 0.5"],
    ["Compute mean_c sum_g p(g|c) sim(c,g)", "Computed for the old (a = 1) and new (a = 0.5) trees at every level, plus a shuffled baseline (chance level).", "Table 3 (Section 3.2)", "Table 2 (Section 3.2)"],
    ["Build the whole tree with a = 0.5", "Built and evaluated it with the original pipeline, then compared it with the old tree and k-means, balanced k-means, Ward.", "-", "Section 3.3, Table 1, Figures 1-2"],
  ], [2100, 3200, 2030, 2030]),
  P(""),

  H1("1. Summary"),
  BL([U("Your metric:"), " on the full tree the new tree scores higher at levels 2-8, and it is still higher after removing the chance part at levels 2-6. On the 256-paper subsets the raw score is higher at all levels 2-6, but the part above chance is about the same, so there the gain comes mainly from purer groups."]),
  BL([U("Closer to k-means:"), " the new tree agrees more with k-means than the old tree, on 256 papers (14 of 18 cases) and on all 5,286 papers (", B("every level 3-10"), ")."]),
  BL([U("Better topic match:"), " NMI with the OpenReview primary areas is higher at every level on both (L2-L7 on 256, L2-L11 on 5,286)."]),
  BL([U("Review scores:"), " on 256 papers the new tree was clearly better than the old one (rating: 16 of 18 cases). On the full corpus it is better only at the lower levels (rating L2-L3, quality L3-L8); k-means and Ward stay above both trees from level 4."]),
  BL([U("Extra check (paper intrusion):"), " the LLM finds the odd paper more often in the new tree, on both: 0.477 vs 0.428 (256) and ", B("0.587 vs 0.497"), " (5,286). With the summary shown: 0.729 vs 0.680 and ", B("0.760 vs 0.710"), "."]),

  H1("2. Terms used in this report"),
  table(["Term", "Meaning in simple words"], [
    ["Level (K)", "A layer of the tree; K is the number of groups at that layer. 256 papers: L2 = 64 groups ... L6 = 4. 5,286 papers: L2 = 1,321 groups ... L10 = 5."],
    ["Old / new tree", "Old = original merge similarity (a = 1, text only). New = 0.5 × text similarity + 0.5 × similarity of the average leaf-paper embeddings (a = 0.5)."],
    ["η² (eta squared)", "How much of the difference in review scores is explained by the groups. Higher is better."],
    ["ARI", "How similar two groupings are. 0 = no more than chance, 1 = identical. Used to compare the tree with k-means."],
    ["NMI", "How well the groups match a known labelling, here the OpenReview primary area of each paper. Higher is better."],
    ["Shuffled baseline", "The same score when the summaries are randomly swapped between groups (1,000 times). It shows what comes only from chance or from the mix of areas in a group."],
    ["Paper-intrusion test", "The LLM sees 5 papers: 4 from one group and 1 from another group. If it finds the odd one, the group is coherent. Chance = 0.20."],
    ["Dasgupta cost", "A standard score for a whole hierarchy: similar papers should be joined low in the tree. Lower is better."],
  ], [2200, 7160]),
  P(""),

  H1("3. Your three requests"),
  H2("3.1 Keep a = 0.5 as the default"),
  P(["You asked: adaptive alpha was not consistently better, so use 0.5 by default. ", B("What I did:"), " I kept a = 0.5 for everything in this round. This also matches the 256-paper results: adaptive alpha won only 40 of 90 head-to-head comparisons against a = 0.5, and a = 0.5 gave the largest gain over the old tree. The adaptive runs are kept only for reference."]),

  H2("3.2 Your description-aware metric"),
  P(["You asked to compute ", B("mean_c Σ_g p(g|c) · sim(c, g)"), ", where p(g|c) is the share of papers in group c with ground-truth label g, and sim(c, g) is the cosine similarity between the summary of c and the name of g."]),
  P([B("How I computed it."), " The ground-truth labels g are the 13 OpenReview primary areas of the papers. The name of g is the area id with \"_\" replaced by spaces (for example \"machine learning for sciences\"). The summary of a group is the node text at that level. Both are embedded with the same model as the tree (all-mpnet-base-v2). I computed it for the old and new trees at every level, on the 256-paper subsets (mean of seeds 1-3) and on the full tree."]),
  P([B("Shuffled baseline."), " I also computed the same score after randomly swapping the summaries between the groups of a level (1,000 times). The difference (\"minus shuffled\") is the part that really comes from the summaries, beyond chance and beyond the mix of areas in each group."]),
  P([B("Full 5,286 papers:")], { keepNext: true }),
  table(["Level (K)", "Old tree", "New tree", "Old: minus shuffled", "New: minus shuffled"], tS, [1560, 1950, 1950, 1950, 1950], new Set(), gS),
  CAP("Table 2. Your metric on all 5,286 papers. Green = new tree higher than old tree."),
  P([B("256-paper subsets (mean of 3 seeds):")], { keepNext: true }),
  table(["Level (K)", "Old tree", "New tree", "Old: minus shuffled", "New: minus shuffled"], [
    ["L2 (64)", "0.2331", "0.2359", "0.0411", "0.0413"],
    ["L3 (32)", "0.2398", "0.2450", "0.0368", "0.0316"],
    ["L4 (16)", "0.2513", "0.2575", "0.0345", "0.0252"],
    ["L5 (8)", "0.2417", "0.2581", "0.0210", "0.0208"],
    ["L6 (4)", "0.2431", "0.2761", "0.0086", "0.0150"],
  ], [1560, 1950, 1950, 1950, 1950], new Set(), new Set(["0:2", "1:2", "2:2", "3:2", "4:2", "0:4", "4:4"])),
  CAP("Table 3. Your metric on the 256-paper subsets. Green = new tree higher than old tree."),
  P([B("What I found."), " On the ", B("full tree"), " the new tree is higher at levels 2-8, and also after removing the shuffled part at levels 2-6 (it is lower at the top levels 9-10). So on the full data the summaries themselves fit the areas better. On the ", B("256-paper subsets"), " the raw score is higher at every level (for example 0.2761 vs 0.2431 at level 6), but the shuffled part rose by almost the same amount, so the gain there came mainly from purer groups, not from better summaries. Professor, I found this difference interesting; the shuffled baseline is what made it visible."]),

  H2("3.3 The whole tree with a = 0.5 for all 5,286 papers"),
  P([B("How I built it."), " I used exactly the same pipeline and models as the original tree (Qwen2.5-7B for summaries, Qwen2.5-3B as judge, Blossom matching), with ", B("sim = 0.5 × cos(text) + 0.5 × cos(average leaf embedding)"), " from level 2 upward. Levels 0-1 were copied from the original tree, so the two trees differ only through the new similarity. The job log confirms the setting (\"sim = 0.500 * cos(text) + 0.500 * cos(mean leaf emb)\"). The job saved the tree every 15 minutes and resubmitted itself at the 48 h limit; the tree and its full evaluation finished without errors on one A100 GPU. As a sanity check, the old tree's level-4 rating η² came out at 0.0865, the same as in our earlier study."]),
  P([B("What I found."), " The new similarity does what you expected: the tree moves ", B("clearly closer to k-means"), " (Figure 1a; ARI at level 4 goes from 0.166 to 0.224) and its groups follow the research areas better (Figure 1b; NMI at level 7 goes from 0.189 to 0.235). For the review scores the picture is mixed (Table 1, Figure 2):"]),
  BL(["At level 3 the new tree's rating η² (", B("0.1555"), ") is above the old tree (0.1469) and also above k-means (0.1514) and balanced k-means (0.1532)."]),
  BL(["For the ", B("quality"), " score the new tree is better than the old one at levels 3 to 8."]),
  BL(["For ", B("rating at levels 4-10"), " the old tree is slightly better, and at levels 9-10 the new tree is clearly lower. k-means and Ward stay above both trees from level 4 upward."]),
  img("fig1_kmeans_nmi.png", 624, 239),
  P([B("Figure 1. "), I("Full 5,286 papers. (a) ARI between each tree level and k-means with the same number of groups; the brown line (k-means vs Ward) shows how much two standard clusterings agree. (b) NMI with the OpenReview primary areas.")], { spacing: { after: 220 } }),
  table(["Level (K)", "Old tree", "New tree", "k-means", "Balanced k-means", "Ward"], tR, [1460, 1580, 1580, 1580, 1580, 1580], bR, gR),
  CAP("Table 1. Rating η² on all 5,286 papers. Bold = best method at that level. Green = new tree better than old tree."),
  img("fig2_rating.png", 560, 286),
  P([B("Figure 2. "), I("Rating η² per level on all 5,286 papers (log scale). Solid lines: the two trees; dashed: baselines.")], { spacing: { after: 220 } }),
  P(["For comparison, on the ", B("256-paper subsets"), " (last report) the new tree beat the old one in rating in 16 of 18 cases, and beat k-means, Ward and balanced k-means in 50-56 of 90 cases. So the review-score gain is clear on 256 papers but appears only at the lower levels on the full corpus."]),

  H1("4. What I tried in addition"),
  P("Professor, besides your three requests, a few questions came to my mind while I was working, so I added these checks. They use the same trees, so no extra tree had to be built. Each one was run on both the 256-paper subsets and the full tree."),
  H2("4.1 Shuffled baseline and contrastive score for your metric"),
  P([B("Why: "), "a very general summary is a little similar to every area name, so it can get a good score without being specific. ", B("How: "), "the shuffled baseline (Section 3.2) and a contrastive version (similarity to the right areas minus the average over all 13 areas). ", B("Found: "), "the contrastive score is higher for the new tree at levels 2-6 on the full tree, which agrees with the shuffled baseline; on 256 papers it is mixed."]),
  H2("4.2 Direct check: is the tree closer to k-means?"),
  P([B("Why: "), "your goal for the new similarity was to make the tree closer to k-means, so I measured this directly. ", B("How: "), "ARI and NMI between each tree level and the k-means, balanced k-means and Ward groups with the same number of groups. ", B("Found: "), "yes, on both."]),
  table(["Level (K, 256)", "Old vs k-means", "New vs k-means", "Old vs balanced", "New vs balanced"], [
    ["L2 (64)", "0.2715", "0.2988", "0.2507", "0.2903"],
    ["L3 (32)", "0.2334", "0.2724", "0.2051", "0.2579"],
    ["L4 (16)", "0.2049", "0.2656", "0.1745", "0.2446"],
    ["L5 (8)", "0.2269", "0.2814", "0.2022", "0.2501"],
    ["L6 (4)", "0.2236", "0.2685", "0.2082", "0.2405"],
    ["L7 (2)", "0.2016", "0.1286", "0.1386", "0.0871"],
  ], [1960, 1850, 1850, 1850, 1850], new Set(), new Set(["0:2", "1:2", "2:2", "3:2", "4:2", "0:4", "1:4", "2:4", "3:4", "4:4"])),
  CAP("Table 4. ARI with k-means and balanced k-means on the 256-paper subsets (mean of 3 seeds). Green = new tree closer. Over the 18 seed-level cases the new tree is closer in 14 (Wilcoxon p = 0.014)."),
  P("On all 5,286 papers the new tree is closer to k-means at every level from 3 to 10 (Figure 1a). The one exception is level 7 of the 256-paper trees, which has only 2 groups."),
  H2("4.3 Paper-intrusion test"),
  P([B("Why: "), "a well-known test from topic-model evaluation (Chang et al., 2009, \"Reading Tea Leaves\"). It checks whether a group is coherent, and it also works for k-means, which has no summaries. ", B("How: "), "Qwen2.5-7B saw 4 papers from one group and 1 intruder from another group of the same level, 60 items per level and method (levels 2-6 for 256, levels 3-7 for 5,286). In a second version the node's summary was also shown."]),
  img("fig3_intrusion.png", 580, 267),
  P([B("Figure 3. "), I("Full 5,286 papers: share of items where the LLM found the intruder (chance = 0.20). Right: the node summary was also shown.")], { spacing: { after: 220 } }),
  table(["Intruder found (accuracy)", "Old tree", "New tree", "k-means", "Balanced k-means", "Ward"], [
    ["256 papers, papers only", "0.428", "0.477", "0.496", "0.417", "0.504"],
    ["256 papers, with summary", "0.680", "0.729", "-", "-", "-"],
    ["5,286 papers, papers only", "0.497", "0.587", "0.607", "0.610", "0.637"],
    ["5,286 papers, with summary", "0.710", "0.760", "-", "-", "-"],
  ], [2560, 1360, 1360, 1360, 1360, 1360], new Set(), new Set(["0:2", "1:2", "2:2", "3:2"])),
  CAP("Table 5. Paper-intrusion accuracy, mean over levels (and over the 3 seeds for 256 papers). Green = new tree better than old tree."),
  P([B("Found: "), "the new tree is more coherent than the old one on both, but still a little below the baselines when only papers are shown. When the summary is shown, both trees improve a lot and the new tree is best (0.729 and ", B("0.760"), "), which means the summaries really help to understand a group; k-means cannot do this because it has no summaries."]),
  H2("4.4 Other checks"),
  table(["Check", "256-paper subsets (mean of 3 seeds)", "Full 5,286 papers"], [
    ["Top-1 area (closest area name = main area of the group)", "Old tree better at levels 3-5", "Mixed: old better at levels 2, 4, 7, 8, 9; new better at 3 and 5"],
    ["Summary finds its own group (Recall@1)", "Both very high (0.83-1.00); mixed", "Both very high (0.79-1.00); old slightly better at 5 of 9 levels"],
    ["Dasgupta cost, ratio to a random tree (lower = better)", "Old 0.955, new 0.951 (new better in 2 of 3 seeds); Ward 0.936", "Old 0.9949, new 0.9963 (about the same); Ward 0.9421"],
  ], [3000, 3180, 3180]),
  CAP("Table 6. Other checks, new tree compared with the old tree."),

  H1("5. Limitations"),
  BL("On the full corpus the review-score gain appears only at the lower levels; at the top levels (9-10) the new tree is weaker for rating."),
  BL("k-means and Ward are still above both trees for review scores from level 4 upward, and in the intrusion test without summaries."),
  BL("The full tree was built once, so I cannot give a spread over runs for the full corpus; the 256-paper results are noisy (seed 2 is weak for every method)."),

  H1("6. Possible next steps"),
  BL([B("Stronger leaf weight only at the top levels"), " (for example a = 0.5 below level 8 and a smaller a above), since the top levels are where the new tree loses."]),
  BL([B("Let the summary model see a few central leaf papers"), " of each node, to make the upper summaries more specific (this targets your description metric directly)."]),
  P("Professor, please let me know what you think about these, and I will follow your direction."),

  H1("7. Where everything is"),
  BL(["Full tree and all its results: branch ", B("neurips5286_full_alpha0.5"), ", folder neurips5286_full_alpha0.5/ (analysis/full_metrics.md, analysis/full_intrusion.md):"]),
  P([new TextRun({ text: "https://github.com/waqi786/All_Papers_5286_2025_Neurips/tree/neurips5286_full_alpha0.5", color: "1F4E79", underline: {} })]),
  BL(["256-paper results: branch ", B("leafaware_256"), ", folder leafaware_256/ (analysis/description_metrics.md, analysis/intrusion.md, analysis/kmeans_agreement.md):"]),
  P([new TextRun({ text: "https://github.com/waqi786/All_Papers_5286_2025_Neurips/tree/leafaware_256", color: "1F4E79", underline: {} })]),
  P("Best regards,"), P("Waqar Ali"),
];

const doc = new Document({
  styles: { default: { document: { run: { font: FONT, size: 21 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { font: FONT, size: 32, bold: true }, paragraph: { spacing: { before: 0, after: 120 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 26, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 260, after: 110 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 22, bold: true }, paragraph: { spacing: { before: 180, after: 90 }, keepNext: true, outlineLevel: 1 } }] },
  numbering: { config: [{ reference: "b", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  sections: [{ properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1300, right: 1440, bottom: 1300, left: 1440 } } }, children }]
});
Packer.toBuffer(doc).then(b => { fs.writeFileSync(path.join(D, "Report_for_Sir_256_and_5286.docx"), b); console.log("OK"); });
