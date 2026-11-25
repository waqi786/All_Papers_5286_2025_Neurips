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
  new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun("Full NeurIPS Tree with the New Similarity, and Description-Aware Evaluation")] }),
  P([new TextRun({ text: "Waqar Ali  |  Report for Prof. Haw-Shiuan Chang", color: "555555" })]),
  P("Dear Professor Chang,"),
  P(["Thank you for your feedback. As you suggested, I kept ", B("a = 0.5 as the default"), ", built the ", B("whole tree for all 5,286 papers"), " with it, and computed ", B("your new description metric"), ". While doing this, I also tried a few extra checks of my own, which I explain separately in Section 4. All numbers come directly from the output files on Anvil."]),

  H1("Answers to your three points"),
  table(["Your point", "What I did", "Where in this report"], [
    ["Keep a = 0.5 as the default (adaptive is not consistently better)", "Done. All new runs use a = 0.5; the adaptive version is not used any more.", "Here and Section 3.1"],
    ["Compute the new metric: mean_c sum_g p(g|c) sim(c,g)", "Done on both the 256-paper subsets (3 seeds) and the full 5,286-paper trees, old vs new, with a shuffled baseline to show the chance level.", "Section 3.2, Tables 2 and 3"],
    ["Build the whole tree with a = 0.5 for all NeurIPS papers", "Done. The full tree and its full evaluation finished without errors, and I compared it with the old tree and with k-means, balanced k-means and Ward.", "Section 3.1, Table 1, Figures 1-2"],
  ], [3000, 4300, 2060]),
  P(""),

  H1("1. Summary"),
  BL([U("Closer to k-means:"), " the new full tree agrees more with the k-means groups than the old tree at ", B("every level from 3 to 10"), " (ARI, Figure 1a)."]),
  BL([U("Better topic match:"), " agreement with the OpenReview primary areas (NMI) is higher at ", B("every level from 2 to 11"), " (Figure 1b)."]),
  BL([U("Your description metric:"), " higher for the new tree at levels 2 to 8. After removing the chance part (shuffled descriptions), it is still higher at levels 2 to 6."]),
  BL([U("Review scores:"), " mixed. The new tree is better at the lower levels (rating at levels 2-3, quality at levels 3-8), but worse for rating at levels 4-10. k-means and Ward are still above both trees at most levels."]),
  BL([U("Extra check (paper intrusion):"), " an LLM finds the odd paper in a group more often with the new tree: ", B("0.587 vs 0.497"), ", and ", B("0.760 vs 0.710"), " when the node summary is also shown."]),

  H1("2. Terms used in this report"),
  table(["Term", "Meaning in simple words"], [
    ["Level (K)", "A layer of the tree. K is the number of groups at that layer (level 2 has 1,321 groups, level 10 has 5)."],
    ["η² (eta squared)", "How much of the difference in review scores is explained by the groups. Higher is better."],
    ["ARI", "How similar two groupings are. 0 = no more than chance, 1 = identical. Used here to compare the tree with k-means."],
    ["NMI", "How well the groups match a known labelling, here the OpenReview primary area of each paper. Higher is better."],
    ["Shuffled baseline", "The same score when the descriptions are randomly swapped between groups. It shows the part that comes only from chance or from the group mix."],
    ["Paper-intrusion test", "The LLM sees 5 papers: 4 from one group and 1 from another group. If it can find the odd one, the group is coherent."],
    ["Dasgupta cost", "A standard score for a whole hierarchy: similar papers should be joined low in the tree. Lower is better."],
  ], [2200, 7160]),
  P(""),

  H1("3. Your tasks"),
  H2("3.1 Full tree with a = 0.5"),
  P(["I built the tree for all 5,286 papers with ", B("sim = 0.5 × cos(text) + 0.5 × cos(average leaf embedding)"), " from level 2 upward, using exactly the same pipeline as the original tree (same models, same evaluation). Levels 0-1 were shared with the original tree, so any difference comes only from the new similarity. The job log confirms the setting: \"sim = 0.500 * cos(text) + 0.500 * cos(mean leaf emb)\". The tree and its full evaluation finished without errors. As a sanity check, the old tree's level-4 rating η² came out at 0.0865, the same value as in our earlier study."]),
  img("fig1_kmeans_nmi.png", 624, 239),
  P([B("Figure 1. "), I("(a) ARI between each tree level and k-means with the same number of groups. The brown line (k-means vs Ward) shows how much two standard clusterings agree with each other. (b) NMI with the OpenReview primary areas.")], { spacing: { after: 220 } }),
  P(["The new similarity does what you expected: the tree moves ", B("clearly closer to k-means"), " (for example, ARI at level 4 goes from ", B("0.166 to 0.224"), ") and its groups follow the research areas better (NMI at level 7 goes from ", B("0.189 to 0.235"), ")."]),
  P("For the review scores, the picture is mixed (Table 1 and Figure 2):"),
  BL(["At level 3 the new tree's rating η² (", B("0.1555"), ") is above the old tree (0.1469) and also above k-means (0.1514) and balanced k-means (0.1532)."]),
  BL(["For the ", B("quality"), " score the new tree is better than the old tree at levels 3 to 8."]),
  BL(["For ", B("rating at levels 4-10"), " the old tree is slightly better, and at the top levels (9-10) the new tree is clearly lower. k-means and Ward stay above both trees from level 4 upward."]),
  table(["Level (K)", "Old tree", "New tree", "k-means", "Balanced k-means", "Ward"], tR, [1460, 1580, 1580, 1580, 1580, 1580], bR, gR),
  CAP("Table 1. Rating η² on all 5,286 papers. Bold = best method at that level. Green = new tree better than old tree."),
  img("fig2_rating.png", 560, 286),
  P([B("Figure 2. "), I("Rating η² per level (log scale). Solid lines are the two trees, dashed lines the baselines.")], { spacing: { after: 220 } }),

  H2("3.2 Your description metric"),
  P(["For each group c: ", B("score = Σ_g p(g|c) · cos(summary of c, name of g)"), ", then the mean over all groups of a level. p(g|c) is the share of papers in c whose primary area is g. I used the 13 OpenReview primary areas as g (the name is the area id with \"_\" replaced by spaces, e.g. \"machine learning for sciences\") and the same embedding model as the tree (all-mpnet-base-v2)."]),
  P(["I also computed the same score with the summaries ", B("randomly shuffled"), " between groups (1,000 times). The difference (\"minus shuffled\") shows how much the actual summary helps beyond chance and beyond the area mix of the group."]),
  table(["Level (K)", "Old tree", "New tree", "Old: minus shuffled", "New: minus shuffled"], tS, [1560, 1950, 1950, 1950, 1950], new Set(), gS),
  CAP("Table 2. Your description metric on all 5,286 papers. Green = new tree higher than old tree."),
  P(["On the ", B("full corpus"), ", the new tree is higher at ", B("levels 2-8"), ", and also after removing the shuffled part at ", B("levels 2-6"), ". It is lower at the top levels (9-10). So on the full data the gain is real: it is not only the mix of areas in the groups, the summaries themselves fit the areas better."]),
  P([B("256-paper subsets."), " I also computed the metric on the three 256-paper subsets (mean over seeds 1-3), as you asked me to try things there first:"]),
  table(["Level (K)", "Old tree", "New tree", "Old: minus shuffled", "New: minus shuffled"], [
    ["L2 (64)", "0.2331", "0.2359", "0.0411", "0.0413"],
    ["L3 (32)", "0.2398", "0.2450", "0.0368", "0.0316"],
    ["L4 (16)", "0.2513", "0.2575", "0.0345", "0.0252"],
    ["L5 (8)", "0.2417", "0.2581", "0.0210", "0.0208"],
    ["L6 (4)", "0.2431", "0.2761", "0.0086", "0.0150"],
  ], [1560, 1950, 1950, 1950, 1950], new Set(), new Set(["0:2", "1:2", "2:2", "3:2", "4:2", "0:4", "4:4"])),
  CAP("Table 3. Your description metric on the 256-paper subsets (mean of 3 seeds). Green = new tree higher than old tree."),
  P(["Here the raw score is higher for the new tree at every level (for example ", B("0.2761 vs 0.2431"), " at level 6), but the shuffled baseline rose by almost the same amount, so the part above chance is about the same (and lower at levels 3-4). On the small subsets, the gain therefore came mainly from ", B("purer groups"), ", while on the full corpus the summaries also improved. Professor, I think this difference is worth noting: the shuffled baseline is what made it visible."]),

  H1("4. What I tried in addition"),
  P("Professor, besides your tasks, a few questions came to my mind while I was working, so I added these checks. They use the same trees, so they did not need any extra tree building."),
  H2("4.1 Shuffled baseline for your metric"),
  P(["Why: a very general summary is somewhat similar to every area name, so it can get a good score without being specific. The shuffled baseline (Section 3.2) separates this effect, and it is what showed the difference between the 256-paper subsets and the full corpus. I also computed a ", B("contrastive"), " version (right areas minus all areas), which is higher for the new tree at levels 2-6 as well."]),
  H2("4.2 Paper-intrusion test"),
  P(["Why: this is a well-known test from topic-model evaluation (Chang et al., 2009, \"Reading Tea Leaves\"). It checks if a group is coherent, and it also works for k-means, which has no summaries. How: Qwen2.5-7B saw 4 papers from one group and 1 intruder from another group, at levels 3-7, 60 items per level and method."]),
  img("fig3_intrusion.png", 580, 267),
  P([B("Figure 3. "), I("Share of items where the LLM found the intruder (chance = 0.20). Right side: the node's summary was also shown.")], { spacing: { after: 220 } }),
  P(["The new tree is clearly better than the old one (", B("0.587 vs 0.497"), "), but still a little below the baselines (0.607-0.637). When the summary is shown, both trees improve a lot, and the new tree reaches ", B("0.760"), " (old 0.710). This means the summaries really help to understand a group. On the 256-paper subsets the result was the same: 0.477 vs 0.428 without summaries, and 0.729 vs 0.680 with summaries."]),
  H2("4.3 Other checks"),
  table(["Check", "256-paper subsets (mean of 3 seeds)", "Full 5,286 papers"], [
    ["Direct agreement with k-means (ARI), new vs old", "Higher in 14 of 18 cases (levels 2-7, 3 seeds); higher on average at levels 2-6", "Higher at all levels 3-10 (Figure 1a)"],
    ["Top-1 area (closest area name = main area of the group)", "Old tree better at levels 3-5", "Mixed: old better at levels 2, 4, 7, 8, 9; new better at 3 and 5"],
    ["Summary finds its own group (Recall@1)", "Both very high (0.83-1.00); mixed", "Both very high (0.79-1.00); old slightly better at 5 of 9 levels"],
    ["Dasgupta cost, ratio to a random tree (lower = better)", "Old 0.955, new 0.951 (new better in 2 of 3 seeds); Ward 0.936", "Old 0.9949, new 0.9963 (about the same); Ward 0.9421"],
  ], [3000, 3180, 3180]),
  CAP("Table 4. Extra checks, new tree compared with the old tree."),

  H1("5. Limitations"),
  BL("The review-score gain appears only at the lower levels; at the top levels (9-10) the new tree is weaker for rating."),
  BL("k-means and Ward are still above both trees for review scores from level 4 upward, and in the intrusion test without summaries."),
  BL("The full tree was built once (one run), so I cannot give a spread over runs for the full corpus."),

  H1("6. Possible next steps"),
  BL([B("Stronger leaf weight only at the top levels"), " (for example a = 0.5 below level 8 and a smaller a above), since the top levels are where the new tree loses."]),
  BL([B("Let the summary model see a few central leaf papers"), " of each node, to make the upper summaries more specific (this targets your description metric directly)."]),
  P("Professor, please let me know what you think about these, and I will follow your direction."),

  H1("7. Where everything is"),
  BL(["Full tree and all its results: branch ", B("neurips5286_full_alpha0.5"), ", folder neurips5286_full_alpha0.5/ (analysis/full_metrics.md, analysis/full_intrusion.md):"]),
  P([new TextRun({ text: "https://github.com/waqi786/All_Papers_5286_2025_Neurips/tree/neurips5286_full_alpha0.5", color: "1F4E79", underline: {} })]),
  BL(["256-paper results: branch ", B("leafaware_256"), ", folder leafaware_256/ (analysis/description_metrics.md, analysis/intrusion.md):"]),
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
Packer.toBuffer(doc).then(b => { fs.writeFileSync(path.join(D, "Report_for_Sir_Full_Tree_and_Description_Metrics.docx"), b); console.log("OK"); });
