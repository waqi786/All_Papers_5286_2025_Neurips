// Short report for Prof. Chang: his description metric for k-means, balanced k-means and Ward (and both trees).
const fs = require("fs"), path = require("path");
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun, AlignmentType,
  HeadingLevel, WidthType, ShadingType, BorderStyle, LevelFormat, ExternalHyperlink } = require("docx");
const D = __dirname, W = 9360, FONT = "Arial", R = JSON.parse(fs.readFileSync(path.join(D, "data.json")));
const bd = { style: BorderStyle.SINGLE, size: 4, color: "9E9E9E" }; const borders = { top: bd, bottom: bd, left: bd, right: bd };
const run = x => typeof x === "string" ? new TextRun(x) : x;
const P = (t, o = {}) => new Paragraph({ spacing: { after: 120 }, ...o, children: (Array.isArray(t) ? t : [t]).map(run) });
const B = t => new TextRun({ text: t, bold: true });
const U = t => new TextRun({ text: t, bold: true, underline: {} });
const H1 = t => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const BL = t => new Paragraph({ numbering: { reference: "b", level: 0 }, spacing: { after: 80 }, children: (Array.isArray(t) ? t : [t]).map(run) });
const NL = t => new Paragraph({ numbering: { reference: "n", level: 0 }, spacing: { after: 80 }, children: (Array.isArray(t) ? t : [t]).map(run) });
const CAP = t => new Paragraph({ spacing: { before: 60, after: 220 }, children: [new TextRun({ text: t, italics: true, size: 18 })] });
const img = (f, w, h) => new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, children: [new ImageRun({ type: "png", data: fs.readFileSync(path.join(D, f)), transformation: { width: w, height: h } })] });
function table(head, rows, widths, bold = new Set(), green = new Set()) {
  const cell = (t, w, hdr, b, g, last) => new TableCell({
    borders, width: { size: w, type: WidthType.DXA }, margins: { top: 45, bottom: 45, left: 80, right: 80 },
    shading: hdr ? { fill: "D9E2F3", type: ShadingType.CLEAR, color: "auto" } : (g ? { fill: "E2EFDA", type: ShadingType.CLEAR, color: "auto" } : undefined),
    children: [new Paragraph({ keepNext: true, alignment: AlignmentType.CENTER, children: [new TextRun({ text: t, bold: hdr || b, size: 17 })] })]
  });
  return new Table({ width: { size: W, type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: head.map((h, i) => cell(h, widths[i], true)) }),
      ...rows.map((r, ri) => new TableRow({ children: r.map((c, i) => cell(c, widths[i], false, bold.has(ri + ":" + i), green.has(ri + ":" + i), ri === rows.length - 1)) }))] });
}
const f4 = x => x.toFixed(4);
const HEAD = ["Level (K)", "Old tree (a=1)", "New tree (a=0.5)", "k-means", "Balanced k-means", "Ward"];
const WID = [1560, 1560, 1560, 1560, 1560, 1560];
function levelTable(LV, Y, SD) {
  const rows = [], b = new Set(), g = new Set();
  LV.forEach((lv, i) => { const v = Y[i]; const m = v.indexOf(Math.max(...v));
    rows.push([lv, ...v.map((x, j) => f4(x) + (SD ? ` (${SD[i][j].toFixed(3)})` : ""))]); b.add(i + ":" + (m + 1)); g.add(i + ":" + (m + 1)); });
  return table(HEAD, rows, WID, b, g);
}

const SL = R.S_LV, FL = R.F_LV;
function avgTable() {
  const rows = [], b = new Set(), g = new Set(); let i = 0;
  for (const [k, lab] of [["Prof. Chang's metric", "Prof. Chang's metric"], ["Excess over shuffled", "Excess over shuffled"], ["Contrastive", "Contrastive"], ["Top-1 area", "Top-1 area"]]) {
    for (const [sk, nm] of [["savg", "256"], ["favg", "5,286"]]) {
      const v = R.WINS[k][sk]; const m = v.indexOf(Math.max(...v));
      rows.push([lab + " (" + nm + ")", ...v.map(f4)]); b.add(i + ":" + (m + 1)); g.add(i + ":" + (m + 1)); i++; } }
  return table(["Measure (papers)", "Old tree (a=1)", "New tree (a=0.5)", "k-means", "Balanced k-means", "Ward"], rows, [2160, 1440, 1440, 1440, 1440, 1440], b, g);
}
function winTable() {
  const rows = [];
  for (const k of Object.keys(R.WINS)) {
    rows.push([k + " (256, 5 levels)", ...R.WINS[k].s.map(String)]);
    rows.push([k + " (5,286, 8 levels)", ...R.WINS[k].f.map(String)]); }
  const b = new Set(), g = new Set();
  rows.forEach((r, i) => { const v = r.slice(1).map(Number); const m = Math.max(...v); v.forEach((x, j) => { if (x === m) { b.add(i + ":" + (j + 1)); g.add(i + ":" + (j + 1)); } }); });
  return table(["Measure", "Old tree (a=1)", "New tree (a=0.5)", "k-means", "Balanced k-means", "Ward"], rows, [2160, 1440, 1440, 1440, 1440, 1440], b, g);
}
function plainTable(LV, Y, SD) {  // no best marking (chance level)
  return table(HEAD, LV.map((lv, i) => [lv, ...Y[i].map((x, j) => f4(x) + (SD ? ` (${SD[i][j].toFixed(3)})` : ""))]), WID);
}
function refTable(LV, OWN, CEN) {
  const rows = LV.map((lv, i) => [lv, f4(OWN[i][0]), f4(OWN[i][1]), ...CEN[i].map(f4)]);
  return table(["Level (K)", "Old tree, own summaries", "New tree, own summaries", "Old tree, central paper", "New tree, central paper", "k-means, central paper", "Balanced, central paper", "Ward, central paper"],
    rows, [1080, 1200, 1200, 1176, 1176, 1176, 1176, 1176]);
}
let T = 0; const tc = t => CAP(`Table ${++T}. ${t}`); let Fg = 0; const fc = t => CAP(`Figure ${++Fg}. ${t}`);
const EX = t => P([new TextRun({ text: t, size: 19 })], { spacing: { after: 80 }, keepNext: true });

const C = [];
C.push(new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun("Professor Chang's Metric for k-means, Balanced k-means and Ward")] }));
C.push(P([new TextRun({ text: "Follow-up report, Waqar Ali, November 2026", italics: true, color: "555555" })], { spacing: { after: 200 } }));
C.push(P(["Professor Chang asked: ", new TextRun({ text: "\"Can you also compute the performance of kmeans, balanced kmeans, and Ward using the new metric?\"", italics: true }),
  " This report answers that question for both settings from my previous report: the ", B("256-paper subsets"), " (levels L2-L6, mean of 3 seeds) and the ", B("full 5,286-paper corpus"), " (levels L3-L10). All numbers come directly from the result files in the repository."]));

C.push(H1("1. How the baselines were scored"));
C.push(P(["The metric needs a text description for every cluster, but k-means, balanced k-means and Ward only give groups of papers. So I gave ", U("every cluster of every method a description made in exactly the same way"), ":"]));
C.push(BL(["Qwen2.5-7B-Instruct (greedy decoding) reads the 20 papers closest to the cluster centre and writes a 2-3 sentence description of their common topic."]));
C.push(BL(["The clusters of the ", B("two trees"), " (old a=1, new a=0.5) were described ", B("the same way"), ", so all five methods are compared under identical conditions. The trees' own hierarchical summaries are shown separately as a reference (Section 5)."]));
C.push(BL(["Every method uses the same number of clusters K at each level (K of the tree level)."]));
C.push(P([B("The four measures (higher is better for all of them):")], { spacing: { before: 120, after: 80 } }));
C.push(table(["Measure", "What it means"], [
  ["Prof. Chang's metric", "mean over clusters c of sum over areas g of p(g|c) x cos(description of c, name of g); g = the 13 OpenReview primary areas, embeddings all-mpnet-base-v2"],
  ["Shuffled (chance level)", "the same metric after swapping descriptions randomly between the clusters of a level (1,000 shuffles)"],
  ["Excess over shuffled", "metric minus shuffled: how much better a description fits its own cluster than a random cluster"],
  ["Contrastive", "score with the cluster's own areas minus the average score with all 13 areas: is the description specific?"],
  ["Top-1 area", "share of clusters whose description is closest to the name of the cluster's majority area"]], [2400, 6960]));
C.push(tc("The measures used in this report."));

C.push(H1("2. Main result"));
C.push(EX("Table 2 averages every measure over all levels. Green = best method in that row."));
C.push(avgTable()); C.push(tc("Average over levels for each measure (256: L2-L6, mean of 3 seeds; 5,286: L3-L10)."));
C.push(img("fig_averages.png", 600, 304));
C.push(fc("The averages of Table 2 as bars (top: 256 subsets, bottom: full corpus). The best method in each panel has a thicker border. The y-axes are zoomed in, so read the printed values."));
C.push(EX("Table 3 counts at how many levels each method is the best (ties count for every tied method)."));
C.push(winTable()); C.push(tc("Number of levels where each method is the best."));
C.push(P([U("In short:"), " when every method gets the same kind of description, the five groupings are ", B("very close on Professor Chang's metric (within about 0.01)"), " and the trees do not come out on top. But the ", B("new tree has the best top-1 area match of all five methods in both settings"), " (0.4750 and 0.4616), and it is better than the old tree on most measures."]));
C.push(BL([B("Prof. Chang's metric: "), "best average is balanced k-means on 256 (0.2490) and k-means on 5,286 (0.2482). The new tree is second on 5,286 (0.2445). Most gaps are smaller than the spread between seeds."]));
C.push(BL([B("Excess over shuffled: "), "k-means and Ward are highest. Part of the raw score of the trees and balanced k-means comes from their more even cluster sizes, which also raises their chance level."]));
C.push(BL([B("Contrastive: "), "the new tree is best on 256 (0.0712); k-means is best on 5,286 (0.0794)."]));

C.push(H1("3. Full tables: 256-paper subsets"));
C.push(P("Mean of 3 seeds, standard deviation in brackets. Green = best per row."));
C.push(img("fig_baselines_new_metric.png", 560, 383));
C.push(fc("Prof. Chang's metric (top) and excess over shuffled (bottom) per level. Left: 256 subsets, right: full corpus."));
C.push(EX("Prof. Chang's metric per level:")); C.push(levelTable(SL, R.S_SIR, R.S_SD)); C.push(tc("256 subsets: Prof. Chang's metric."));
C.push(EX("The same metric with shuffled descriptions (chance level, so no best is marked):")); C.push(plainTable(SL, R.S_RND, null)); C.push(tc("256 subsets: chance level (shuffled descriptions)."));
C.push(EX("Metric minus shuffled:")); C.push(levelTable(SL, R.S_EXC, R.S_EXC_SD)); C.push(tc("256 subsets: excess over shuffled."));
C.push(EX("Contrastive:")); C.push(levelTable(SL, R.S_CON, R.S_CON_SD)); C.push(tc("256 subsets: contrastive."));
C.push(EX("Top-1 area:")); C.push(levelTable(SL, R.S_TOP, null)); C.push(tc("256 subsets: top-1 area."));

C.push(H1("4. Full tables: full 5,286-paper corpus"));
C.push(P("One run on all papers. Green = best per row."));
C.push(EX("Prof. Chang's metric per level:")); C.push(levelTable(FL, R.F_SIR, null)); C.push(tc("5,286 papers: Prof. Chang's metric."));
C.push(EX("The same metric with shuffled descriptions (chance level, so no best is marked):")); C.push(plainTable(FL, R.F_RND, null)); C.push(tc("5,286 papers: chance level (shuffled descriptions)."));
C.push(EX("Metric minus shuffled:")); C.push(levelTable(FL, R.F_EXC, null)); C.push(tc("5,286 papers: excess over shuffled."));
C.push(EX("Contrastive:")); C.push(levelTable(FL, R.F_CON, null)); C.push(tc("5,286 papers: contrastive."));
C.push(EX("Top-1 area:")); C.push(levelTable(FL, R.F_TOP, null)); C.push(tc("5,286 papers: top-1 area."));

C.push(H1("5. Reference: trees' own summaries and the central-paper rule"));
C.push(P(["These use a ", B("different description method"), " from Sections 2-4, so they are only a reference. \"Own summaries\" = the node summaries the tree already has (built bottom-up). \"Central paper\" = the paper closest to the cluster centre used as the description, the same rule for every method."]));
C.push(refTable(SL, R.S_OWN, R.S_CEN)); C.push(tc("256 subsets: Prof. Chang's metric with own summaries and with the central-paper rule (mean of 3 seeds)."));
C.push(refTable(FL, R.F_OWN, R.F_CEN)); C.push(tc("5,286 papers: Prof. Chang's metric with own summaries and with the central-paper rule."));
C.push(BL(["The new tree's own summaries score higher than any LLM description of any method at L6-L7 on 5,286 (0.2490 and 0.2547 vs best 0.2398 and 0.2482) and at L6 on 256 (0.2761 vs 0.2621). At finer levels they are lower."]));
C.push(BL(["The central-paper rule gives about 0.19-0.23 for every method, so the LLM descriptions add about 0.03 for all methods."]));

C.push(H1("6. Where the new tree does well"));
C.push(BL([B("Top-1 area: "), "best average of all five methods in both settings (0.4750 on 256, 0.4616 on 5,286) and best at 5 of 8 levels on 5,286. Its descriptions point to the right area more often."]));
C.push(BL([B("New tree vs old tree on 5,286: "), "higher excess at ", B("all 8 levels"), ", higher contrastive at 7 of 8, higher metric at 5 of 8. On 256 the new tree is also above the old tree on average excess (0.0329 vs 0.0284), contrastive and top-1."]));

C.push(H1("7. Possible next steps (I would value your opinion)"));
C.push(NL([B("Hierarchical descriptions for the baselines too. "), "Ward is already a hierarchy and k-means can be applied recursively. Their summaries could be built bottom-up like the tree's. This would test fairly whether the tree's structure gives better descriptions, which is where the tree looked strongest (Section 5)."]));
C.push(NL([B("Sibling-contrastive summaries. "), "Ask the summarizer what makes a node different from its sibling nodes. This needs a hierarchy and may raise top-1 and excess."]));
C.push(NL([B("Summary-guided reassignment. "), "After the tree is built, move each paper to the node whose summary fits it best, rewrite the summaries, and repeat 2-3 times."]));
C.push(P(["Professor, if you think one of these is worth doing, I would start with the first one, and use more seeds so that small differences can be tested properly."]));

C.push(H1("8. Code and results"));
C.push(P(["Repository (branch neurips5286_full_alpha0.5): ", new ExternalHyperlink({ link: "https://github.com/waqi786/All_Papers_5286_2025_Neurips/tree/neurips5286_full_alpha0.5",
  children: [new TextRun({ text: "github.com/waqi786/All_Papers_5286_2025_Neurips", style: "Hyperlink" })] })]));
C.push(BL("256 subsets: leafaware_256/baseline_desc_metric.py, results in leafaware_256/analysis/baseline_desc_metric.md (and .json)."));
C.push(BL("Full corpus: neurips5286_full_alpha0.5/full_baseline_desc_metric.py, results in neurips5286_full_alpha0.5/analysis/full_baseline_desc_metric.md (and .json)."));
C.push(BL("All generated cluster descriptions are saved (baseline_desc_cache.json, full_baseline_desc_cache.json), so every number can be checked or reproduced."));

const doc = new Document({
  styles: { default: { document: { run: { font: FONT, size: 21 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { font: FONT, size: 32, bold: true }, paragraph: { spacing: { before: 0, after: 80 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 26, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 260, after: 110 }, keepNext: true, outlineLevel: 0 } }] },
  numbering: { config: [
    { reference: "b", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] },
    { reference: "n", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 300 } } } }] }] },
  sections: [{ properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1300, right: 1440, bottom: 1300, left: 1440 } } }, children: C }]
});
Packer.toBuffer(doc).then(b => { fs.writeFileSync(path.join(D, "Report_for_Sir_Baselines_New_Metric.docx"), b); console.log("ok"); });
