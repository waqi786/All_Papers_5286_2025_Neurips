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
    children: [new Paragraph({ keepNext: !last, alignment: AlignmentType.CENTER, children: [new TextRun({ text: t, bold: hdr || b, size: 17 })] })]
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
// average table
const avgRows = [["256 subsets (L2-L6, 3 seeds)", ...R.S_AVG.map(f4)], ["Full 5,286 (L3-L10)", ...R.F_AVG.map(f4)]];
const avgB = new Set(), avgG = new Set();
[R.S_AVG, R.F_AVG].forEach((v, i) => { const m = v.indexOf(Math.max(...v)); avgB.add(i + ":" + (m + 1)); avgG.add(i + ":" + (m + 1)); });

const C = [];
C.push(new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun("Professor Chang's Metric for k-means, Balanced k-means and Ward")] }));
C.push(P([new TextRun({ text: "Short follow-up report, Waqar Ali, November 2026", italics: true, color: "555555" })], { spacing: { after: 200 } }));
C.push(P(["Professor Chang asked: ", new TextRun({ text: "\"Can you also compute the performance of kmeans, balanced kmeans, and Ward using the new metric?\"", italics: true }),
  " This report answers that question for both settings from my previous report: the ", B("256-paper subsets"), " and the ", B("full 5,286-paper corpus"), "."]));

C.push(H1("1. How the baselines were scored"));
C.push(P(["The metric needs a text description for every cluster, but k-means, balanced k-means and Ward only give groups of papers, not descriptions. So I gave ", U("every cluster of every method a description made in exactly the same way"), ":"]));
C.push(BL(["Qwen2.5-7B-Instruct (greedy decoding) reads the 20 papers closest to the cluster centre and writes a 2-3 sentence description of their common topic."]));
C.push(BL(["The clusters of the ", B("two trees"), " (old a=1 and new a=0.5) were described ", B("the same way"), ", so all five methods are compared under identical conditions. The trees' own hierarchical summaries are reported separately as a reference."]));
C.push(BL(["Every method uses the same number of clusters K at each level (K of the tree level)."]));
C.push(BL([B("Metric: "), "mean over clusters c of sum over areas g of p(g|c) x cos(description of c, name of g), with g = the 13 OpenReview primary areas and all-mpnet-base-v2 embeddings. Higher is better."]));
C.push(BL([B("Extra checks: "), "the same metric with descriptions shuffled between clusters (chance level), the ", B("excess"), " over this chance level, and ", B("top-1"), " (does the description's closest area match the cluster's majority area)."]));
C.push(BL(["256 subsets: levels L2-L6, mean of 3 seeds. Full corpus: levels L3-L10."]));

C.push(H1("2. Main result"));
C.push(P("Table 1 gives the average of the metric over all levels. Figure 1 shows every level, and the appendix has the full tables."));
C.push(table(["Setting", "Old tree (a=1)", "New tree (a=0.5)", "k-means", "Balanced k-means", "Ward"], avgRows, [2160, 1440, 1440, 1440, 1440, 1440], avgB, avgG));
C.push(CAP("Table 1. Professor Chang's metric averaged over levels (best in green)."));
C.push(P([U("In short: when every method gets the same kind of description, the five groupings score very close to each other (within about 0.01), and the trees do not come out on top."), " Details:"]));
C.push(BL([B("256 subsets: "), "balanced k-means has the highest average (0.2490), the two trees are next (0.2467 and 0.2463), then Ward (0.2438) and k-means (0.2408). At most levels these gaps are smaller than the spread between seeds."]));
C.push(BL([B("Full corpus: "), "k-means has the highest average (0.2482), the ", B("new tree is second (0.2445)"), ", then Ward (0.2435), balanced k-means (0.2431) and the old tree (0.2407)."]));
C.push(BL([B("Excess over shuffled: "), "k-means is highest at most levels. Part of the raw score of the trees and balanced k-means comes from their more even cluster sizes, which also raises their chance level."]));

C.push(img("fig_baselines_new_metric.png", 520, 356));
C.push(CAP("Figure 1. Top: Professor Chang's metric per level. Bottom: excess over the shuffled-description baseline. Left: 256-paper subsets (mean of 3 seeds). Right: full 5,286 papers."));
C.push(H1("3. Where the new tree still does well"));
C.push(BL([B("New tree vs old tree (full corpus): "), "the new tree has a higher excess at ", B("all 8 levels"), " and a higher metric at 5 of 8 levels, so the a=0.5 change helps under this metric too."]));
C.push(BL([B("Top-1: "), "the new tree is the best of all five methods at ", B("5 of 8 levels"), " on the full corpus (Table 4 in the appendix) and at L5 on the 256 subsets (tied with Ward at L6). Its descriptions point to the right area more often, even when the average cosine is not the highest."]));
C.push(BL([B("The trees' own hierarchical summaries "), "(reference, different description method): the new tree's own summaries score higher than any flat description of any method at L6-L7 on the full corpus (0.2490 and 0.2547 vs best 0.2398 and 0.2482) and at L6 on the 256 subsets (0.2761 vs 0.2621). At finer levels they are lower."]));
C.push(BL([B("Central-paper description "), "(the paper closest to the centre used as the description) gives about 0.21 for every method, so the LLM descriptions add about 0.03 for all methods."]));

C.push(H1("4. Possible next steps (I would value your opinion)"));
C.push(NL([B("Hierarchical descriptions for the baselines too. "), "Ward is already a hierarchy, and k-means can be applied recursively. Their summaries could be built bottom-up in the same way as the tree's. This would test fairly whether the tree's structure gives better descriptions, which is where the tree looked strongest above."]));
C.push(NL([B("Sibling-contrastive summaries. "), "Ask the summarizer what makes a node different from its sibling nodes. This is only possible with a hierarchy and may raise top-1 and excess."]));
C.push(NL([B("Summary-guided reassignment. "), "After the tree is built, move each paper to the node whose summary fits it best, rewrite the summaries, and repeat 2-3 times, so that clusters and descriptions agree more."]));
C.push(P(["Professor, if you think one of these is worth doing, I would start with the first one. I would also use more seeds so that small differences can be tested properly."]));

C.push(H1("5. Code and results"));
C.push(P(["Repository (branch neurips5286_full_alpha0.5): ", new ExternalHyperlink({ link: "https://github.com/waqi786/All_Papers_5286_2025_Neurips/tree/neurips5286_full_alpha0.5",
  children: [new TextRun({ text: "github.com/waqi786/All_Papers_5286_2025_Neurips", style: "Hyperlink" })] })]));
C.push(BL("256 subsets: leafaware_256/baseline_desc_metric.py, results in leafaware_256/analysis/baseline_desc_metric.md (and .json)."));
C.push(BL("Full corpus: neurips5286_full_alpha0.5/full_baseline_desc_metric.py, results in neurips5286_full_alpha0.5/analysis/full_baseline_desc_metric.md (and .json)."));
C.push(BL("All generated cluster descriptions are saved (baseline_desc_cache.json, full_baseline_desc_cache.json) so every number can be checked or reproduced."));

C.push(new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: true, children: [new TextRun("Appendix: results per level")] }));
C.push(levelTable(R.S_LV, R.S_SIR, R.S_SD));
C.push(CAP("Table 2. 256-paper subsets: Professor Chang's metric per level, mean of 3 seeds (standard deviation in brackets). Best per row in green."));
C.push(levelTable(R.F_LV, R.F_SIR, null));
C.push(CAP("Table 3. Full 5,286 papers: Professor Chang's metric per level. Best per row in green."));
C.push(levelTable(R.F_LV, R.F_TOP, null));
C.push(CAP("Table 4. Full 5,286 papers: top-1 (share of clusters whose description is closest to the cluster's majority area). Best per row in green."));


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
