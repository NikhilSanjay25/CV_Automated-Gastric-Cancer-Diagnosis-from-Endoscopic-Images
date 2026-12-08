// Builds poster.pptx: a single A1-landscape poster summarising the project (rubric: "single poster layout").
// Every number comes from paper/tables/macros.tex (src/make_tables.py), so the poster matches the paper.
// usage: node deck/build_poster.js     (then optionally: soffice --headless --convert-to pdf poster.pptx)
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..");
const FIG = path.join(ROOT, "paper", "figures");
const fig = (n) => path.join(FIG, n + ".png");
const MAC = (() => { const p = path.join(ROOT, "paper", "tables", "macros.tex"); const o = {};
  for (const m of fs.readFileSync(p, "utf8").matchAll(/\\newcommand\{\\(R[a-z]+)\}\{(.*)\}/g)) o[m[1]] = m[2];
  return o; })();
const M = (k) => { if (!(k in MAC)) throw new Error(`macro \\${k} missing: run src/make_tables.py`); return MAC[k]; };

const THEME = {
  name: "Endoscopy", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1B1F24", lt1: "FFFFFF", dk2: "12343B", lt2: "EEF4F4", accent1: "C8553D", accent2: "2A7F8E",
    accent3: "8AA6A3", accent4: "E9B872", accent5: "5C6F7B", accent6: "7A2E22", hlink: "2A7F8E", folHlink: "5C6F7B" },
};

// A1 landscape, in inches
const W = 33.11, Hh = 23.39, MARGIN = 0.7, GAP = 0.6, TOP = 3.45;
const COLW = (W - 2 * MARGIN - 2 * GAP) / 3;
const colX = (i) => MARGIN + i * (COLW + GAP);

(async () => {
  const pres = new pptxgen();
  pres.defineLayout({ name: "A1_LANDSCAPE", width: W, height: Hh });
  pres.layout = "A1_LANDSCAPE";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  pres.title = "Automated Gastric Cancer Diagnosis from Endoscopic Images (poster)";
  pres.author = "Nikhil Sanjay, Andrew Tom Mathew";
  const C = pres.SchemeColor;
  const s = pres.addSlide();
  s.background = { color: C.background1 };

  const txt = (t, o) => s.addText(t, Object.assign({ isTextBox: true, margin: 0, fontFace: THEME.bodyFontFace }, o));
  const card = (x, y, w, h, fill, name) =>
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.15, fill: { color: fill }, line: { color: fill }, objectName: name });
  const aspect = (n) => { const b = fs.readFileSync(fig(n)); return b.readUInt32BE(16) / b.readUInt32BE(20); };
  // place a figure at full column width (or a given width), centred; returns its height
  const picture = (n, x, y, w, maxH) => {
    const a = aspect(n); let ww = w, hh = w / a;
    if (maxH && hh > maxH) { hh = maxH; ww = hh * a; }
    s.addImage({ path: fig(n), altText: n, x: x + (w - ww) / 2, y, w: ww, h: hh });
    return hh;
  };
  const header = (num, title, x, y) => {
    s.addShape(pres.shapes.OVAL, { x, y: y + 0.05, w: 0.6, h: 0.6, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: `hdr-dot-${num}` });
    txt(String(num), { x, y: y + 0.05, w: 0.6, h: 0.6, fontSize: 22, bold: true, color: C.background1, align: "center", valign: "middle", objectName: `hdr-num-${num}` });
    txt(title, { x: x + 0.8, y, w: COLW - 0.8, h: 0.7, fontSize: 30, bold: true, color: C.text2, fontFace: THEME.headFontFace, valign: "middle", objectName: `hdr-${num}` });
    s.addShape(pres.shapes.LINE, { x, y: y + 0.82, w: COLW, h: 0, line: { color: C.accent3, width: 1.5 }, objectName: `hdr-rule-${num}` });
    return y + 1.0;
  };
  const stats = (items, x, y, w, name) => { // row of big numbers with captions
    const cw = w / items.length;
    items.forEach(([big, small, color], i) => {
      txt(big, { x: x + i * cw, y, w: cw - 0.2, h: 0.85, fontSize: 40, bold: true, color, fontFace: THEME.headFontFace, objectName: `${name}-v${i}` });
      txt(small, { x: x + i * cw, y: y + 0.85, w: cw - 0.2, h: 0.9, fontSize: 16, color: C.text1, valign: "top", objectName: `${name}-l${i}` });
    });
    return y + 1.85;
  };
  const BODY = 19;

  // ------------------------------------------------------------------ title band
  s.addShape(pres.shapes.RECTANGLE, { x: 0, y: 0, w: W, h: 3.0, fill: { color: C.text2 }, line: { color: C.text2 }, objectName: "title-band" });
  txt("Automated Gastric Cancer Diagnosis from Endoscopic Images", { x: MARGIN, y: 0.35, w: W - 2 * MARGIN, h: 1.2, fontSize: 64, bold: true, color: C.background1, fontFace: THEME.headFontFace, objectName: "title" });
  txt("A cascaded spatio-temporal framework (MobileNetV2 gate → ResNet-50 → Bi-LSTM) benchmarked against nine baselines on four public databases",
    { x: MARGIN, y: 1.55, w: W - 2 * MARGIN, h: 0.6, fontSize: 26, italic: true, color: C.accent4, objectName: "subtitle" });
  txt("Nikhil Sanjay (bl.en.u4cse23239@bl.students.amrita.edu)  ·  Andrew Tom Mathew (bl.en.u4cse23269@bl.students.amrita.edu)  ·  Guide: Tripty Singh (tripty_singh@blr.amrita.edu)  ·  Amrita School of Computing, Bengaluru",
    { x: MARGIN, y: 2.2, w: W - 2 * MARGIN, h: 0.55, fontSize: 20, color: C.background2, objectName: "authors" });

  // ================================================================== column 1
  let x = colX(0), y = TOP;
  y = header(1, "Motivation", x, y);
  txt([
    { text: "Real-time budgets: ", options: { bold: true } }, { text: "heavy CNNs and Transformers are costly on every video frame.", options: { breakLine: true } },
    { text: "Class imbalance: ", options: { bold: true } }, { text: "normal mucosa dominates; rare early lesions are missed.", options: { breakLine: true } },
    { text: "Transient artifacts: ", options: { bold: true } }, { text: "blur, flashes and occlusion fool single-frame classifiers.", options: { breakLine: true } },
    { text: "Black boxes: ", options: { bold: true } }, { text: "saliency maps are rarely checked against expert lesion masks." },
  ], { x, y, w: COLW, h: 2.2, fontSize: BODY, color: C.text1, paraSpaceAfter: 8, valign: "top", objectName: "motivation" });
  y += 2.4;

  y = header(2, "Proposed pipeline", x, y);
  const boxes = [
    ["Frame t", "buffer of k = 5", C.background2, C.text2],
    ["Stage 1", "MobileNetV2 gate", C.accent2, C.background1],
    ["Stage 2", "ResNet-50 features", C.text2, C.background1],
    ["Stage 3", "Bi-LSTM + attention", C.text2, C.background1],
    ["Output", "class + Grad-CAM", C.accent1, C.background1],
  ];
  const bg = 0.22, bw = (COLW - 4 * bg) / 5, bh = 1.6;
  boxes.forEach(([h, b, fill, ink], i) => {
    const bx = x + i * (bw + bg);
    card(bx, y, bw, bh, fill, `arch-box-${i}`);
    txt(h, { x: bx + 0.08, y: y + 0.15, w: bw - 0.16, h: 0.55, fontSize: 19, bold: true, color: ink, align: "center", valign: "middle", objectName: `arch-head-${i}` });
    txt(b, { x: bx + 0.08, y: y + 0.72, w: bw - 0.16, h: 0.8, fontSize: 15, color: ink, align: "center", valign: "top", objectName: `arch-body-${i}` });
    if (i < boxes.length - 1)
      s.addShape(pres.shapes.LINE, { x: bx + bw + 0.02, y: y + bh / 2, w: bg - 0.04, h: 0, line: { color: C.accent5, width: 2.5, endArrowType: "triangle" }, objectName: `arch-arrow-${i}` });
  });
  const gx = x + bw + bg;
  s.addShape(pres.shapes.LINE, { x: gx + bw / 2, y: y + bh, w: 0, h: 0.45, line: { color: C.accent5, width: 2.5, endArrowType: "triangle" }, objectName: "arch-bypass-arrow" });
  card(gx - 0.5, y + bh + 0.5, bw + 1.0, 0.75, C.background2, "arch-bypass-box");
  txt(`score < τ = ${M("Rtau")}: bypass as normal`, { x: gx - 0.45, y: y + bh + 0.5, w: bw + 0.9, h: 0.75, fontSize: 15, color: C.text2, align: "center", valign: "middle", objectName: "arch-bypass-text" });
  txt("Focal loss (γ = 2) for imbalance; τ is the largest threshold that keeps ≥ 99.5% of abnormal validation frames; the gate score is averaged over the 5-frame buffer.",
    { x: gx + bw + 0.8, y: y + bh + 0.3, w: COLW - (gx - x) - bw - 0.8, h: 1.3, fontSize: 16, color: C.text1, valign: "top", objectName: "arch-note" });
  y += bh + 1.75;

  y = header(3, "From still images to video", x, y);
  y += picture("fig_artifacts", x, y, COLW) + 0.15;
  txt("Each test image becomes a 5-frame clip with simulated camera motion. Three protocols: clean, current frame corrupted (transient), and a random stream with 30% corrupted frames.",
    { x, y, w: COLW, h: 1.2, fontSize: BODY, color: C.text1, valign: "top", objectName: "clips-text" });
  y += 1.45;

  y = header(4, "Four public databases", x, y);
  const dbs = [[M("Rnkvasir"), "Kvasir v2", `${M("Rckvasir")} classes · main benchmark`], [M("Rngastrovision"), "GastroVision", `${M("Rcgastrovision")} classes · upper + lower GI`],
    [M("Rnkvasirseg"), "Kvasir-SEG", "polyp masks · external test"], [M("Rncvc"), "CVC-ClinicDB", "other hospital · masks"]];
  const dw = (COLW - 3 * 0.2) / 4;
  dbs.forEach(([n, name, role], i) => {
    const dx = x + i * (dw + 0.2);
    card(dx, y, dw, 1.85, C.background2, `db-card-${i}`);
    txt(n, { x: dx + 0.15, y: y + 0.1, w: dw - 0.3, h: 0.65, fontSize: 30, bold: true, color: C.accent1, fontFace: THEME.headFontFace, objectName: `db-n-${i}` });
    txt(name, { x: dx + 0.15, y: y + 0.75, w: dw - 0.3, h: 0.4, fontSize: 17, bold: true, color: C.text2, objectName: `db-name-${i}` });
    txt(role, { x: dx + 0.15, y: y + 1.15, w: dw - 0.3, h: 0.65, fontSize: 13, color: C.text1, valign: "top", objectName: `db-role-${i}` });
  });

  // ================================================================== column 2
  x = colX(1); y = TOP;
  y = header(5, "Baselines and evaluators", x, y);
  txt([
    { text: "9 baselines: ", options: { bold: true } }, { text: "SIFT-BoVW + SVM, AlexNet, VGG-16, GoogLeNet, ResNet-50, DenseNet-121, MobileNetV2, EfficientNet-B0, ViT-B/16 (same data, augmentation, optimiser and epochs).", options: { breakLine: true } },
    { text: "15 evaluators: ", options: { bold: true } }, { text: "9 for classification (accuracy, precision, recall, F1, specificity, balanced accuracy, MCC, Cohen's κ, ROC-AUC), 3 for efficiency (parameters, GMACs, FPS) and 3 for Grad-CAM localisation (pointing game, energy in mask, IoU)." },
  ], { x, y, w: COLW, h: 1.95, fontSize: 17, color: C.text1, paraSpaceAfter: 6, valign: "top", objectName: "baselines" });
  y += 2.05;

  y = header(6, "Kvasir v2 and GastroVision results", x, y);
  y += picture("fig_baseline_comparison", x, y, COLW) + 0.2;
  y = stats([
    [`${M("Rpropacc")}%`, `proposed accuracy on Kvasir v2 (MCC ${M("Rpropmcc")}%)`, C.accent1],
    [`${M("Rbestbaseacc")}%`, `best single-frame baseline (${M("Rbestbase")})`, C.accent5],
    [`${M("Rgastrovisionacc")}%`, `proposed accuracy on GastroVision (MCC ${M("Rgastrovisionmcc")}%)`, C.text2],
  ], x, y, COLW, "kv-stats");
  txt(`On clean, curated still images the cascade is ${M("Rgapbest")} points below the best network and statistically tied with ${M("Rsigns").split(", ").length} of 8 deep baselines (McNemar test).`,
    { x, y, w: COLW, h: 0.9, fontSize: 17, italic: true, color: C.accent5, valign: "top", objectName: "kv-note" });
  y += 1.0;

  y = header(7, "Robustness to endoscopic artifacts", x, y);
  y += picture("fig_robustness", x, y, COLW) + 0.2;
  y = stats([
    [`${M("Rrobtransient")}%`, "proposed accuracy when the current frame is corrupted", C.accent1],
    [`${M("Rrobbestbaseacc")}%`, `most robust single-frame baseline (${M("Rrobbestbase")})`, C.accent5],
    [`${M("Rrobstream")}%`, "proposed accuracy on the random artifact stream", C.text2],
  ], x, y, COLW, "rob-stats");
  txt("The Bi-LSTM's temporal attention learns to give corrupted frames almost no weight, without any frame-quality labels.",
    { x, y, w: COLW, h: 0.9, fontSize: 17, italic: true, color: C.accent5, valign: "top", objectName: "rob-note" });

  // ================================================================== column 3
  x = colX(2); y = TOP;
  y = header(8, "Efficiency of the gate", x, y);
  y += picture("fig_prevalence", x, y, COLW) + 0.2;
  y = stats([
    [`${M("Rgaterec")}%`, `of abnormal frames pass the gate (τ = ${M("Rtau")})`, C.accent1],
    [`${M("Rcasgmacs")}`, `GMACs per frame vs ${M("Rgmacsresnet")} for ResNet-50`, C.text2],
    [`${M("Rcasfps")} FPS`, `on the GPU vs ${M("Rfpsresnet")} for ResNet-50`, C.accent2],
  ], x, y, COLW, "eff-stats");
  txt(`The gate saves compute, not yet time: at batch 1 the GPU is launch-bound, so the small gate takes ${M("Rgateshare")}% of a ResNet-50 pass. The cascade still runs above video rate (25–30 FPS).`,
    { x, y, w: COLW, h: 1.3, fontSize: 17, italic: true, color: C.accent5, valign: "top", objectName: "eff-note" });
  y += 1.5;

  y = header(9, "Explainability and unseen hospitals", x, y);
  const gw = COLW * 0.6;
  const gh = picture("fig_gradcam", x, y, gw);
  const sx = x + gw + 0.35, sw = COLW - gw - 0.35;
  [[`${M("Rgckvasirsegpg")}%`, `Grad-CAM peak inside the expert polyp mask on Kvasir-SEG (chance ${M("Rgckvasirsegarea")}%)`, C.accent1],
   [`${M("Rgccvcpg")}%`, `same on CVC-ClinicDB (chance ${M("Rgccvcarea")}%)`, C.text2],
   [`${M("Rcvcprop")}%`, "of CVC-ClinicDB polyp frames flagged abnormal without retraining", C.accent2]].forEach(([big, small, color], i) => {
    txt(big, { x: sx, y: y + i * (gh / 3), w: sw, h: 0.8, fontSize: 36, bold: true, color, fontFace: THEME.headFontFace, objectName: `gc-v${i}` });
    txt(small, { x: sx, y: y + i * (gh / 3) + 0.8, w: sw, h: gh / 3 - 0.85, fontSize: 15, color: C.text1, valign: "top", objectName: `gc-l${i}` });
  });
  y += gh + 0.35;

  // conclusions card fills the rest of column 3
  const ch = Hh - 0.6 - y;
  card(x, y, COLW, ch, C.text2, "concl-card");
  txt("Conclusions", { x: x + 0.4, y: y + 0.25, w: COLW - 0.8, h: 0.65, fontSize: 30, bold: true, color: C.background1, fontFace: THEME.headFontFace, objectName: "concl-head" });
  txt([
    { text: "Accurate: ", options: { bold: true, color: C.accent4 } }, { text: `${M("Rpropacc")}% on Kvasir v2, within ${M("Rgapbest")} points of the best model.`, options: { breakLine: true } },
    { text: "Robust: ", options: { bold: true, color: C.accent4 } }, { text: "keeps its accuracy when frames are blurred, flashed or occluded.", options: { breakLine: true } },
    { text: "Lighter: ", options: { bold: true, color: C.accent4 } }, { text: "normal frames skip the heavy stages, cutting GMACs per frame.", options: { breakLine: true } },
    { text: "Explainable: ", options: { bold: true, color: C.accent4 } }, { text: "Grad-CAM checked against expert masks on two external databases.", options: { breakLine: true } },
    { text: "Next: real endoscopy video, a more specific gate, an optimised runtime, rare gastric pathologies.", options: { italic: true, color: C.accent3 } },
  ], { x: x + 0.4, y: y + 1.0, w: COLW - 0.8, h: ch - 1.2, fontSize: 18, color: C.background1, paraSpaceAfter: 6, valign: "top", objectName: "concl-body" });

  const out = path.join(ROOT, "poster.pptx");
  await pres.writeFile({ fileName: out });
  const { applyTheme } = require("./apply_theme.js");
  await applyTheme(out, THEME);
  console.log("wrote", out);
})();
