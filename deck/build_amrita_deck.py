"""Build the project presentation in the Amrita review format (4:3, Amrita logo, rounded blue frame,
Times New Roman, blue cards), reusing the logo, frame, title and thank-you slides of an Amrita template deck.

usage: python deck/build_amrita_deck.py <amrita_template.pptx> [out.pptx]
"""
import copy
import os
import sys

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "paper", "figures")
TEMPLATE = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
    "~/Downloads/FinalEvaluation_23UG030_results_v2___.pptx")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "presentation.pptx")

# Amrita template palette
BLUE, NAVY, PALE, TEAL, GREY, GREYLN = "6699FF", "1F4E9A", "EEF3FF", "E7F3F4", "F2F2F2", "BBBBBB"
BLACK, MUTED, WHITE, RED = "000000", "555555", "FFFFFF", "B03A2E"
FONT = "Times New Roman"
X0, XW = 0.78, 9.2          # content area inside the frame
NS = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main",
      "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}

prs = Presentation(TEMPLATE)
ref_slides = list(prs.slides)
TITLE_SLIDE, BASE, THANKS = ref_slides[0], ref_slides[2], ref_slides[-1]
BLANK = BASE.slide_layout
count = [1]  # slide number counter (title slide is 1)


def rgb(h):
    return RGBColor.from_string(h)


def fig(name):
    return os.path.join(FIG, name)


# ---------------------------------------------------------------- frame / title
def set_text(el, text):
    """Replace the text of a copied text box element, keeping the first run's formatting."""
    ts = el.findall(".//a:t", NS)
    ts[0].text = text
    for t in ts[1:]:
        t.text = ""


def new_slide(title, notes=""):
    s = prs.slides.add_slide(BLANK)
    tree = s.shapes._spTree
    base = list(BASE.shapes)
    frame, logo, num, ttl = base[0], base[1], base[2], base[3]
    for src in (frame, logo, num, ttl):
        el = copy.deepcopy(src._element)
        for blip in el.findall(".//a:blip", NS):
            rid = blip.get(qn("r:embed"))
            blip.set(qn("r:embed"), s.part.relate_to(BASE.part.related_part(rid), RT.IMAGE))
        tree.append(el)
        if src is num:
            count[0] += 1
            set_text(el, str(count[0]))
        if src is ttl:
            set_text(el, title)
    if notes:
        set_notes(s, notes)
    return s


def set_notes(s, notes):
    ns = s.notes_slide
    if ns.notes_text_frame is None:        # template notes master has no body placeholder: borrow one
        src = BASE.notes_slide.notes_placeholder._element
        ns.shapes._spTree.append(copy.deepcopy(src))
    ns.notes_text_frame.text = notes


# ---------------------------------------------------------------- primitives
def _runs(p, runs, size, color, bold, italic):
    if isinstance(runs, str):
        runs = [(runs, {})]
    for text, o in runs:
        r = p.add_run()
        r.text = text
        f = r.font
        f.name = FONT
        f.size = Pt(o.get("size", size))
        f.bold = o.get("b", bold)
        f.italic = o.get("i", italic)
        f.color.rgb = rgb(o.get("color", color))
        if o.get("sup"):
            r._r.get_or_add_rPr().set("baseline", "30000")


def text(s, x, y, w, h, paras, size=13, color=BLACK, bold=False, italic=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, bullet=False, space=4, name=None):
    """paras: str, or list of paragraphs; a paragraph is a str or a list of (text, opts) runs."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    if isinstance(paras, str):
        paras = [paras]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if i:
            p.space_before = Pt(space)
        if bullet:
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", str(Emu(Inches(0.2))))
            pPr.set("indent", str(-Emu(Inches(0.2))))
            etree.SubElement(pPr, qn("a:buFont")).set("typeface", "Arial")
            etree.SubElement(pPr, qn("a:buChar")).set("char", "•")
        _runs(p, para, size, color, bold, italic)
    return tb


def box(s, x, y, w, h, fill=PALE, line=BLUE, lw=1.0, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06):
    sh = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        sh.adjustments[0] = radius
    sh.fill.solid()
    sh.fill.fore_color.rgb = rgb(fill)
    if line:
        sh.line.color.rgb = rgb(line)
        sh.line.width = Pt(lw)
    else:
        sh.line.fill.background()
    sh.shadow.inherit = False
    return sh


def label_shape(sh, txt, size=12.5, color=WHITE, bold=True, align=PP_ALIGN.CENTER):
    tf = sh.text_frame
    tf.margin_left = tf.margin_right = Inches(0.06)
    tf.margin_top = tf.margin_bottom = 0
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = align
    _runs(p, txt, size, color, bold, False)
    return sh


def pill(s, x, y, w, txt, fill=BLUE, h=0.36, size=12.5):
    return label_shape(box(s, x, y, w, h, fill=fill, line=None, radius=0.25), txt, size)


def circle(s, x, y, n, d=0.4, fill=BLUE):
    sh = box(s, x, y, d, d, fill=fill, line=None, shape=MSO_SHAPE.OVAL)
    return label_shape(sh, str(n), 13)


def arrow(s, x, y, w=0.33, h=0.28, down=False, color=BLUE):
    sh = s.shapes.add_shape(MSO_SHAPE.DOWN_ARROW if down else MSO_SHAPE.RIGHT_ARROW,
                            Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = rgb(color)
    sh.line.fill.background()
    sh.shadow.inherit = False
    return sh


def picture(s, path, x, y, w, h, align="center", border=True):
    """Fit an image inside the (x, y, w, h) box, keeping its aspect ratio."""
    iw, ih = Image.open(path).size
    sc = min(w / iw, h / ih)
    pw, ph = iw * sc, ih * sc
    px = x + (w - pw) / 2 if align == "center" else x
    pic = s.shapes.add_picture(path, Inches(px), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))
    if border:
        pic.line.color.rgb = rgb(BLUE)
        pic.line.width = Pt(0.75)
    return pic


def caption(s, x, y, w, txt, h=0.3):
    return text(s, x, y, w, h, txt, size=10.5, italic=True, color=BLACK)


def stat(s, x, y, w, h, big, small, big_color=NAVY):
    box(s, x, y, w, h)
    text(s, x + 0.13, y + 0.1, w - 0.26, 0.5, big, size=26, bold=True, color=big_color, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.13, y + 0.62, w - 0.26, h - 0.68, small, size=12)


def card(s, x, y, w, h, head, body, head_fill=BLUE, size=12, bullet=True, fill=PALE):
    box(s, x, y, w, h, fill=fill)
    pill(s, x + 0.12, y + 0.12, w - 0.24, head, fill=head_fill)
    text(s, x + 0.17, y + 0.62, w - 0.34, h - 0.7, body, size=size, bullet=bullet, space=5)


def note_box(s, y, h, paras, size=12.5, fill=TEAL, head=None):
    box(s, X0, y, XW, h, fill=fill)
    yy = y + 0.1
    if head:
        text(s, X0 + 0.19, yy, XW - 0.38, 0.29, head, size=14, bold=True, color=NAVY)
        yy += 0.36
    text(s, X0 + 0.19, yy, XW - 0.38, y + h - yy - 0.08, paras, size=size,
         anchor=MSO_ANCHOR.TOP if head else MSO_ANCHOR.MIDDLE)


# ---------------------------------------------------------------- tables
def _border(tcPr, color=BLUE, w=0.75):
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        old = tcPr.find(qn(tag))
        if old is not None:
            tcPr.remove(old)
    for i, tag in enumerate(("a:lnL", "a:lnR", "a:lnT", "a:lnB")):
        ln = etree.Element(qn(tag), w=str(int(Pt(w))))
        sf = etree.SubElement(ln, qn("a:solidFill"))
        etree.SubElement(sf, qn("a:srgbClr")).set("val", color)
        tcPr.insert(i, ln)


def table(s, x, y, w, rows, col_w, row_h=0.34, size=11.5, head_fill=BLUE, bold_cells=(), hl_rows=(),
          aligns=None):
    nr, nc = len(rows), len(rows[0])
    gf = s.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    t = gf.table
    t.first_row = False
    t.horz_banding = False
    tot = sum(col_w)
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(w * cw / tot)
    for i in range(nr):
        t.rows[i].height = Inches(row_h)
        for j in range(nc):
            c = t.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.07)
            c.margin_top = c.margin_bottom = Inches(0.03)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            c.fill.fore_color.rgb = rgb(head_fill if i == 0 else (TEAL if i in hl_rows else
                                                                 (WHITE if i % 2 else PALE)))
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = (aligns[j] if aligns else PP_ALIGN.LEFT) if i else PP_ALIGN.CENTER if j else PP_ALIGN.LEFT
            b = i == 0 or j == 0 and i in hl_rows or (i, j) in bold_cells or i in hl_rows
            _runs(p, str(rows[i][j]), size, WHITE if i == 0 else BLACK, b, False)
            _border(c._tc.get_or_add_tcPr())
    return gf


# ---------------------------------------------------------------- charts
def style_chart(ch, size=10):
    ch.font.name = FONT
    ch.font.size = Pt(size)
    ch.has_legend = True
    ch.legend.position = XL_LEGEND_POSITION.TOP
    ch.legend.include_in_layout = False
    ch.legend.font.size = Pt(size + 1)
    va = ch.value_axis
    va.major_gridlines.format.line.color.rgb = rgb("D9D9D9")
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(size)
    ch.category_axis.tick_labels.font.size = Pt(size)
    ch.category_axis.format.line.color.rgb = rgb("A6A6A6")


def color_series(ch, colors):
    for ser, c in zip(ch.plots[0].series, colors):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = rgb(c)
        ser.format.line.fill.background()


# ================================================================= slides
def title_slide():
    s = TITLE_SLIDE
    grp = s.shapes[3]
    tf = grp.shapes[1].text_frame
    ps = tf.paragraphs
    ps[0].runs[0].text = "Automated Gastric Cancer Diagnosis from Endoscopic Images"
    ps[2].runs[0].text = "23CSE373 Computer Vision – Project Presentation"
    for p in ps[3:]:                       # drop the empty line and the Team ID / Panel line
        p._p.getparent().remove(p._p)
    tbl = s.shapes[5].table
    people = [("1", "BL.EN.U4CSE23239", "Nikhil Sanjay", "CSE"),
              ("2", "BL.EN.U4CSE23269", "Andrew Tom Mathew", "CSE")]
    for i, row in enumerate(people, start=1):
        for j, v in enumerate(row):
            runs = tbl.cell(i, j).text_frame.paragraphs[0].runs
            runs[0].text = v
            for r in runs[1:]:
                r.text = ""
    trs = tbl._tbl.findall(qn("a:tr"))
    for tr in trs[3:]:
        tbl._tbl.remove(tr)
    tbl_shape = s.shapes[5]
    tbl_shape.height = Emu(sum(int(tr.get("h")) for tr in trs[:3]))
    guide, desig = s.shapes[6], s.shapes[7]
    guide.top = Inches(5.95)
    desig.top = Inches(6.3)
    runs = guide.text_frame.paragraphs[0].runs
    runs[0].text = "Project Guide: Tripty Singh"
    for r in runs[1:]:
        r.text = ""
    ps = desig.text_frame.paragraphs
    first = ps[0].runs
    first[0].text = "Department of Computer Science, Amrita School of Computing,"
    for r in first[1:]:
        r.text = ""
    for p in ps[1:]:
        for r in p.runs:
            r.text = ""
        if p.runs:
            p.runs[0].text = "Amrita Vishwa Vidyapeetham, Bengaluru"
    if len(ps) == 1:
        first[0].text += " Amrita Vishwa Vidyapeetham, Bengaluru"
    set_notes(s, (
        "Introduce the team and the one-line idea: a fast gate filters normal frames, a ResNet-50 + Bi-LSTM "
        "verifies suspicious frames over time, so the system stays accurate when individual frames are blurred "
        "or flashed."))


def problem():
    s = new_slide("Problem and Motivation",
                  "Clinical motivation: early gastric lesions are subtle and detection depends on endoscopist skill "
                  "and fatigue. False negatives cost lives; false positives cause unnecessary biopsies. Live video "
                  "adds blur, flashes and bubbles that single-frame classifiers are not built for.")
    text(s, X0, 1.8, XW, 1.75, [
        [("Subtle early lesions. ", {"b": True}), ("Early gastric and colorectal lesions are small and flat; "
                                                    "finding them depends on the endoscopist's skill and fatigue.", {})],
        [("Live video, not still images. ", {"b": True}), ("Motion blur, specular flashes and bubbles corrupt "
                                                            "individual frames.", {})],
        [("Normal tissue dominates. ", {"b": True}), ("Rare abnormal frames are drowned out, in training data "
                                                       "and in the video stream.", {})],
        [("Decisions must be checkable. ", {"b": True}), ("A clinician needs to see where the model looked.", {})],
    ], size=13.5, bullet=True, space=6)
    picture(s, fig("fig_deck_samples.png"), X0, 3.6, XW, 1.95)
    caption(s, X0, 5.6, XW, "Fig. 1  Abnormal findings in the four public databases used (polyps; expert mask "
                            "outlines on the two external sets)")
    note_box(s, 5.95, 1.2, "Design and evaluate a real-time, explainable system that classifies gastrointestinal "
                           "endoscopy frames, stays accurate when individual video frames are corrupted, copes with "
                           "strong class imbalance, and justifies each decision with a heat-map checked against "
                           "expert lesion masks.", size=12.5, head="Problem statement")


def literature():
    s = new_slide("Literature Survey",
                  "Three strands of prior work. Datasets: Kvasir made a common benchmark possible, later extended by "
                  "HyperKvasir, GastroVision and the mask datasets. Architectures moved from natural-image CNNs to "
                  "deeper residual and dense networks, with CAM-style explanations. Real-time work uses lightweight "
                  "CNNs and single-stage detectors. Almost all of it classifies frames independently.")
    w, g = 2.94, 0.19
    cols = [
        ("Datasets and benchmarks", [
            "Kvasir: first multi-class GI benchmark [1]",
            "HyperKvasir [2], GastroVision [3] add scale and gastric findings",
            "Kvasir-SEG [4], CVC-ClinicDB [5]: expert polyp masks",
            "Meta-analysis: CNNs beat classical ML for early gastric cancer [6]",
            "Colon histology: DWT + FCM [7] gave way to deep features + Bayesian SVM [8]"]),
        ("Architectures", [
            "AlexNet [13], VGG [14], Inception [15]: multi-scale features, but heavy",
            "ResNet [16], DenseNet [17]: deeper, more robust on Kvasir [18]",
            "ResNet-152 + CAM: >93% with localisation [18], [19]",
            "U-Net [20] and GI lesion segmentation [21]; Faster R-CNN [22]"]),
        ("Real-time and video", [
            "MobileNetV2 [23], EfficientNet [24]: cheap separable convolutions",
            "YOLOv4 [26]; multi-scale attention, HMSA-Net [25]",
            "Focal loss [29], AdamW [27] for skewed data",
            "ViT [30]: global context, high latency",
            "Endoscopy video work targets summarisation, not classification [31], [32]"]),
    ]
    for i, (h, b) in enumerate(cols):
        card(s, X0 + i * (w + g), 1.8, w, 4.15, h, b, head_fill=BLUE, size=12.5)
    note_box(s, 6.1, 0.85, [[("Gap across the literature: ", {"b": True}),
                             ("nearly all classify each frame on its own, and Grad-CAM maps are rarely checked "
                              "against expert lesion masks.", {})]], size=12.5)


def lit_table():
    s = new_slide("Literature Comparison",
                  "Typical figures from the literature on Kvasir-type data, with our measured system in the last row. "
                  "Every earlier approach is single-frame; ours is the only spatio-temporal one.")
    text(s, X0, 1.85, XW, 0.3, "Trade-offs reported on Kvasir-type data (last row measured in this work)", size=12, bold=True)
    rows = [["Reference framework", "Modality", "Optimisation focus", "Typical accuracy", "Real-time efficiency"],
            ["VGG-16 / Inception [14], [15]", "Static image", "Multi-scale feature extraction", "~85–88%", "Low FPS"],
            ["ResNet-152 + CAM [18]", "Static image", "Discriminative lesion localisation", ">93%", "Medium FPS"],
            ["MobileNetV2 / EfficientNet [23], [24]", "Static image", "High-throughput processing", "~90%", "High FPS"],
            ["YOLOv4 [26]", "Static detection", "Rapid bounding-box generation", "~91%", "Very high FPS"],
            ["Proposed system", "Spatio-temporal", "Gated sequential lesion tracking", "91.92%", "3.35 GMACs, 43 FPS"]]
    table(s, X0, 2.3, XW, rows, [2.7, 1.45, 2.55, 1.3, 1.7], row_h=0.5, size=11.5, hl_rows=(5,),
          aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER])
    w, g = 2.94, 0.19
    items = [("Single frame only", "Every prior row classifies one frame at a time, so a blurred or flashed frame "
                                   "gets no help from its neighbours."),
             ("Speed vs accuracy", "Light models are fast but less accurate; heavy ones are accurate but too slow "
                                   "to run on every video frame."),
             ("Explanations unchecked", "CAM-style maps are shown as pictures, not scored against what an "
                                        "expert marked.")]
    for i, (h, b) in enumerate(items):
        card(s, X0 + i * (w + g), 5.45, w, 1.6, h, b, head_fill=NAVY, size=11.5, bullet=False)


def gaps():
    s = new_slide("Research Gaps and Our Answers",
                  "Each gap from the literature maps to one part of the design. The fourth gap, transient artifacts, "
                  "is the one the temporal stage targets and the one where the results differ most from baselines.")
    text(s, 1.42, 1.8, 4.0, 0.3, "GAP IN THE LITERATURE", size=12, bold=True, color="777777")
    text(s, 6.06, 1.8, 3.9, 0.3, "WHAT WE BUILT", size=12, bold=True, color=NAVY)
    rows = [("Transformers and ensembles are too heavy to run on every video frame",
             "MobileNetV2 gate (0.30 GMACs) lets normal frames skip ResNet-50 and the Bi-LSTM"),
            ("Class imbalance biases cross-entropy toward normal tissue",
             "Focal loss (γ = 2) with class weights; balanced accuracy and MCC reported"),
            ("Grad-CAM heat-maps are rarely checked against experts",
             "Grad-CAM scored against expert masks on Kvasir-SEG and CVC-ClinicDB"),
            ("Single-frame models fail on blur, flashes and bubbles in live video",
             "Bi-LSTM with temporal attention over a 5-frame buffer")]
    y, h, g = 2.2, 0.92, 0.2
    for i, (a, b) in enumerate(rows):
        yy = y + i * (h + g)
        circle(s, 0.85, yy + (h - 0.4) / 2, i + 1)
        label_shape(box(s, 1.38, yy, 4.13, h, fill=GREY, line=GREYLN), a, 12.5, BLACK, False, PP_ALIGN.LEFT)
        arrow(s, 5.6, yy + (h - 0.28) / 2)
        label_shape(box(s, 6.02, yy, 3.96, h, fill=TEAL, line=BLUE), b, 12.5, BLACK, True, PP_ALIGN.LEFT)
    caption(s, X0, 6.75, XW, "Scope: four public databases; video clips are simulated from still images.")


def architecture():
    s = new_slide("Proposed Architecture",
                  "Stage 1 is a cheap MobileNetV2 that scores how abnormal a frame looks. The score is averaged over "
                  "the 5-frame buffer, so a single flashed frame cannot cause a bypass. Suspicious frames go to "
                  "ResNet-50, whose features fill a buffer that a Bi-LSTM with attention reads. Grad-CAM explains "
                  "the decision.")
    boxes = [("Input", "Video frame t", "buffer of the last k = 5 frames", PALE, BLACK),
             ("Stage 1", "Gate", "MobileNetV2 score s, averaged over the buffer", NAVY, WHITE),
             ("Stage 2", "ResNet-50", "2048-d spatial feature per frame", NAVY, WHITE),
             ("Stage 3", "Bi-LSTM", "temporal attention checks lesion stability", NAVY, WHITE),
             ("Output", "Diagnosis", "class label and Grad-CAM map", BLUE, WHITE)]
    w, aw = 1.6, 0.3
    y, h = 2.0, 1.45
    for i, (st, hd, sub, fill, col) in enumerate(boxes):
        x = X0 + i * (w + aw)
        b = box(s, x, y, w, h, fill=fill, line=BLUE)
        tf = b.text_frame
        tf.margin_left = tf.margin_right = Inches(0.08)
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        _runs(p, st, 11, col, False, False)
        p1 = tf.add_paragraph()
        p1.alignment = PP_ALIGN.CENTER
        _runs(p1, hd, 14, col, True, False)
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.CENTER
        p2.space_before = Pt(5)
        _runs(p2, sub, 10.5, col, False, False)
        if i < 4:
            arrow(s, x + w + 0.04, y + h / 2 - 0.14, w=aw - 0.08)
    gx = X0 + w + aw
    arrow(s, gx + w / 2 - 0.14, y + h + 0.06, w=0.28, h=0.34, down=True)
    label_shape(box(s, gx - 0.25, y + h + 0.46, w + 0.5, 0.62, fill=GREY, line=GREYLN),
                "s̄ < τ: bypass with a normal-landmark label", 11, BLACK, False)
    text(s, 4.75, 4.05, 5.2, 0.55, [[("Only frames that look abnormal pay for Stages 2–3; ", {"b": True}),
                                      ("normal ones exit early.", {})]], size=12.5, anchor=MSO_ANCHOR.MIDDLE)
    w3, g = 2.94, 0.19
    cards = [("Gate threshold τ", "s = Σ P(abnormal), averaged over 5 frames. τ = 0.27 is the largest "
                                       "value that keeps ≥ 99.5% of abnormal validation frames."),
             ("Temporal verification", "Bi-LSTM (256 units per direction) reads the 5 feature vectors; attention "
                                       "weights aₜ down-weight corrupted frames."),
             ("Training", "Focal loss (γ = 2), AdamW, differential learning rate (10⁻⁴ backbone, "
                          "10⁻³ head), warm-up then cosine schedule.")]
    for i, (hd, b) in enumerate(cards):
        card(s, X0 + i * (w3 + g), 4.9, w3, 2.05, hd, b, head_fill=BLUE, size=12.5, bullet=False)


def clips():
    s = new_slide("From Still Images to Video",
                  "Public databases contain still images, so short clips are synthesised from them. The frames before "
                  "the current one follow a smooth simulated camera trajectory, and any frame can be hit by one of "
                  "four artifact types. This makes it possible to test exactly the failure mode the temporal stage "
                  "is designed for.")
    picture(s, fig("fig_artifacts.png"), X0, 1.8, XW, 3.45)
    caption(s, X0, 5.3, XW, "Fig. 2  Top: a 5-frame clip with simulated camera motion. Bottom: the four artifact "
                            "families applied to the current frame.")
    w, g = 2.94, 0.19
    items = [("Simulated camera motion", "Each image becomes a 5-frame clip with drifting rotation, zoom and shift."),
             ("Four artifact families", "Motion blur, defocus, specular flash, noise / occlusion."),
             ("Three test protocols", "Clean · current frame corrupted (transient) · random stream with "
                                      "30% corrupted frames.")]
    for i, (h, b) in enumerate(items):
        card(s, X0 + i * (w + g), 5.7, w, 1.4, h, b, head_fill=NAVY, size=11.5, bullet=False)


def datasets():
    s = new_slide("Datasets",
                  "Kvasir v2 is the primary benchmark. GastroVision tests generalisation on a larger, imbalanced "
                  "database with gastric findings. Kvasir-SEG and CVC-ClinicDB have expert polyp masks and are never "
                  "used for training: they serve for cross-database testing and for scoring Grad-CAM. All splits are "
                  "stratified 70/15/15.")
    rows = [["Database", "Images", "Classes", "Imbalance", "Train / Val / Test", "Role in this study"],
            ["Kvasir v2", "8,000", "8", "1.0", "5600 / 1200 / 1200", "8-class train / test (primary)"],
            ["GastroVision", "7,872", "20", "22.6", "5510 / 1181 / 1181", "multi-class train / test (upper + lower GI)"],
            ["Kvasir-SEG", "1,000", "1 (+ mask)", "–", "test only", "external polyp test + localisation"],
            ["CVC-ClinicDB", "612", "1 (+ mask)", "–", "test only", "external polyp test, different hospital"]]
    table(s, X0, 1.8, XW, rows, [1.35, 0.8, 0.95, 0.95, 1.65, 3.0], row_h=0.36, size=11,
          aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.LEFT])
    picture(s, fig("fig_datasets.png"), X0, 3.8, 5.45, 3.25, align="left")
    x2, w2 = 6.4, 3.58
    box(s, x2, 3.8, w2, 3.25, fill=PALE)
    text(s, x2 + 0.17, 3.92, w2 - 0.34, 0.3, "What the classes are", size=14, bold=True, color=NAVY)
    text(s, x2 + 0.17, 4.32, w2 - 0.34, 2.65, [
        [("Normal landmarks: ", {"b": True}), ("cecum, pylorus, Z-line, ileocecal valve…", {})],
        [("Findings: ", {"b": True}), ("polyps, oesophagitis, ulcerative colitis, blood in lumen…", {})],
        [("Procedures: ", {"b": True}), ("dyed-lifted polyps, dyed resection margins, tools", {})],
        [("Imbalance ", {"b": True}), ("= largest / smallest class; classes with < 30 images dropped", {})]],
        size=11.5, bullet=True, space=5)


def setup():
    s = new_slide("Experimental Setup",
                  "Every deep baseline is ImageNet-pretrained and fine-tuned with exactly the same pipeline, so "
                  "differences come from the architecture. MCC is the headline metric because it stays informative "
                  "under class imbalance.")
    w, g = 4.5, 0.2
    card(s, X0, 1.8, w, 3.5, "Nine baselines", [
        "Classical: SIFT bag-of-visual-words + HSV + LBP → RBF-SVM",
        "Course CNNs: AlexNet, VGG-16, GoogLeNet",
        "Deep CNNs: ResNet-50, DenseNet-121",
        "Efficient CNNs: MobileNetV2, EfficientNet-B0",
        "Transformer: ViT-B/16",
        "Same data, augmentation, optimiser and epochs for all"], head_fill=NAVY, size=13)
    card(s, X0 + w + g, 1.8, w, 3.5, "Fifteen performance evaluators", [
        "Classification: accuracy, precision, recall, F1, specificity, balanced accuracy, MCC, Cohen's κ, ROC-AUC",
        "Efficiency: parameters, GMACs, batch-1 FPS on GPU and CPU",
        "Robustness: accuracy under 4 artifact types and a random artifact stream",
        "Explainability: Grad-CAM pointing game, energy-in-mask, IoU vs expert masks"], head_fill=BLUE, size=13)
    note_box(s, 5.5, 1.5, [
        [("Pre-processing: ", {"b": True}), ("every image resized once to 224 × 224 (bicubic) and cached as "
                                             "8-bit arrays; ImageNet mean / std normalisation.", {})],
        [("Augmentation (training only, on GPU): ", {"b": True}), ("flips, ±20° rotation, ±12% zoom, "
                                                                     "±8% shift, ±20% colour jitter.", {})],
        [("Statistics: ", {"b": True}), ("McNemar exact test and bootstrap confidence intervals against each "
                                         "baseline.", {})]], size=12, head="Implementation")


def kvasir():
    s = new_slide("Results: Kvasir v2",
                  "Hand-crafted SIFT features reach about 77%; deep networks reach about 88-94%. On clean, curated "
                  "still images the cascade is level with its own ResNet-50 backbone and a little below the best "
                  "model; with clean, near-identical frames the temporal stage has nothing extra to exploit. The "
                  "advantage of the design shows on degraded frames, on the robustness slide.")
    models = ["SIFT-BoVW+SVM", "AlexNet", "VGG-16", "GoogLeNet", "ResNet-50", "DenseNet-121", "MobileNetV2",
              "EfficientNet-B0", "ViT-B/16", "Proposed"]
    acc = [77.25, 87.58, 91.0, 89.92, 91.92, 92.75, 90.58, 91.58, 93.58, 91.92]
    mcc = [74.01, 85.95, 89.74, 88.51, 90.79, 91.74, 89.27, 90.39, 92.72, 90.79]
    cd = CategoryChartData()
    cd.categories = list(reversed(models))
    cd.add_series("Accuracy (%)", list(reversed(acc)))
    cd.add_series("MCC (%)", list(reversed(mcc)))
    gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(X0), Inches(1.95), Inches(5.6), Inches(5.1), cd)
    ch = gf.chart
    style_chart(ch, 10)
    color_series(ch, [NAVY, BLUE])
    pl = ch.plots[0]
    pl.gap_width = 45
    pl.overlap = 0
    pl.has_data_labels = True
    pl.data_labels.font.size = Pt(8.5)
    pl.data_labels.number_format = "0.0"
    pl.data_labels.number_format_is_linked = False
    pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    ch.value_axis.minimum_scale = 60
    ch.value_axis.maximum_scale = 100
    text(s, X0, 1.8, 5.6, 0.25, "Accuracy and MCC on the 1,200-image test set", size=12, bold=True)
    x, w = 6.6, 3.38
    stat(s, x, 1.85, w, 1.55, "91.9%", "proposed accuracy (MCC 90.8%, macro-F1 91.9%, AUC 99.2%)")
    stat(s, x, 3.55, w, 1.55, "93.6%", "best baseline, ViT-B/16; DenseNet-121 92.8%")
    stat(s, x, 5.25, w, 1.8, "5 of 8", "deep baselines statistically tied with the proposed system (McNemar "
                                        "p ≥ 0.05); only ViT-B/16 is significantly better")


def gastrovision():
    s = new_slide("Results: GastroVision",
                  "GastroVision has many more classes and strong imbalance, so balanced accuracy and MCC matter more "
                  "than accuracy. The proposed system has the best balanced accuracy, thanks to focal loss, while "
                  "ViT-B/16 leads on accuracy and MCC. Classes with fewer than 30 images were dropped because they "
                  "cannot be split into train, validation and test.")
    data = [("SIFT-BoVW+SVM", 64.9, 42.2, 60.4), ("AlexNet", 68.6, 48.8, 64.7), ("VGG-16", 74.9, 53.5, 71.7),
            ("GoogLeNet", 76.3, 56.3, 73.4), ("ResNet-50", 80.4, 65.0, 78.1), ("DenseNet-121", 80.4, 60.7, 77.9),
            ("MobileNetV2", 75.3, 56.3, 72.2), ("EfficientNet-B0", 78.7, 61.0, 76.1), ("ViT-B/16", 82.8, 66.3, 80.7),
            ("Proposed", 78.2, 67.6, 75.6)]
    rows = [["Model", "Accuracy (%)", "Balanced accuracy (%)", "MCC (%)"]] + \
           [[m, f"{a:.1f}", f"{b:.1f}", f"{c:.1f}"] for m, a, b, c in data]
    best = {(9, 1), (9, 3), (10, 2)}
    table(s, X0 + 0.6, 1.85, XW - 1.2, rows, [2.4, 1.6, 2.2, 1.6], row_h=0.355, size=12, hl_rows=(10,),
          bold_cells=best, aligns=[PP_ALIGN.LEFT] + [PP_ALIGN.CENTER] * 3)
    note_box(s, 6.0, 1.05, [[("Highest balanced accuracy (67.6%): ", {"b": True}),
                             ("focal loss protects the rare classes that plain accuracy hides. Bold = best per column; "
                              "the hand-crafted baseline collapses on this harder, 20-class database.", {})]],
             size=12.5)


def robustness():
    s = new_slide("Results: Robustness to Artifacts",
                  "This is the key result. When only the current frame is blurred, flashed or occluded, every "
                  "single-frame model loses a large share of its accuracy because it has nothing else to look at. The "
                  "temporal model keeps its clean accuracy because the attention learns to ignore corrupted frames, "
                  "with no frame-quality labels.")
    cats = ["Clean", "Motion blur", "Defocus", "Specular flash", "Noise / occlusion", "Random stream"]
    cd = CategoryChartData()
    cd.categories = cats
    cd.add_series("ResNet-50", [91.9, 69.7, 55.3, 47.3, 44.5, 83.3])
    cd.add_series("ViT-B/16", [93.6, 84.1, 74.5, 72.4, 65.3, 88.3])
    cd.add_series("Proposed", [91.9, 91.3, 92.1, 91.3, 92.3, 91.2])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(X0), Inches(2.15), Inches(5.75), Inches(4.9), cd)
    ch = gf.chart
    style_chart(ch, 10)
    color_series(ch, ["B4BCCB", BLUE, NAVY])
    ch.plots[0].gap_width = 60
    ch.value_axis.minimum_scale = 0
    ch.value_axis.maximum_scale = 100
    ch.value_axis.has_title = True
    ch.value_axis.axis_title.text_frame.text = "Accuracy (%)"
    ch.value_axis.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(10)
    ch.value_axis.axis_title.text_frame.paragraphs[0].runs[0].font.bold = False
    text(s, X0, 1.8, 5.75, 0.3, "Kvasir v2: current frame corrupted by each artifact", size=12, bold=True)
    x, w = 6.75, 3.23
    stat(s, x, 1.85, w, 1.55, "91.8%", "proposed accuracy when the current frame is corrupted (mean of 4 artifacts)")
    stat(s, x, 3.55, w, 1.55, "74.1%", "most robust single-frame baseline (ViT-B/16)", big_color=RED)
    stat(s, x, 5.25, w, 1.8, "0.03 vs 0.27", "Bi-LSTM attention on corrupted vs clean frames: the bad frame is "
                                              "almost ignored")


def demo():
    s = new_slide("Demo: Single Frame vs the Whole Clip",
                  "The animation plays in slideshow mode. Walk through one panel: the single-frame model only sees "
                  "the corrupted current frame and guesses a normal landmark, while the Bi-LSTM down-weights that "
                  "frame and keeps the right diagnosis from the four clean neighbours. These are hand-picked "
                  "illustrations; the robustness chart has the averages.")
    picture(s, fig("demo_clips.gif"), X0 + 0.1, 1.8, 3.4, 5.3, border=False)
    x, w = 4.55, 5.43
    items = [("What you see", "Four Kvasir test images turned into 5-frame clips. The current frame t is clean, "
                              "blurred, flashed or occluded.", BLUE),
             ("Single frame (ResNet-50)", "Sees only frame t. It is right on the clean clip and wrong on all "
                                          "three corrupted ones.", "8C96A8"),
             ("Proposed cascade", "Sees all 5 frames. The Bi-LSTM gives the corrupted frame almost zero attention "
                                  "(0.00) and keeps the correct class.", NAVY)]
    for i, (h, b, c) in enumerate(items):
        card(s, x, 1.85 + i * 1.62, w, 1.45, h, b, head_fill=c, size=12, bullet=False)
    caption(s, x, 6.75, w, "Illustrative examples; the aggregate numbers are on the robustness slide.")


def ablation():
    s = new_slide("Why It Works: Ablation Study",
                  "Ablation: temporal aggregation removes most of the artifact sensitivity. On the synthetic clips, "
                  "simple mean pooling is about as good as the Bi-LSTM because neighbouring frames are "
                  "near-duplicates; the Bi-LSTM additionally reveals which frames it trusted. Gating on the current "
                  "frame alone was a weak point; the smoothed gate fixes it.")
    picture(s, fig("fig_attention.png"), X0, 1.8, XW, 2.35)
    caption(s, X0, 4.2, XW, "Fig. 3  Bi-LSTM attention: clean frames share the weight, corrupted frames get almost "
                            "none (left: mean weight per position; right: weight distribution).")
    rows = [["Configuration (Kvasir accuracy, %)", "Clean", "Flash", "Stream"],
            ["ResNet-50 (focal), single frame", "91.4", "41.2", "81.8"],
            ["+ temporal mean pooling", "92.3", "92.4", "91.8"],
            ["+ Bi-LSTM (no gate)", "91.9", "91.3", "91.2"],
            ["+ gate on current frame only", "91.8", "85.8", "90.4"],
            ["Proposed cascade (gate averaged over buffer)", "91.9", "91.3", "91.2"]]
    table(s, X0, 4.6, 5.9, rows, [3.6, 0.8, 0.8, 0.8], row_h=0.38, size=11, hl_rows=(5,),
          aligns=[PP_ALIGN.LEFT] + [PP_ALIGN.CENTER] * 3)
    box(s, 6.9, 4.6, 3.08, 2.28, fill=TEAL)
    text(s, 7.05, 4.7, 2.8, 2.1, [[("Gating on the current frame alone ", {"b": True}),
                                   ("lets a flash push a lesion below τ (85.8%).", {})],
                                  [("Averaging the gate score over the 5-frame buffer ", {"b": True}),
                                   ("removes that failure at no extra cost.", {})]], size=12, space=8)


def efficiency():
    s = new_slide("Efficiency of the Gate",
                  "The gate keeps over 99% of abnormal frames, and normal frames skip ResNet-50 and the Bi-LSTM, so "
                  "the average compute per frame drops below ResNet-50 and keeps falling as normal frames dominate, "
                  "as in real screening video. Be upfront that this is a compute saving, not a speed-up: at batch "
                  "size 1 the GPU time is dominated by kernel-launch overhead, so the small gate costs almost as much "
                  "time as ResNet-50 and the cascade is slower in FPS, although still faster than a 25-30 FPS video "
                  "feed.")
    picture(s, fig("fig_prevalence.png"), X0, 1.8, XW, 2.85)
    caption(s, X0, 4.7, XW, "Fig. 4  Expected GPU throughput (left) and GMACs per frame (right) as the share of normal "
                            "frames in the stream grows.")
    w, g = 2.94, 0.19
    stat(s, X0, 5.1, w, 1.2, "99.3%", "of abnormal test frames pass the gate (τ = 0.27)")
    stat(s, X0 + w + g, 5.1, w, 1.2, "3.35 GMACs", "per frame on Kvasir vs 4.09 for ResNet-50 on every frame")
    stat(s, X0 + 2 * (w + g), 5.1, w, 1.2, "43 FPS", "GPU, above video rate (ResNet-50 alone: 69 FPS)")
    text(s, X0, 6.42, XW, 0.65, [[("Less compute, not yet more speed: ", {"b": True}),
                                  ("at batch size 1 the GPU is limited by launch overhead (gate 10.5 ms, "
                                   "ResNet-50 14.5 ms).", {})]], size=12)


def explain():
    s = new_slide("Unseen Hospitals and Explainability",
                  "Without retraining, the Kvasir-trained cascade is applied to two databases it never saw. Grad-CAM "
                  "is scored against expert masks: the pointing game asks whether the hottest pixel lies inside the "
                  "polyp. Chance level is the mask area.")
    picture(s, fig("fig_gradcam.png"), X0, 1.85, 5.6, 3.7, align="left")
    caption(s, X0, 5.62, 5.6, "Fig. 5  Grad-CAM heat-maps with the expert polyp outline: Kvasir-SEG (top) and "
                              "CVC-ClinicDB (bottom).", h=0.45)
    text(s, X0, 6.2, 5.6, 0.85, [[("Pointing game: ", {"b": True}),
                                  ("a hit if the hottest heat-map pixel lies inside the expert mask. "
                                   "Random chance = the mask's share of the image.", {})]], size=12)
    x, w = 6.6, 3.38
    stat(s, x, 1.85, w, 1.6, "93.5%", "of CVC-ClinicDB polyp frames (different hospital and endoscope) flagged "
                                      "abnormal without retraining")
    stat(s, x, 3.6, w, 1.6, "81.3%", "pointing-game hits on Kvasir-SEG (random: 14.5%)")
    stat(s, x, 5.35, w, 1.6, "65.0%", "pointing-game hits on CVC-ClinicDB (random: 8.5%)")


def limitations():
    s = new_slide("Limitations and Future Scope",
                  "Be upfront about the limitations: the clips are synthetic, so real video validation is the most "
                  "important next step. Rare gastric classes like ulcers had too few images to include. The gate "
                  "saves compute but not yet wall-clock time.")
    w, g = 4.5, 0.2
    box(s, X0, 1.8, w, 5.25)
    pill(s, X0 + 0.12, 1.92, w - 0.24, "Limitations", fill=NAVY)
    text(s, X0 + 0.2, 2.45, w - 0.4, 4.5, [
        "Clips are synthesised from still images: robustness is measured on simulated artifacts.",
        "One train / validation / test split and a short, fixed training budget; no repeated seeds.",
        "Classes with fewer than 30 images, including gastric ulcers, were excluded.",
        "The gate cuts compute but not batch-1 GPU time (43 vs 69 FPS for ResNet-50).",
        "On clean still images the cascade is 1.7 points below ViT-B/16."], size=13.5, bullet=True, space=10)
    x2 = X0 + w + g
    box(s, x2, 1.8, w, 5.25)
    pill(s, x2 + 0.12, 1.92, w - 0.24, "Future scope", fill=BLUE)
    fut = ["Validate on real endoscopic video (HyperKvasir videos)",
           "A more specific gate and an optimised mobile runtime for a real speed-up",
           "Repeated-seed confidence intervals",
           "Rare gastric pathologies: early gastric cancer, ulcers"]
    for i, f in enumerate(fut):
        yy = 2.55 + i * 1.1
        circle(s, x2 + 0.2, yy, i + 1)
        text(s, x2 + 0.75, yy - 0.05, w - 0.95, 0.9, f, size=13.5, anchor=MSO_ANCHOR.TOP)


def conclusion():
    s = new_slide("Conclusion",
                  "Close with the four properties: accurate, robust, lighter and explainable. Then take questions.")
    text(s, X0, 1.85, XW, 0.55, "A cascaded spatio-temporal system that stays accurate when video frames are "
                                "corrupted, skips work on normal frames, and explains each decision.",
         size=15, bold=True)
    w, g = 2.15, 0.2
    stats = [("91.9%", "Kvasir v2 accuracy (MCC 90.8%)"), ("91.8%", "accuracy with the current frame corrupted"),
             ("99.3%", "abnormal frames kept by the gate"), ("81.3%", "Grad-CAM pointing game, Kvasir-SEG")]
    for i, (b, t) in enumerate(stats):
        stat(s, X0 + i * (w + g) + 0.01, 2.55, w, 1.2, b, t)
    text(s, X0, 3.95, XW, 0.3, "Four properties", size=14, bold=True, color=NAVY)
    props = [("Accurate", "Within 1.7 points of the best of nine baselines on clean Kvasir v2 images."),
             ("Robust", "Keeps its clean accuracy when frames are blurred, flashed or occluded; single-frame "
                        "models do not."),
             ("Lighter", "Normal frames skip ResNet-50 and the Bi-LSTM, cutting GMACs per frame."),
             ("Explainable", "Grad-CAM validated against expert masks on two external databases.")]
    w2, h2 = 4.5, 1.3
    for i, (hd, b) in enumerate(props):
        x = X0 + (i % 2) * (w2 + 0.2)
        y = 4.35 + (i // 2) * (h2 + 0.15)
        box(s, x, y, w2, h2)
        circle(s, x + 0.12, y + 0.13, i + 1)
        text(s, x + 0.65, y + 0.12, w2 - 0.8, 0.3, hd, size=13, bold=True)
        text(s, x + 0.65, y + 0.47, w2 - 0.8, h2 - 0.52, b, size=12)


REFS = [
    "K. Pogorelov et al., “KVASIR: A multi-class image dataset for computer aided gastrointestinal disease "
    "detection,” ACM MMSys, 2017.",
    "H. Borgli et al., “HyperKvasir, a comprehensive multi-class image and video dataset for gastrointestinal "
    "endoscopy,” Scientific Data, 2020.",
    "D. Jha et al., “GastroVision: A multi-class endoscopy image dataset,” ICML Workshop, 2023.",
    "D. Jha et al., “Kvasir-SEG: A segmented polyp dataset,” MMM, 2020.",
    "J. Bernal et al., “WM-DOVA maps for accurate polyp highlighting in colonoscopy,” CMIG, 2015.",
    "J. Liu et al., “Deep learning for detecting early gastric cancer with white-light endoscopy: a systematic "
    "review and meta-analysis,” Front. Artif. Intell., 2026.",
    "T. Babu, T. Singh et al., “Optimized cancer detection on magnified histopathological colon images based on "
    "DWT features and FCM clustering,” Turk. J. Elec. Eng. & Comp. Sci., 2022.",
    "T. Babu, T. Singh et al., “Colon cancer prediction on histological images using deep learning features and "
    "Bayesian optimized SVM,” J. Intell. Fuzzy Syst., 2021.",
    "D. G. Lowe, “Distinctive image features from scale-invariant keypoints,” IJCV, 2004.",
    "G. Csurka et al., “Visual categorization with bags of keypoints,” ECCV Workshop, 2004.",
    "T. Ojala et al., “Multiresolution gray-scale and rotation invariant texture classification with local "
    "binary patterns,” IEEE TPAMI, 2002.",
    "C. Cortes and V. Vapnik, “Support-vector networks,” Machine Learning, 1995.",
    "A. Krizhevsky et al., “ImageNet classification with deep convolutional neural networks,” NeurIPS, 2012.",
    "K. Simonyan and A. Zisserman, “Very deep convolutional networks for large-scale image recognition,” "
    "ICLR, 2015.",
    "C. Szegedy et al., “Going deeper with convolutions,” CVPR, 2015.",
    "K. He et al., “Deep residual learning for image recognition,” CVPR, 2016.",
    "G. Huang et al., “Densely connected convolutional networks,” CVPR, 2017.",
    "D. Mukhtorov et al., “Endoscopic image classification based on explainable deep learning,” Sensors, 2023.",
    "R. R. Selvaraju et al., “Grad-CAM: Visual explanations from deep networks via gradient-based "
    "localization,” ICCV, 2017.",
    "O. Ronneberger et al., “U-Net: Convolutional networks for biomedical image segmentation,” MICCAI, 2015.",
    "K. S. C. Reddy, …, T. Singh, K. Afnaan, “Comparative analysis of deep learning methods for lesion "
    "segmentation in GI endoscopic images,” InCoWoCo, 2024.",
    "S. Ren et al., “Faster R-CNN: Towards real-time object detection with region proposal networks,” "
    "NeurIPS, 2015.",
    "M. Sandler et al., “MobileNetV2: Inverted residuals and linear bottlenecks,” CVPR, 2018.",
    "M. Tan and Q. Le, “EfficientNet: Rethinking model scaling for CNNs,” ICML, 2019.",
    "G. Ramasamy, T. Singh et al., “HMSA-Net: A hierarchical multi-scale attention network for brain tumor "
    "segmentation from multi-modal MRI,” IEEE Access, 2025.",
    "A. Bochkovskiy et al., “YOLOv4: Optimal speed and accuracy of object detection,” arXiv:2004.10934, 2020.",
    "I. Loshchilov and F. Hutter, “Decoupled weight decay regularization,” ICLR, 2019.",
    "I. Loshchilov and F. Hutter, “SGDR: Stochastic gradient descent with warm restarts,” ICLR, 2017.",
    "T.-Y. Lin et al., “Focal loss for dense object detection,” ICCV, 2017.",
    "A. Dosovitskiy et al., “An image is worth 16x16 words: Transformers for image recognition at scale,” "
    "ICLR, 2021.",
    "B. Sushma and P. Aparna, “Summarization of wireless capsule endoscopy video using deep feature matching and "
    "motion analysis,” IEEE Access, 2021.",
    "B. Sushma and P. Aparna, “Automated summarization of gastrointestinal endoscopy video,” IFIP AICT, "
    "Springer, 2023.",
    "S. Hochreiter and J. Schmidhuber, “Long short-term memory,” Neural Computation, 1997.",
    "M. Schuster and K. K. Paliwal, “Bidirectional recurrent neural networks,” IEEE TSP, 1997.",
    "D. Chicco and G. Jurman, “The advantages of the Matthews correlation coefficient (MCC) over F1 score and "
    "accuracy,” BMC Genomics, 2020.",
    "J. Zhang et al., “Top-down neural attention by excitation backprop,” IJCV, 2018.",
    "L. van der Maaten and G. Hinton, “Visualizing data using t-SNE,” JMLR, 2008.",
]


def references():
    per = 19
    for k in range(0, len(REFS), per):
        chunk = list(enumerate(REFS[k:k + per], start=k + 1))
        s = new_slide("References" if k == 0 else "References (continued)",
                      "Numbering follows the paper's reference list.")
        half = (len(chunk) + 1) // 2
        for c, part in enumerate((chunk[:half], chunk[half:])):
            text(s, X0 + c * 4.7, 1.8, 4.5, 5.3, [f"[{n}] {r}" for n, r in part], size=10.5, space=6)


def thanks():
    s = THANKS
    for sh in s.shapes:
        if sh.has_text_frame and sh.text_frame.text.strip().isdigit():
            sh.text_frame.paragraphs[0].runs[0].text = str(count[0] + 1)
    set_notes(s, "Thank the panel and take questions.")


# ================================================================= build
title_slide()
for f in (problem, literature, lit_table, gaps, architecture, clips, datasets, setup, kvasir, gastrovision,
          robustness, demo, ablation, efficiency, explain, limitations, conclusion, references):
    f()
thanks()

# keep only the title slide, the new slides and the thank-you slide (in that order)
sld = prs.slides._sldIdLst
ids = list(sld)
keep_first, keep_last = ids[0], ids[len(ref_slides) - 1]
for el in ids[1:len(ref_slides) - 1]:
    prs.part.drop_rel(el.get(qn("r:id")))
    sld.remove(el)
sld.remove(keep_last)
sld.append(keep_last)
prs.save(OUT)
print("wrote", OUT, "slides:", len(prs.slides))
