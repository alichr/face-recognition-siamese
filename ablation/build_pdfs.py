"""Build the two ablation reports as print-ready PDFs (+ PNG of each page).

Run AFTER build_cvpr_fig.py and build_cvpr_table.py — this embeds the figure and
table they render into reports/.
"""
import io, sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.enums import TA_LEFT
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, PageTemplate, Paragraph,
                                Spacer, Table, TableStyle, Image, KeepTogether)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ablation_study as A

RES = A.RESULTS
OUT = Path(__file__).resolve().parent / "reports"
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------- identity
INK = colors.HexColor("#131211")
INK2 = colors.HexColor("#4a4844")
MUTED = colors.HexColor("#8b887f")
RULE = colors.HexColor("#d9d7d0")
RULE_SOFT = colors.HexColor("#ecebe5")
SURF = colors.HexColor("#fcfcfb")
INFONCE = colors.HexColor("#2a78d6")
CLS = colors.HexColor("#eb6834")
M_INFONCE, M_CLS = "#2a78d6", "#eb6834"
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
MARKERS = ["o", "s", "^", "D", "v", "P", "*", "h"]

fd = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("Sans", fd / "STIXGeneral.ttf"))
pdfmetrics.registerFont(TTFont("Sans-B", fd / "STIXGeneralBol.ttf"))
pdfmetrics.registerFont(TTFont("Sans-I", fd / "STIXGeneralItalic.ttf"))
pdfmetrics.registerFont(TTFont("Mono", fd / "DejaVuSansMono.ttf"))
pdfmetrics.registerFont(TTFont("Mono-B", fd / "DejaVuSansMono-Bold.ttf"))

plt.rcParams.update({
    "font.family": "DejaVu Sans", "text.color": "#131211",
    "axes.labelcolor": "#4a4844", "xtick.color": "#8b887f", "ytick.color": "#8b887f",
    "axes.edgecolor": "#d9d7d0", "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
    "savefig.facecolor": "#fcfcfb",
})


def S(name, **kw):
    base = dict(fontName="Sans", fontSize=8.7, leading=12.2, textColor=INK2, alignment=TA_LEFT)
    base.update(kw)
    return ParagraphStyle(name, **base)


ST = {
    "eyebrow": S("eyebrow", fontName="Mono", fontSize=7.4, leading=10, textColor=MUTED),
    "h1": S("h1", fontName="Sans-B", fontSize=19, leading=21.5, textColor=INK, spaceAfter=2),
    "h2": S("h2", fontName="Sans-B", fontSize=13, leading=16, textColor=INK),
    "h3": S("h3", fontName="Mono-B", fontSize=9.2, leading=12, textColor=INK),
    "lede": S("lede", fontSize=10, leading=14.4, textColor=INK),
    "body": S("body"),
    "small": S("small", fontSize=8.2, leading=11.6, textColor=MUTED),
    "cap": S("cap", fontSize=7.8, leading=11, textColor=MUTED),
    "cell": S("cell", fontSize=7.6, leading=10),
    "cellm": S("cellm", fontName="Mono", fontSize=7.2, leading=10, textColor=INK),
    "cellr": S("cellr", fontName="Mono", fontSize=7.6, leading=10, textColor=INK, alignment=2),
    "cellrb": S("cellrb", fontName="Mono-B", fontSize=7.6, leading=10, textColor=INK, alignment=2),
    "th": S("th", fontName="Sans-B", fontSize=7, leading=9.6, textColor=MUTED),
    "thr": S("thr", fontName="Sans-B", fontSize=7, leading=9.6, textColor=MUTED, alignment=2),
    "thc": S("thc", fontName="Sans-B", fontSize=7, leading=9.6, textColor=INK, alignment=1),
}

res = A.load_results()
d = {r["experiment"]: r for r in res}


def dataset_stats():
    X, lab, names = A.load_lfw("gray")
    u, c = np.unique(lab, return_counts=True)
    _, ytr, _, yte = A.identity_split(X, lab)
    return dict(n_img=len(lab), n_id=len(u), median=int(np.median(c)), max=int(c.max()),
                top=names[c.argmax()], n_tr=len(ytr), n_tr_id=len(np.unique(ytr)),
                n_te=len(yte), n_te_id=len(np.unique(yte)), n_q=res[0]["n_queries"]), names


DS, NAMES = dataset_stats()

NUMWORD = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven",
           8: "Eight", 9: "Nine", 10: "Ten"}
NW = NUMWORD.get(len(res), str(len(res)))



def png(fig, dpi=300):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    buf.seek(0)
    return buf


def fit(buf, width):
    """Scale an image (BytesIO or path) to `width`, preserving aspect."""
    from reportlab.lib.utils import ImageReader
    if not isinstance(buf, io.BytesIO):
        buf = io.BytesIO(Path(buf).read_bytes())
    iw, ih = ImageReader(buf).getSize()
    buf.seek(0)
    return Image(buf, width=width, height=width * ih / iw)


# ---------------------------------------------------------------- figures
def fig_rank1():
    fig, ax = plt.subplots(figsize=(5.6, 2.62))
    names = [r["experiment"] for r in res][::-1]
    vals = [r["rank1"] for r in res][::-1]
    cols = [M_INFONCE if r["config"]["loss"] == "infonce" else M_CLS for r in res][::-1]
    ax.barh(names, vals, color=cols, height=.62)
    best = max(vals)
    for y, v in enumerate(vals):
        ax.text(v + .012, y, f"{v:.3f}", va="center", fontsize=7.6,
                fontweight="bold" if v == best else "normal", color="#131211",
                family="DejaVu Sans Mono")
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("rank-1 accuracy  (chance = 0.003)", fontsize=8.6)
    ax.tick_params(labelsize=8.4)
    for lab in ax.get_yticklabels():
        lab.set_family("DejaVu Sans Mono")
        lab.set_fontsize(8.2)
    ax.xaxis.grid(True, color="#ecebe5", lw=.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.legend(handles=[Line2D([], [], marker="s", ls="", ms=7, color=M_INFONCE, label="InfoNCE"),
                       Line2D([], [], marker="s", ls="", ms=7, color=M_CLS, label="Cross-entropy")],
              fontsize=8, frameon=False, loc="lower right")
    return png(fig)


def fig_auc():
    fig, ax = plt.subplots(figsize=(5.6, 2.62))
    names = [r["experiment"] for r in res][::-1]
    vals = [r["auc"] for r in res][::-1]
    cols = [M_INFONCE if r["config"]["loss"] == "infonce" else M_CLS for r in res][::-1]
    best = max(vals)
    for y, (v, c) in enumerate(zip(vals, cols)):
        ax.plot([0.90, v], [y, y], color="#d9d7d0", lw=1.6, zorder=1)
        ax.scatter([v], [y], s=70, color=c, zorder=3, edgecolor="#fcfcfb", linewidth=1.4)
        ax.text(v + .0022, y, f"{v:.4f}", va="center", fontsize=8.4,
                fontweight="bold" if v == best else "normal", color="#131211",
                family="DejaVu Sans Mono")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlim(0.90, 1.005)
    ax.set_xlabel("verification AUC  —  axis starts at 0.90", fontsize=8.6)
    ax.tick_params(labelsize=8.4)
    for lab in ax.get_yticklabels():
        lab.set_family("DejaVu Sans Mono")
        lab.set_fontsize(8.2)
    ax.xaxis.grid(True, color="#ecebe5", lw=.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    return png(fig)


def fig_tsne_grid(pick):
    n = len(res)
    ncol, nrow = 4, 2
    fig, axes = plt.subplots(nrow, ncol, figsize=(13.6, 7.9))
    axes = axes.ravel()
    for ax, r in zip(axes, res):
        e = r["experiment"]
        co = np.load(RES / f"{e}_tsne.npy")
        lb = np.load(RES / f"{e}_tsne_labels.npy")
        for j, pid in enumerate(pick):
            m = lb == pid
            if not m.any():
                continue
            ax.scatter(co[m, 0], co[m, 1], s=13, c=PAL[j], marker=MARKERS[j],
                       linewidths=0, alpha=.9)
            cx, cy = co[m, 0].mean(), co[m, 1].mean()
            ax.text(cx, cy, NAMES[pid].split()[-1], fontsize=6.6, fontweight="bold",
                    ha="center", va="center", color="#131211",
                    path_effects=[__import__("matplotlib.patheffects", fromlist=["x"])
                                  .withStroke(linewidth=2.2, foreground="#fcfcfb")])
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#d9d7d0")
        ax.set_title(f"{e}\nAUC {r['auc']:.3f}  ·  rank-1 {r['rank1']:.3f}",
                     fontsize=7.8, family="DejaVu Sans Mono", pad=5, color="#131211")
    leg = axes[n]
    leg.axis("off")
    leg.legend(handles=[Line2D([], [], marker=MARKERS[j], ls="", ms=6.5, color=PAL[j],
                               label=NAMES[pid]) for j, pid in enumerate(pick)],
               fontsize=7.4, frameon=False, loc="center", title="identities",
               title_fontsize=7.8)
    for ax in axes[n + 1:]:
        ax.axis("off")
    fig.tight_layout()
    return png(fig, dpi=300)


# ---------------------------------------------------------------- doc shell
class Doc(BaseDocTemplate):
    def __init__(self, path, subtitle, footnote=None, foot_reserve=0):
        super().__init__(str(path), pagesize=landscape(A4),
                         leftMargin=16 * mm, rightMargin=16 * mm,
                         topMargin=9 * mm, bottomMargin=13 * mm + foot_reserve,
                         title=subtitle, author="ablation_study.py")
        self.subtitle = subtitle
        self.footnote = footnote
        self.foot_reserve = foot_reserve
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="n")
        self.addPageTemplates([PageTemplate(id="all", frames=[frame], onPage=self.chrome)])

    def chrome(self, canvas, doc):
        canvas.saveState()
        run_y = 7 * mm                      # running title baseline
        line_y = run_y + 4 * mm             # separator above it
        if self.footnote:
            para = Paragraph(self.footnote, ST["cap"])
            pw, ph = para.wrap(self.width, self.foot_reserve)
            para.drawOn(canvas, self.leftMargin, line_y + 5)
            line_y = line_y + 5 + ph + 5
        canvas.setStrokeColor(RULE_SOFT)
        canvas.setLineWidth(.5)
        canvas.line(self.leftMargin, line_y, self.leftMargin + self.width, line_y)
        canvas.setFont("Mono", 6.8)
        canvas.setFillColor(MUTED)
        canvas.drawString(self.leftMargin, run_y, self.subtitle)
        canvas.drawRightString(self.leftMargin + self.width, run_y, f"page {doc.page}")
        canvas.restoreState()


def rule(w, h=0.6, col=RULE):
    t = Table([[""]], colWidths=[w], rowHeights=[h])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), col)]))
    return t


def P(t, s="body"):
    return Paragraph(t, ST[s])


# ---------------------------------------------------------------- report 1
PROSE = {
 "baseline_scratch":
   "The reference implementation, ported unchanged from the source notebook: a 4-block VGG-style CNN "
   "trained from random initialisation on 64×64 grayscale crops. It exists to anchor the port — it "
   "reproduces the notebook's published numbers, which is what licenses trust in every other row.",
 "resnet18_finetune":
   "ImageNet-pretrained ResNet18 with every layer trainable, at a reduced learning rate so the "
   "pretrained features are refined rather than destroyed. The strongest fully-trained pipeline here.",
 "resnet18_finetune_cls":
   "Identical to the row above in architecture, data, schedule and capacity — the single difference "
   "is that it is trained as a 1,380-way identity classifier instead of contrastively. This is the "
   "cleanest isolation of the loss in the study.",
 "clip_frozen_infonce":
   "CLIP's vision tower is frozen and used purely as a feature extractor; only a 2-layer MLP head is "
   "trained, contrastively. The best pipeline measured here, by a wide margin.",
 "clip_frozen_cls":
   "The same frozen CLIP features and the same 128-d bottleneck, trained as a classifier. On features "
   "this strong the choice of loss turns out to be nearly irrelevant.",
 "dinov3_frozen_infonce":
   "DINOv3 frozen, with the embedding taken as the mean of its patch tokens rather than the CLS token "
   "— a deliberate departure from the documented default, worth +0.12 rank-1 here. Only the head trains.",
 "dinov3_frozen_cls":
   "Frozen DINOv3 patch-mean features with the classifier head. With its InfoNCE twin it shows the "
   "loss still matters on mid-strength features, unlike the CLIP pair.",
}


def report_methods():
    foot = (f"AUC / EER from 8,192 verification pairs; rank-1/5 from one-shot identification "
            f"(1 gallery photo per identity, {DS['n_q']:,} queries, {DS['n_te_id']} identities). "
            f"Training: 50 epochs, 20k pairs/epoch, batch 256, Adam + cosine, \u03c4 = 0.02, seed 0; "
            f"embeddings 128-d, L2-normalised.")
    doc = Doc(OUT / "methods_comparison.pdf", "Which backbone learns faces — methods comparison",
              footnote=foot, foot_reserve=26)
    W = doc.width
    f = []

    f += [P("LFW · 7 pipelines · 50 epochs · single seed · 300 held-out identities", "eyebrow"),
          Spacer(1, 3), Paragraph("Which backbone learns faces?", ST["h1"]), Spacer(1, 4),
          P(f"{NW} training pipelines for a 128-dimensional face embedding, measured on 300 "
            "identities held out of training entirely. Same split, same pair sampler, same "
            "schedule — only the backbone, what is trainable, and the loss change.", "lede"),
          Spacer(1, 6), rule(W), Spacer(1, 7)]

    # ---- dataset
    f += [Paragraph("The dataset", ST["h2"]), Spacer(1, 4),
          P(f"<b>Labeled Faces in the Wild</b> (funneled) — {DS['n_img']:,} web photographs of "
            f"{DS['n_id']:,} people, with real variation in pose, lighting, expression, age and "
            f"background. A square crop around the face is resized per pipeline: 64×64 grayscale for "
            f"the from-scratch baseline, 128×128 RGB re-sampled to 224×224 for the pretrained "
            f"backbones."), Spacer(1, 5)]

    rows = [[P("Split", "th"), P("Images", "thr"), P("Identities", "thr"), P("Role", "th")]]
    for nm, im, idc, role in [
            ("all", DS["n_img"], DS["n_id"], "identities with ≥2 photos"),
            ("train", DS["n_tr"], DS["n_tr_id"], "the only faces any model ever sees"),
            ("test", DS["n_te"], DS["n_te_id"], "held out entirely — every number reported here")]:
        rows.append([P(nm, "cellm"), P(f"{im:,}", "cellr"), P(f"{idc:,}", "cellr"), P(role, "cell")])
    t = Table(rows, colWidths=[W * .10, W * .10, W * .12, W * .68])
    t.setStyle(TableStyle([
        ("LINEBELOW", (0, 0), (-1, 0), .7, RULE),
        ("LINEBELOW", (0, 1), (-1, -2), .4, RULE_SOFT),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
    ]))
    f += [t, Spacer(1, 7)]
    f += [P(f"Split by identity, never by image (sets asserted disjoint). Long-tailed: median "
            f"{DS['median']} photos per person, max {DS['max']} ({DS['top']}), so pairs are sampled "
            f"uniformly over <i>people</i>. Evaluation assets are fixed and shared across pipelines: "
            f"8,192 verification pairs (half same-person) and one gallery/query split of 1 enrolment "
            f"photo per identity, leaving {DS['n_q']:,} queries.")]

    f += [Spacer(1, 8), Paragraph("Settings and results", ST["h2"]), Spacer(1, 4),
          P("Bold marks the best value in each column; arrows give the favourable direction. "
            "Every number is measured on the 300 held-out identities only."),
          Spacer(1, 8), fit(OUT / "table_results.png", W)]

    doc.build(f)


# ---------------------------------------------------------------- report 2
def report_tsne():
    doc = Doc(OUT / "tsne_comparison.pdf", f"{NW} embedding spaces — t-SNE comparison")
    W = doc.width
    pick = sorted(np.unique(np.load(RES / f"{res[0]['experiment']}_tsne_labels.npy")))
    f = []
    f += [P(f"t-SNE · 8 unseen identities · {len(res)} pipelines", "eyebrow"), Spacer(1, 3),
          Paragraph(f"{NW} embedding spaces", ST["h1"]), Spacer(1, 4),
          P("The same eight held-out people, embedded by each trained pipeline and projected to two "
            "dimensions. Each point is one test photograph.", "lede"),
          Spacer(1, 6), rule(W), Spacer(1, 8),
          fit(OUT / "fig_tsne.png", W)]

    doc.build(f)


report_methods()
report_tsne()

# ---- PNG export of the one-page methods report
import pymupdf
doc = pymupdf.open(OUT / "methods_comparison.pdf")
if doc.page_count != 1:
    print(f"WARNING: methods report is {doc.page_count} pages, PNG shows page 1 only")
doc[0].get_pixmap(dpi=200).save(str(OUT / "methods_comparison.png"))
print("wrote", OUT / "methods_comparison.png", f"({doc.page_count} page)")
t = pymupdf.open(OUT / "tsne_comparison.pdf")
if t.page_count != 1:
    print(f"WARNING: t-SNE report is {t.page_count} pages")
t[0].get_pixmap(dpi=200).save(str(OUT / "tsne_comparison.png"))
print("wrote", OUT / "tsne_comparison.png", f"({t.page_count} page)")
print("wrote", OUT / "methods_comparison.pdf")
print("wrote", OUT / "tsne_comparison.pdf")
