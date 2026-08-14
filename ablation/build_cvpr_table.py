"""Publication-quality results table: LaTeX booktabs source + rendered vector PDF/PNG."""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ablation_study as A

OUT = Path(__file__).resolve().parent / "reports"

matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "figure.facecolor": "white", "savefig.facecolor": "white",
})

BACKBONE = {
    "baseline_scratch": "Scratch CNN",
    "resnet18_finetune": "ResNet18",
    "resnet18_finetune_cls": "ResNet18",
    "clip_frozen_infonce": "CLIP ViT-B/16",
    "clip_frozen_cls": "CLIP ViT-B/16",
    "dinov3_frozen_infonce": "DINOv3 ViT-B/16",
    "dinov3_frozen_cls": "DINOv3 ViT-B/16",
}
INIT = {"random": "random", "ImageNet": "ImageNet", "CLIP (frozen)": "CLIP",
        "DINOv3 (frozen)": "DINOv3"}
TRAINED = {"everything": "all", "MLP head": "head"}

res = A.load_results()
X, lab, names = A.load_lfw("gray")
u, c = np.unique(lab, return_counts=True)
_, ytr, _, yte = A.identity_split(X, lab)
NQ = res[0]["n_queries"]
NTE = len(np.unique(yte))

bests = {k: max(r[k] for r in res) for k in ("auc", "rank1", "rank5")}
lo_eer = min(r["eer"] for r in res)


def rows():
    out = []
    for r in res:
        c_ = r["config"]
        out.append(dict(
            backbone=BACKBONE[r["experiment"]],
            init=INIT.get(c_["init"], c_["init"]),
            trained=TRAINED.get(c_["trained"], c_["trained"]),
            loss="InfoNCE" if c_["loss"] == "infonce" else "CE",
            auc=r["auc"], eer=r["eer"], r1=r["rank1"], r5=r["rank5"],
            params=A.fmt_params(r["n_params_trainable"]),
            b_auc=r["auc"] == bests["auc"], b_eer=r["eer"] == lo_eer,
            b_r1=r["rank1"] == bests["rank1"], b_r5=r["rank5"] == bests["rank5"],
        ))
    return out


R = rows()
MULTI_LOSS = len({r["loss"] for r in R}) > 1

# ------------------------------------------------------------------ LaTeX
def latex():
    L = []
    L.append("% Requires \\usepackage{booktabs}")
    L.append("\\begin{table*}[t]")
    L.append("\\centering")
    L.append("\\small")
    L.append("\\setlength{\\tabcolsep}{5pt}")
    L.append("\\begin{tabular}{" + ("llll" if MULTI_LOSS else "lll") + " cc cc r}")
    L.append("\\toprule")
    nlead = 4 if MULTI_LOSS else 3
    L.append("& " * nlead + "\\multicolumn{2}{c}{Verification} & "
             "\\multicolumn{2}{c}{Identification} & \\\\")
    L.append(f"\\cmidrule(lr){{{nlead+1}-{nlead+2}}} \\cmidrule(lr){{{nlead+3}-{nlead+4}}}")
    L.append("Backbone & Init. & Trained & " + ("Loss & " if MULTI_LOSS else "") +
             "AUC\\,$\\uparrow$ & EER\\,$\\downarrow$ & "
             "R-1\\,$\\uparrow$ & R-5\\,$\\uparrow$ & \\#Params \\\\")
    L.append("\\midrule")
    prev = None
    for r in R:
        if prev is not None and r["backbone"] != prev:
            L.append("\\addlinespace[2pt]")
        prev = r["backbone"]
        def b(v, flag, fmt="{:.4f}"):
            s = fmt.format(v)
            return "\\textbf{" + s + "}" if flag else s
        L.append(f"{r['backbone']} & {r['init']} & {r['trained']} & "
                 + (f"{r['loss']} & " if MULTI_LOSS else "")
                 + f"{b(r['auc'], r['b_auc'])} & {b(r['eer'], r['b_eer'])} & "
                 + f"{b(r['r1'], r['b_r1'])} & {b(r['r5'], r['b_r5'])} & {r['params']} \\\\")
    L.append("\\bottomrule")
    L.append("\\end{tabular}")
    L.append("\\caption{\\textbf{Vision-backbone ablation for face embeddings on LFW.} "
             "All models produce a 128-d $\\ell_2$-normalised embedding and are evaluated on "
             f"{NTE} identities held out of training entirely; the split is by identity, never by "
             "image. \\emph{Trained} is `all' for a fully-trainable network and `head' for a frozen "
             "backbone with a trainable MLP head. Verification is ROC-AUC / EER over 8{,}192 "
             "same--different pairs; identification is one-shot rank-$k$ with one gallery photo per "
             f"identity ({NQ} queries). Inputs are $64^2$ grayscale for the scratch CNN and $224^2$ "
             "RGB elsewhere; all runs use 50 epochs, batch 256, Adam with a cosine schedule, and a "
             "single seed. "
             + ("" if MULTI_LOSS else "All runs use the InfoNCE objective. ")
             + "Best per column in \\textbf{bold}.}")
    L.append("\\label{tab:backbone_ablation}")
    L.append("\\end{table*}")
    return "\n".join(L) + "\n"


(OUT / "table_results.tex").write_text(latex())
print("wrote", OUT / "table_results.tex")

# ------------------------------------------------------------------ rendered
MULTI_LOSS = len({r["loss"] for r in R}) > 1

if MULTI_LOSS:
    COLS = [("Backbone", "l", 0.000), ("Init.", "l", 0.170), ("Trained", "l", 0.268),
            ("Loss", "l", 0.360), ("AUC ↑", "r", 0.520), ("EER ↓", "r", 0.625),
            ("R-1 ↑", "r", 0.730), ("R-5 ↑", "r", 0.835), ("#Params", "r", 0.960)]
else:
    COLS = [("Backbone", "l", 0.000), ("Init.", "l", 0.200), ("Trained", "l", 0.320),
            ("AUC ↑", "r", 0.520), ("EER ↓", "r", 0.625),
            ("R-1 ↑", "r", 0.730), ("R-5 ↑", "r", 0.835), ("#Params", "r", 0.960)]

FS = 7.6
FS_H = 7.6
W_IN = 7.0
ROW_H = 0.175          # inches per row
TOP_PAD, BOT_PAD = 0.30, 0.10
n_rows = len(R)
H_IN = TOP_PAD + ROW_H * (n_rows + 1) + BOT_PAD

fig = plt.figure(figsize=(W_IN, H_IN))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.axis("off")

y_top = 1 - 0.035
row_h = ROW_H / H_IN
y_group = y_top - row_h * 0.55
y_head = y_group - row_h * 0.95
y_first = y_head - row_h * 0.95


def line(y, x0=0.0, x1=1.0, lw=1.0, color="black"):
    ax.add_line(Line2D([x0, x1], [y, y], lw=lw, color=color,
                       transform=ax.transAxes, clip_on=False))


def put(x, y, s, align="l", weight="normal", size=FS, color="black"):
    ax.text(x, y, s, ha={"l": "left", "r": "right"}[align], va="center",
            fontsize=size, fontweight=weight, color=color, transform=ax.transAxes)


# rules — spanner positions are looked up by header name, so they follow the
# column set whether or not the Loss column is present.
IX = {name: i for i, (name, _, _) in enumerate(COLS)}
x_auc, x_eer = COLS[IX["AUC ↑"]][2], COLS[IX["EER ↓"]][2]
x_r1, x_r5 = COLS[IX["R-1 ↑"]][2], COLS[IX["R-5 ↑"]][2]

line(y_top, lw=1.1)                                    # toprule
put((x_auc + x_eer) / 2 - 0.028, y_group, "Verification", "l", size=FS_H)
put((x_r1 + x_r5) / 2 - 0.030, y_group, "Identification", "l", size=FS_H)
line(y_group - row_h * 0.42, x_auc - 0.052, x_eer + 0.004, lw=0.5)   # cmidrules
line(y_group - row_h * 0.42, x_r1 - 0.052, x_r5 + 0.004, lw=0.5)

for name, al, x in COLS:
    put(x, y_head, name, al, size=FS_H)
line(y_head - row_h * 0.45, lw=0.7)                     # midrule

prev = None
y = y_first
for r in R:
    if prev is not None and r["backbone"] != prev:
        y -= row_h * 0.18
    prev = r["backbone"]
    vals = [r["backbone"], r["init"], r["trained"]] + ([r["loss"]] if MULTI_LOSS else []) + [
            (f"{r['auc']:.4f}", r["b_auc"]), (f"{r['eer']:.4f}", r["b_eer"]),
            (f"{r['r1']:.4f}", r["b_r1"]), (f"{r['r5']:.4f}", r["b_r5"]), r["params"]]
    for (name, al, x), v in zip(COLS, vals):
        if isinstance(v, tuple):
            put(x, y, v[0], al, weight="bold" if v[1] else "normal")
        else:
            put(x, y, v, al)
    y -= row_h

line(y + row_h * 0.55, lw=1.1)                          # bottomrule

fig.savefig(OUT / "table_results.pdf", format="pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(OUT / "table_results.png", format="png", dpi=600, bbox_inches="tight", pad_inches=0.02)
plt.close(fig)
print("wrote", OUT / "table_results.pdf", "(vector)")
print("wrote", OUT / "table_results.png", "(600 dpi)")
