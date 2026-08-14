"""Publication-quality t-SNE figure (vector PDF + high-DPI PNG) for a CVPR submission."""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ablation_study as A

RES = A.RESULTS
OUT = Path(__file__).resolve().parent / "reports"

# CVPR: Times-metric serif, embedded as TrueType (type 42) as venues require.
matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.5,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
MARKERS = ["o", "s", "^", "D", "v", "P", "*", "h"]
MS = [7, 7, 9, 6, 9, 10, 16, 8]        # per-shape area so glyphs look optically equal

# Paper-facing names, in the order the panels should read.
LABELS = {
    "baseline_scratch":       ("Scratch CNN", "from scratch"),
    "resnet18_finetune":      ("ResNet18 FT", "InfoNCE"),
    "resnet18_finetune_cls":  ("ResNet18 FT", "CE"),
    "clip_frozen_infonce":    ("CLIP frozen", "InfoNCE"),
    "clip_frozen_cls":        ("CLIP frozen", "CE"),
    "dinov3_frozen_infonce":  ("DINOv3 frozen", "InfoNCE"),
    "dinov3_frozen_cls":      ("DINOv3 frozen", "CE"),
}

res = A.load_results()
_, _, NAMES = A.load_lfw("gray")
pick = sorted(np.unique(np.load(RES / f"{res[0]['experiment']}_tsne_labels.npy")))


def build(width=7.0, panel_h=1.42):
    ncol = 4
    nrow = 2
    fig, axes = plt.subplots(nrow, ncol, figsize=(width, panel_h * nrow + 0.62))
    axes = axes.ravel()

    for k, (ax, r) in enumerate(zip(axes, res)):
        e = r["experiment"]
        co = np.load(RES / f"{e}_tsne.npy")
        lb = np.load(RES / f"{e}_tsne_labels.npy")
        for j, pid in enumerate(pick):
            m = lb == pid
            if not m.any():
                continue
            ax.scatter(co[m, 0], co[m, 1], s=MS[j], c=PAL[j], marker=MARKERS[j],
                       linewidths=0, alpha=.95, rasterized=False)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_aspect("equal", adjustable="datalim")   # t-SNE axes must not be stretched
        for sp in ax.spines.values():
            sp.set_color("#b9b7b0")
            sp.set_linewidth(0.5)
        name, loss = LABELS.get(e, (e, ""))
        multi = len({r_["config"]["loss"] for r_ in res}) > 1
        sub = f"({chr(97 + k)}) {name}" + (f", {loss}" if loss and multi else "")
        ax.set_title(sub + "\n" + f"AUC {r['auc']:.3f} / R1 {r['rank1']:.3f}",
                     fontsize=7.2, linespacing=1.35, pad=3.5, color="black")

    # shared legend in the free cell
    leg_ax = axes[len(res)]
    leg_ax.axis("off")
    handles = [Line2D([], [], marker=MARKERS[j], ls="", markersize=np.sqrt(MS[j]) * 1.25,
                      color=PAL[j], label=NAMES[pid])
               for j, pid in enumerate(pick)]
    leg_ax.legend(handles=handles, loc="center", fontsize=6.8, frameon=False,
                  labelspacing=.62, handletextpad=.45, borderpad=0,
                  title="Held-out identity", title_fontsize=7.2)
    for ax in axes[len(res) + 1:]:
        ax.axis("off")

    fig.subplots_adjust(left=.006, right=.994, top=.90, bottom=.012, wspace=.10, hspace=.30)
    return fig


fig = build()
fig.savefig(OUT / "fig_tsne.pdf", format="pdf", bbox_inches="tight", pad_inches=0.01)
fig.savefig(OUT / "fig_tsne.png", format="png", dpi=600, bbox_inches="tight", pad_inches=0.01)
plt.close(fig)
print("wrote", OUT / "fig_tsne.pdf", "(vector)")
print("wrote", OUT / "fig_tsne.png", "(600 dpi)")
