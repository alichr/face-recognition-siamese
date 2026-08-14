"""Build the two ablation reports as self-contained HTML artifacts."""
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ablation_study as A

RES = A.RESULTS
OUT = Path(__file__).resolve().parent / "reports"
OUT.mkdir(exist_ok=True)

res = A.load_results()

NUMWORD = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven",
           8: "Eight", 9: "Nine", 10: "Ten"}
NW = NUMWORD.get(len(res), str(len(res)))

order = [r["experiment"] for r in res]
_, _, NAMES = A.load_lfw("gray")

# ---------------------------------------------------------------- shared CSS
CSS = """
:root{
  color-scheme: light;
  --page:#f9f9f7; --surface:#fcfcfb; --ink:#131211; --ink-2:#57554f;
  --muted:#8b887f; --rule:#e4e2db; --rule-soft:#eeece6;
  --accent:#2a78d6; --infonce:#2a78d6; --cls:#eb6834;
  --shadow:0 1px 2px rgba(11,11,11,.04);
}
@media (prefers-color-scheme: dark){
  :root:not([data-theme="light"]){
    color-scheme: dark;
    --page:#0e0e0d; --surface:#1a1a19; --ink:#f7f6f3; --ink-2:#c3c2b7;
    --muted:#8d8a83; --rule:#2c2c2a; --rule-soft:#232322;
    --accent:#3987e5; --infonce:#3987e5; --cls:#d95926;
    --shadow:0 1px 2px rgba(0,0,0,.4);
  }
}
:root[data-theme="dark"]{
  color-scheme: dark;
  --page:#0e0e0d; --surface:#1a1a19; --ink:#f7f6f3; --ink-2:#c3c2b7;
  --muted:#8d8a83; --rule:#2c2c2a; --rule-soft:#232322;
  --accent:#3987e5; --infonce:#3987e5; --cls:#d95926;
  --shadow:0 1px 2px rgba(0,0,0,.4);
}
*{box-sizing:border-box}
body{
  margin:0; background:var(--page); color:var(--ink);
  font-family:system-ui,-apple-system,"Segoe UI",sans-serif;
  font-size:16px; line-height:1.6;
  -webkit-font-smoothing:antialiased;
}
.wrap{max-width:1080px; margin:0 auto; padding:clamp(28px,5vw,72px) clamp(18px,4vw,40px) 96px;
      display:flex; flex-direction:column; gap:44px}
.prose{max-width:68ch; display:flex; flex-direction:column; gap:16px}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
.eyebrow{
  font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
  font-size:11px; letter-spacing:.16em; text-transform:uppercase;
  color:var(--muted); margin:0;
}
h1{font-size:clamp(30px,4.4vw,46px); line-height:1.1; letter-spacing:-.02em;
   margin:6px 0 0; text-wrap:balance; font-weight:640}
h2{font-size:22px; letter-spacing:-.01em; margin:0; font-weight:640; text-wrap:balance}
h3{font-size:15px; margin:0; font-weight:640}
p{margin:0; color:var(--ink-2)}
.lede{font-size:19px; line-height:1.55; color:var(--ink)}
a{color:var(--accent)}
header{border-bottom:1px solid var(--rule); padding-bottom:32px;
       display:flex; flex-direction:column; gap:14px}
section{display:flex; flex-direction:column; gap:18px}
.sec-head{display:flex; flex-direction:column; gap:6px; max-width:68ch}
.card{background:var(--surface); border:1px solid var(--rule); border-radius:10px;
      padding:clamp(16px,2.5vw,26px); box-shadow:var(--shadow)}
figcaption{font-size:13px; color:var(--muted); margin-top:14px; max-width:70ch}
.scroll{overflow-x:auto}
table{border-collapse:collapse; width:100%; font-size:13.5px;
      font-variant-numeric:tabular-nums; min-width:720px}
th,td{text-align:right; padding:9px 10px; border-bottom:1px solid var(--rule-soft);
      white-space:nowrap}
th:first-child,td:first-child{text-align:left}
thead th{font-size:11px; letter-spacing:.07em; text-transform:uppercase;
         color:var(--muted); font-weight:600; border-bottom:1px solid var(--rule)}
tbody tr:last-child td{border-bottom:none}
td.name{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; font-size:12.5px}
td.best{font-weight:700; color:var(--ink)}
.chip{display:inline-flex; align-items:center; gap:6px; font-size:11px;
      font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
      letter-spacing:.04em; color:var(--ink-2)}
.dot{width:9px; height:9px; border-radius:50%; flex:none}
.legend{display:flex; gap:18px; flex-wrap:wrap; margin-bottom:6px}
.note{border-left:2px solid var(--rule); padding-left:16px; font-size:14px;
      color:var(--ink-2); display:flex; flex-direction:column; gap:10px; max-width:70ch}
.grid-settings{display:grid; gap:14px; grid-template-columns:repeat(auto-fit,minmax(300px,1fr))}
.setting{background:var(--surface); border:1px solid var(--rule); border-radius:10px;
         padding:18px 20px; display:flex; flex-direction:column; gap:12px}
.setting-top{display:flex; align-items:baseline; gap:10px; flex-wrap:wrap}
.setting h3{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; font-size:13.5px}
.tag{font-size:10.5px; letter-spacing:.09em; text-transform:uppercase; padding:2px 7px;
     border-radius:99px; font-weight:650; white-space:nowrap}
dl{margin:0; display:grid; grid-template-columns:auto 1fr; gap:5px 14px; font-size:13px}
dt{color:var(--muted); font-size:11px; letter-spacing:.06em; text-transform:uppercase;
   align-self:center}
dd{margin:0; color:var(--ink-2); font-variant-numeric:tabular-nums}
.setting p{font-size:13.5px; line-height:1.5}
footer{border-top:1px solid var(--rule); padding-top:22px; font-size:13px; color:var(--muted);
       display:flex; flex-direction:column; gap:8px}
svg{display:block; max-width:100%; height:auto}
"""

INFONCE, CLS = "var(--infonce)", "var(--cls)"


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ------------------------------------------------------------------ chart 1
def bar_chart(res, key, title, unit_max, note_best=True):
    """Horizontal bars from a true zero baseline, colored by loss."""
    rowh, gap, top, left, right = 30, 9, 46, 176, 62
    h = top + len(res) * (rowh + gap) + 34
    w = 900
    plot = w - left - right
    ticks = [i / 5 * unit_max for i in range(6)]
    best = max(r[key] for r in res)
    s = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(title)}">']
    s.append(f'<text x="0" y="16" font-size="13" font-weight="640" fill="var(--ink)">{esc(title)}</text>')
    for t in ticks:
        x = left + plot * (t / unit_max)
        s.append(f'<line x1="{x:.1f}" y1="{top-12}" x2="{x:.1f}" y2="{h-34}" '
                 f'stroke="var(--rule-soft)" stroke-width="1"/>')
        s.append(f'<text x="{x:.1f}" y="{h-16}" font-size="11" fill="var(--muted)" '
                 f'text-anchor="middle" font-family="ui-monospace,monospace">{t:.1f}</text>')
    for i, r in enumerate(res):
        y = top + i * (rowh + gap)
        v = r[key]
        bw = max(plot * (v / unit_max), 1.5)
        col = INFONCE if r["config"]["loss"] == "infonce" else CLS
        s.append(f'<text x="{left-14}" y="{y+rowh/2+4}" font-size="12" text-anchor="end" '
                 f'fill="var(--ink-2)" font-family="ui-monospace,monospace">{esc(r["experiment"])}</text>')
        s.append(f'<path d="M{left} {y} h{bw-4:.1f} a4 4 0 0 1 4 4 v{rowh-8} a4 4 0 0 1 -4 4 '
                 f'h-{bw-4:.1f} z" fill="{col}"/>')
        weight = "700" if (note_best and v == best) else "500"
        s.append(f'<text x="{left+bw+9:.1f}" y="{y+rowh/2+4}" font-size="12.5" fill="var(--ink)" '
                 f'font-weight="{weight}" font-family="ui-monospace,monospace">{v:.3f}</text>')
    s.append('</svg>')
    return "\n".join(s)


def dot_chart(res, key, title, lo, hi):
    """Lollipop — a non-zero baseline is legitimate for dots, not for bars."""
    rowh, gap, top, left, right = 26, 10, 46, 176, 62
    h = top + len(res) * (rowh + gap) + 34
    w, plot = 900, 900 - 176 - 62
    ticks = [lo + (hi - lo) * i / 5 for i in range(6)]
    best = max(r[key] for r in res)
    s = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(title)}">']
    s.append(f'<text x="0" y="16" font-size="13" font-weight="640" fill="var(--ink)">{esc(title)}</text>')
    for t in ticks:
        x = left + plot * ((t - lo) / (hi - lo))
        s.append(f'<line x1="{x:.1f}" y1="{top-12}" x2="{x:.1f}" y2="{h-34}" '
                 f'stroke="var(--rule-soft)" stroke-width="1"/>')
        s.append(f'<text x="{x:.1f}" y="{h-16}" font-size="11" fill="var(--muted)" '
                 f'text-anchor="middle" font-family="ui-monospace,monospace">{t:.3f}</text>')
    for i, r in enumerate(res):
        y = top + i * (rowh + gap) + rowh / 2
        v = min(max(r[key], lo), hi)
        x = left + plot * ((v - lo) / (hi - lo))
        col = INFONCE if r["config"]["loss"] == "infonce" else CLS
        s.append(f'<text x="{left-14}" y="{y+4}" font-size="12" text-anchor="end" fill="var(--ink-2)" '
                 f'font-family="ui-monospace,monospace">{esc(r["experiment"])}</text>')
        s.append(f'<line x1="{left}" y1="{y}" x2="{x:.1f}" y2="{y}" stroke="var(--rule)" stroke-width="2"/>')
        s.append(f'<circle cx="{x:.1f}" cy="{y}" r="5.5" fill="{col}" stroke="var(--surface)" stroke-width="2"/>')
        weight = "700" if r[key] == best else "500"
        s.append(f'<text x="{x+13:.1f}" y="{y+4}" font-size="12.5" fill="var(--ink)" font-weight="{weight}" '
                 f'font-family="ui-monospace,monospace">{r[key]:.4f}</text>')
    s.append('</svg>')
    return "\n".join(s)


# ------------------------------------------------------------------ t-SNE
SHAPES = ["circle", "square", "triangleUp", "diamond", "triangleDown", "plus", "star", "hex"]
PAL_L = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
PAL_D = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767"]


def marker(shape, cx, cy, r, fill):
    if shape == "circle":
        return f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}"/>'
    if shape == "square":
        a = r * .88
        return f'<rect x="{cx-a:.1f}" y="{cy-a:.1f}" width="{a*2:.1f}" height="{a*2:.1f}" rx="1" fill="{fill}"/>'
    if shape == "triangleUp":
        a = r * 1.15
        return (f'<polygon points="{cx:.1f},{cy-a:.1f} {cx+a*.9:.1f},{cy+a*.7:.1f} '
                f'{cx-a*.9:.1f},{cy+a*.7:.1f}" fill="{fill}"/>')
    if shape == "triangleDown":
        a = r * 1.15
        return (f'<polygon points="{cx:.1f},{cy+a:.1f} {cx+a*.9:.1f},{cy-a*.7:.1f} '
                f'{cx-a*.9:.1f},{cy-a*.7:.1f}" fill="{fill}"/>')
    if shape == "diamond":
        a = r * 1.2
        return (f'<polygon points="{cx:.1f},{cy-a:.1f} {cx+a:.1f},{cy:.1f} {cx:.1f},{cy+a:.1f} '
                f'{cx-a:.1f},{cy:.1f}" fill="{fill}"/>')
    if shape == "plus":
        a, b = r * 1.2, r * .40
        return (f'<path d="M{cx-b:.1f},{cy-a:.1f} h{b*2:.1f} v{a-b:.1f} h{a-b:.1f} v{b*2:.1f} '
                f'h-{a-b:.1f} v{a-b:.1f} h-{b*2:.1f} v-{a-b:.1f} h-{a-b:.1f} v-{b*2:.1f} '
                f'h{a-b:.1f} z" fill="{fill}"/>')
    if shape == "star":
        pts = []
        for k in range(10):
            rad = r * (1.32 if k % 2 == 0 else .58)
            ang = -np.pi / 2 + k * np.pi / 5
            pts.append(f"{cx+rad*np.cos(ang):.1f},{cy+rad*np.sin(ang):.1f}")
        return f'<polygon points="{" ".join(pts)}" fill="{fill}"/>'
    pts = []
    for k in range(6):
        ang = -np.pi / 2 + k * np.pi / 3
        pts.append(f"{cx+r*1.08*np.cos(ang):.1f},{cy+r*1.08*np.sin(ang):.1f}")
    return f'<polygon points="{" ".join(pts)}" fill="{fill}"/>'


def tsne_panel(exp, pick, w=470, h=360):
    coords = np.load(RES / f"{exp}_tsne.npy")
    lab = np.load(RES / f"{exp}_tsne_labels.npy")
    pad = 30
    mn, mx = coords.min(0), coords.max(0)
    span = np.maximum(mx - mn, 1e-6)
    xy = (coords - mn) / span
    px = pad + xy[:, 0] * (w - 2 * pad)
    py = pad + (1 - xy[:, 1]) * (h - 2 * pad)
    s = [f'<svg viewBox="0 0 {w} {h}" class="tsne" role="img" '
         f'aria-label="t-SNE of {esc(exp)} embeddings">']
    s.append(f'<rect x="0" y="0" width="{w}" height="{h}" rx="8" fill="var(--surface)" '
             f'stroke="var(--rule)"/>')
    for j, pid in enumerate(pick):
        m = lab == pid
        if not m.any():
            continue
        col = f"var(--s{j})"
        for cx, cy in zip(px[m], py[m]):
            s.append(marker(SHAPES[j], cx, cy, 3.6, col))
    for j, pid in enumerate(pick):
        m = lab == pid
        if not m.any():
            continue
        cx, cy = float(px[m].mean()), float(py[m].mean())
        nm = esc(NAMES[pid].split()[-1])
        s.append(f'<text x="{cx:.1f}" y="{cy:.1f}" font-size="11.5" font-weight="700" '
                 f'text-anchor="middle" fill="var(--ink)" stroke="var(--surface)" '
                 f'stroke-width="3.2" paint-order="stroke" '
                 f'font-family="system-ui,sans-serif">{nm}</text>')
    s.append('</svg>')
    return "\n".join(s)


# ------------------------------------------------------------------ report 1
def describe(r):
    c = r["config"]
    return dict(
        backbone=c["backbone"], init=c["init"], trained=c["trained"],
        loss="InfoNCE" if c["loss"] == "infonce" else "Cross-entropy",
        inp=c["input"], lr=f"{c['lr']:.0e}".replace("e-0", "e-"),
        params=A.fmt_params(r["n_params_trainable"]),
        secs=f"{r['train_seconds']:.0f}s",
    )


PROSE = {
 "baseline_scratch":
   "The reference implementation, ported unchanged from the notebook: a 4-block VGG-style CNN "
   "trained from random initialisation on 64&times;64 grayscale crops. It exists to anchor the port "
   "&mdash; it reproduces the notebook's published numbers, which is what licenses trust in every "
   "other row.",
 "resnet18_finetune":
   "ImageNet-pretrained ResNet18 with every layer trainable, at a reduced learning rate so the "
   "pretrained features are refined rather than destroyed. This is the strongest fully-trained "
   "pipeline in the study.",
 "resnet18_finetune_cls":
   "Identical to the row above in architecture, data, schedule and capacity &mdash; the single "
   "difference is that it is trained as a 1,380-way identity classifier instead of contrastively. "
   "It is the cleanest isolation of the loss in the whole study.",
 "clip_frozen_infonce":
   "CLIP's vision tower is frozen and used purely as a feature extractor; only a 2-layer MLP head "
   "is trained, contrastively. The best pipeline measured here, and by a wide margin.",
 "clip_frozen_cls":
   "The same frozen CLIP features and the same 128-d bottleneck, trained as a classifier. On "
   "features this strong the choice of loss turns out to be nearly irrelevant.",
 "dinov3_frozen_infonce":
   "DINOv3 frozen, with the embedding taken as the mean of its patch tokens rather than the CLS "
   "token &mdash; a deliberate departure from the documented default, worth +0.12 rank-1 here. "
   "Only the MLP head is trained.",
 "dinov3_frozen_cls":
   "Frozen DINOv3 patch-mean features with the classifier head. Together with its InfoNCE twin it "
   "shows the loss still matters on mid-strength features, unlike the CLIP pair.",
}


def dataset_stats():
    X, lab, names = A.load_lfw("gray")
    u, c = np.unique(lab, return_counts=True)
    Xtr, ytr, Xte, yte = A.identity_split(X, lab)
    return dict(n_img=len(lab), n_id=len(u), median=int(np.median(c)), max=int(c.max()),
                top_name=names[c.argmax()], n_tr=len(ytr), n_tr_id=len(np.unique(ytr)),
                n_te=len(yte), n_te_id=len(np.unique(yte)),
                n_query=res[0]["n_queries"])


DS = dataset_stats()


def report1():
    best = max(res, key=lambda r: r["rank1"])
    worst_pair = None
    d = {r["experiment"]: r for r in res}
    if "resnet18_finetune" in d and "resnet18_finetune_cls" in d:
        worst_pair = (d["resnet18_finetune"], d["resnet18_finetune_cls"])

    rows = []
    bests = {k: max(r[k] for r in res) for k in ("auc", "rank1", "rank5")}
    lowest_eer = min(r["eer"] for r in res)
    for r in res:
        c = r["config"]
        loss_col = INFONCE if c["loss"] == "infonce" else CLS
        cells = [
            f'<td class="name">{esc(r["experiment"])}</td>',
            f'<td style="text-align:left">{esc(c["backbone"])}</td>',
            f'<td style="text-align:left">{esc(c["init"])}</td>',
            f'<td style="text-align:left">{esc(c["trained"])}</td>',
            f'<td style="text-align:left"><span class="chip"><span class="dot" '
            f'style="background:{loss_col}"></span>{"InfoNCE" if c["loss"]=="infonce" else "CLS"}</span></td>',
            f'<td class="{"best" if r["auc"]==bests["auc"] else ""}">{r["auc"]:.4f}</td>',
            f'<td class="{"best" if r["eer"]==lowest_eer else ""}">{r["eer"]:.4f}</td>',
            f'<td class="{"best" if r["rank1"]==bests["rank1"] else ""}">{r["rank1"]:.4f}</td>',
            f'<td class="{"best" if r["rank5"]==bests["rank5"] else ""}">{r["rank5"]:.4f}</td>',
            f'<td>{A.fmt_params(r["n_params_trainable"])}</td>',
            f'<td>{r["train_seconds"]:.0f}s</td>',
        ]
        rows.append("<tr>" + "".join(cells) + "</tr>")

    settings = []
    for r in res:
        m = describe(r)
        tag_col = INFONCE if r["config"]["loss"] == "infonce" else CLS
        settings.append(f"""
    <article class="setting">
      <div class="setting-top">
        <h3>{esc(r["experiment"])}</h3>
        <span class="tag" style="background:{tag_col};color:#fff">{m['loss']}</span>
      </div>
      <p>{PROSE.get(r["experiment"],"")}</p>
      <dl>
        <dt>Backbone</dt><dd>{esc(m['backbone'])}</dd>
        <dt>Init</dt><dd>{esc(m['init'])}</dd>
        <dt>Trained</dt><dd>{esc(m['trained'])}</dd>
        <dt>Input</dt><dd>{esc(m['inp'])}</dd>
        <dt>LR</dt><dd>{m['lr']}</dd>
        <dt>Params</dt><dd>{m['params']} trainable</dd>
        <dt>Time</dt><dd>{m['secs']} on one RTX PRO 6000</dd>
      </dl>
    </article>""")

    gap_txt = ""
    if worst_pair:
        a, b = worst_pair
        gap_txt = (f"On an identical fully-trainable ResNet18, swapping InfoNCE for cross-entropy "
                   f"costs <strong>{a['rank1']-b['rank1']:.3f}</strong> rank-1 "
                   f"({a['rank1']:.3f} &rarr; {b['rank1']:.3f}) &mdash; the largest single effect measured. "
                   f"On frozen CLIP features the same swap costs almost nothing.")

    html = f"""<title>Which Backbone Learns Faces</title>
<style>{CSS}</style>
<div class="wrap">
  <header>
    <p class="eyebrow">LFW &middot; {len(res)} runs &middot; 50 epochs &middot; single seed</p>
    <h1>Which backbone learns faces?</h1>
    <p class="lede">{NW} training pipelines for a 128-d face embedding, measured on
    <strong>300 identities held out of training entirely</strong>. Same split, same pair sampler,
    same schedule &mdash; only the backbone, what is trainable, and the loss change.</p>
  </header>

  <section>
    <div class="sec-head">
      <h2>The dataset</h2>
      <p><strong>Labeled Faces in the Wild</strong> (funneled) &mdash; web photographs with real
      variation in pose, lighting, expression, age and background. A square crop is taken around the
      face and resized per pipeline: 64&times;64 grayscale for the from-scratch baseline,
      128&times;128 RGB re-sampled to 224&times;224 for the pretrained backbones.</p>
    </div>
    <div class="card scroll">
      <table style="min-width:520px">
        <thead><tr><th>Split</th><th>Images</th><th>Identities</th><th style="text-align:left">Role</th></tr></thead>
        <tbody>
          <tr><td class="name">all</td><td>{DS['n_img']:,}</td><td>{DS['n_id']:,}</td>
              <td style="text-align:left">identities with &ge;2 photos</td></tr>
          <tr><td class="name">train</td><td>{DS['n_tr']:,}</td><td>{DS['n_tr_id']:,}</td>
              <td style="text-align:left">the only faces any model ever sees</td></tr>
          <tr><td class="name">test</td><td>{DS['n_te']:,}</td><td>{DS['n_te_id']:,}</td>
              <td style="text-align:left">held out entirely &mdash; every number reported here</td></tr>
        </tbody>
      </table>
    </div>
    <div class="note">
      <p><strong>The split is by identity, never by image.</strong> Splitting images at random would
      put the same person on both sides and measure memorisation instead of generalisation. Train
      and test identity sets are asserted disjoint at the start of every run.</p>
      <p><strong>The distribution is brutally long-tailed:</strong> the median person has
      {DS['median']} photos while {esc(DS['top_name'])} has {DS['max']}. That is why pairs are sampled
      uniformly over <em>people</em> rather than over images &mdash; otherwise a handful of
      politicians would dominate training.</p>
      <p><strong>Evaluation assets are fixed and shared.</strong> 8,192 verification pairs (half
      same-person, half different) drawn once with a fixed seed, and one gallery/query split of
      1 enrolment photo per identity leaving {DS['n_query']:,} queries &mdash; identical for every
      pipeline, so the comparison is like-for-like.</p>
    </div>
  </section>

  <section>
    <div class="sec-head">
      <h2>One-shot identification</h2>
      <p>Enrol one photo each of 300 unseen people, then identify the remaining 991. This is the
      metric that separates the pipelines &mdash; chance is 0.003.</p>
    </div>
    <figure class="card" style="margin:0">
      <div class="legend">
        <span class="chip"><span class="dot" style="background:{INFONCE}"></span>InfoNCE</span>
        <span class="chip"><span class="dot" style="background:{CLS}"></span>Cross-entropy</span>
      </div>
      {bar_chart(res, "rank1", "Rank-1 accuracy, 300-way one-shot", 1.0)}
      <figcaption>Bars run from a true zero. Colour marks the training loss; the row label carries
      the backbone, so identity never rests on colour alone.</figcaption>
    </figure>
  </section>

  <section>
    <div class="sec-head">
      <h2>Verification</h2>
      <p>ROC-AUC over 8,192 same/different pairs drawn from the same unseen identities.</p>
    </div>
    <figure class="card" style="margin:0">
      {dot_chart(res, "auc", "Verification AUC (axis starts at 0.90)", 0.90, 1.0)}
      <figcaption>Shown as dots, not bars: every value sits above 0.92, so a zero-baseline bar chart
      would compress the differences into invisibility, and truncating a bar axis misleads. The dot
      position is the value; the axis begins at 0.90.</figcaption>
    </figure>
  </section>

  <section>
    <div class="sec-head"><h2>All metrics</h2>
    <p>Bold marks the best value in each column. Every number is measured on the 300 held-out
    identities only.</p></div>
    <div class="card scroll">
      <table>
        <thead><tr>
          <th>Experiment</th><th style="text-align:left">Backbone</th><th style="text-align:left">Init</th>
          <th style="text-align:left">Trained</th><th style="text-align:left">Loss</th>
          <th>AUC</th><th>EER</th><th>Rank-1</th><th>Rank-5</th><th>Params</th><th>Time</th>
        </tr></thead>
        <tbody>{"".join(rows)}</tbody>
      </table>
    </div>
  </section>

  <section>
    <div class="sec-head"><h2>What each setting is</h2></div>
    <div class="grid-settings">{"".join(settings)}</div>
  </section>

  <section>
    <div class="sec-head"><h2>Reading these numbers</h2></div>
    <div class="note">
      <p><strong>The loss matters most where the backbone can move.</strong> {gap_txt}</p>
      <p><strong>Frozen CLIP beats everything trained here</strong> &mdash; {best['rank1']:.3f} rank-1 from a
      {A.fmt_params(best['n_params_trainable'])}-parameter head. But untrained CLIP features already score
      0.732 rank-1 on this benchmark with no training at all, which is as consistent with CLIP having
      memorised these celebrities from captioned web photos as with it having better face features.
      LFW cannot separate those two explanations.</p>
      <p><strong>&ldquo;Unseen&rdquo; is strictly true only for the from-scratch row.</strong> The split holds out
      300 identities from <em>this</em> training run; it says nothing about what CLIP and DINOv3 saw
      during their pretraining.</p>
      <p><strong>Single seed.</strong> Differences under ~1 AUC point or ~2 rank-1 points are noise.
      The CLIP InfoNCE-vs-CLS gap is inside that band; the ResNet one is not.</p>
      <p><strong>Inputs differ by row by design</strong> &mdash; 64&sup2; grayscale through 224&sup2; RGB &mdash; so
      backbone and input quality are confounded. This answers &ldquo;which pipeline&rdquo;, not
      &ldquo;which architecture at fixed input&rdquo;.</p>
    </div>
  </section>

  <footer>
    <p>Metric definitions &mdash; AUC: ROC area over 8,192 verification pairs, similarity = &minus;distance.
    EER: equal error rate on the same curve. Rank-1/5: one-shot identification, 1 gallery photo per
    identity, 991 queries over 300 identities.</p>
    <p>Training: 50 epochs, 20,000 pairs/epoch, batch 256, Adam + cosine schedule, strong
    augmentation, temperature 0.02, seed 0. Every embedding is 128-d and L2-normalised.</p>
  </footer>
</div>
"""
    (OUT / "results.html").write_text(html)


# ------------------------------------------------------------------ report 2
def report2():
    pick = sorted(np.unique(np.load(RES / f"{res[0]['experiment']}_tsne_labels.npy")))
    svars_l = "".join(f"--s{j}:{PAL_L[j]};" for j in range(len(pick)))
    svars_d = "".join(f"--s{j}:{PAL_D[j]};" for j in range(len(pick)))

    legend = "".join(
        f'<span class="chip"><svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">'
        f'{marker(SHAPES[j], 7, 7, 5.2, f"var(--s{j})")}</svg>{esc(NAMES[pid])}</span>'
        for j, pid in enumerate(pick))

    panels = []
    for r in res:
        e = r["experiment"]
        if not (RES / f"{e}_tsne.npy").exists():
            continue
        panels.append(f"""
    <figure class="panel">
      <figcaption class="panel-head">
        <span class="p-name">{esc(e)}</span>
        <span class="p-metrics">AUC {r['auc']:.3f} &middot; rank-1 {r['rank1']:.3f}</span>
      </figcaption>
      {tsne_panel(e, pick)}
    </figure>""")

    html = f"""<title>{NW} Embedding Spaces</title>
<style>{CSS}
:root{{{svars_l}}}
@media (prefers-color-scheme: dark){{:root:not([data-theme="light"]){{{svars_d}}}}}
:root[data-theme="dark"]{{{svars_d}}}
.panels{{display:grid; gap:20px; grid-template-columns:repeat(auto-fit,minmax(330px,1fr))}}
.panel{{margin:0; display:flex; flex-direction:column; gap:10px}}
.panel-head{{display:flex; justify-content:space-between; align-items:baseline; gap:12px;
  flex-wrap:wrap; margin:0}}
.p-name{{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; font-size:13px;
  font-weight:650; color:var(--ink)}}
.p-metrics{{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; font-size:11.5px;
  color:var(--muted); font-variant-numeric:tabular-nums}}
.legend-box{{display:flex; flex-wrap:wrap; gap:8px 20px; padding:16px 20px}}
.legend-box .chip{{gap:7px; font-size:11.5px}}
</style>
<div class="wrap">
  <header>
    <p class="eyebrow">t-SNE &middot; 8 unseen identities &middot; {len(panels)} pipelines</p>
    <h1>{NW} embedding spaces</h1>
    <p class="lede">The same eight held-out people, embedded by each trained pipeline and projected
    to two dimensions. Tight, well-separated islands mean the metric generalises to faces the model
    never saw; overlap means it does not.</p>
  </header>

  <section>
    <div class="card legend-box">{legend}</div>
    <p class="eyebrow" style="margin-top:-4px">Each identity has its own colour <em>and</em> its own
    marker shape, and clusters are labelled in place &mdash; so no reading depends on colour alone.</p>
  </section>

  <section>
    <div class="panels">{"".join(panels)}</div>
  </section>

  <section>
    <div class="sec-head"><h2>How to read these</h2></div>
    <div class="note">
      <p>The source is <strong>Labeled Faces in the Wild</strong> (funneled), {DS['n_img']:,} web
      photographs of {DS['n_id']:,} people. {DS['n_te_id']} identities ({DS['n_te']:,} photos) were held
      out of training entirely; the eight plotted here are the most-photographed among them, fixed
      across every panel so the panels are directly comparable. Each point is one test photo.</p>
      <p><strong>t-SNE distances between clusters are not meaningful</strong> &mdash; only the local
      grouping is. A panel where the eight labels sit on eight tight, non-overlapping islands is a
      well-separated embedding; read the cluster <em>compactness and overlap</em>, never the gaps
      between islands.</p>
      <p>Each panel is projected independently with the same settings (perplexity 15, PCA init,
      seed 0), so orientation and scale differ between panels and carry no meaning.</p>
      <p>The projections come from the saved 128-d test embeddings, so they can be regenerated
      without retraining.</p>
    </div>
  </section>

  <footer>
    <p>Colour and shape identify the person; the metrics beside each panel title are that
    pipeline's verification AUC and one-shot rank-1 on all 300 unseen identities, not just these
    eight.</p>
  </footer>
</div>
"""
    (OUT / "tsne.html").write_text(html)


report1()
report2()
print("wrote", OUT / "results.html", "and", OUT / "tsne.html")
print("experiments:", order)
