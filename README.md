<h1 align="center">Siamese Face Recognition</h1>

<p align="center">
  Learn a face <em>embedding</em>, not a classifier — so recognising a new person costs one photo, not a retrain.
  <br/>
  Everything in one runnable notebook.
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.7%2B-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="Notebook" src="https://img.shields.io/badge/Jupyter-notebook-F37626?logo=jupyter&logoColor=white">
  <img alt="AUC" src="https://img.shields.io/badge/AUC-0.982-2ea44f">
  <img alt="One-shot" src="https://img.shields.io/badge/one--shot%20300--way-50%25-2ea44f">
</p>

---

## How it works

One CNN embeds both images. Distance in that embedding space *is* identity.

```mermaid
flowchart LR
    A["Face A"] --> F1["CNN f<br/>(shared weights)"]
    B["Face B"] --> F2["CNN f<br/>(shared weights)"]
    F1 --> EA["embedding a"]
    F2 --> EB["embedding b"]
    EA --> D{"distance<br/>‖a − b‖"}
    EB --> D
    D -->|small| S["same person"]
    D -->|large| X["different people"]

    style F1 fill:#EE4C2C,color:#fff
    style F2 fill:#EE4C2C,color:#fff
    style S fill:#2ea44f,color:#fff
    style X fill:#d1242f,color:#fff
```

Training uses **InfoNCE**: sample only *positive* pairs, then treat each batch as a lineup — match every
anchor to its true partner against all other images in the batch as distractors. A batch of 256 pairs
yields 65,280 negatives for free, and the softmax focuses on the hardest ones automatically.

## Quickstart

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
jupyter lab   # open siamese_face_recognition.ipynb and run top to bottom
```

Takes ~6 minutes (2 of them training). LFW downloads automatically on first run.

> **CPU-only machine?** Remove the `--extra-index-url` line from `requirements.txt`.
> It targets CUDA 12.8, needed only for Blackwell-generation GPUs.

## Results

Measured on **300 identities the model never saw during training**:

| Method | Verification AUC | One-shot accuracy |
| :--- | :---: | :---: |
| Raw pixels | 0.649 | 5.1% |
| PCA / eigenfaces | 0.654 | 7.3% |
| Contrastive loss | 0.935 | 13.2% |
| **Siamese + InfoNCE** | **0.982** | **50.1%** |

One-shot is a 300-way problem, so chance is 0.33% — roughly **150× chance** from a single enrolled
photo per person. Rank-5: 74.1%. Equal error rate: 6.5%.

## Backbone ablation

Does the embedding get better with a stronger vision backbone? `ablation/ablation_study.py` runs four
pipelines through the identical split, pair sampler, schedule and InfoNCE loss — only the backbone and
what is trainable change.

| Backbone | Init | Trained | AUC | One-shot | Trainable |
| :--- | :--- | :--- | :---: | :---: | ---: |
| Scratch CNN | random | everything | 0.984 | 55.3% | 3.42M |
| ResNet18 | ImageNet | everything | 0.982 | 56.5% | 11.24M |
| **CLIP ViT-B/16** | CLIP, frozen | MLP head | **0.998** | **86.1%** | 328K |
| DINOv3 ViT-B/16 | DINOv3, frozen | MLP head | 0.988 | 68.8% | 459K |

A frozen CLIP tower with a 328K-parameter head beats full fine-tuning by 30 points of one-shot
accuracy. Treat that with care: untrained CLIP features already score 73% here with *no* training, so
the lead may reflect celebrities memorised from captioned web photos rather than better face features —
"unseen" is strictly true only for the from-scratch row.

```bash
cd ablation
../venv/bin/python ablation_study.py --all   # ~40 min on one GPU -> results/
../venv/bin/python build_cvpr_fig.py         # t-SNE figure   (vector PDF + PNG)
../venv/bin/python build_cvpr_table.py       # results table  (LaTeX + PDF + PNG)
../venv/bin/python build_pdfs.py             # one-page PDF reports
../venv/bin/python build_reports.py          # standalone HTML reports
```

Per-run metrics, embeddings and t-SNE coordinates land in `ablation/results/`; the paper-ready figure,
`booktabs` table and reports land in `ablation/reports/`. Both directories are gitignored — everything
is reproducible from the scripts. Single seed; differences under ~1 AUC point are noise.

## What's in the notebook

| Section | |
| :--- | :--- |
| **Data** | LFW, 9,164 faces, 1,680 people — split **by identity**, never by image |
| **Pairs** | Positive-pair sampler; negatives come free from the batch |
| **Model** | Small VGG-style CNN, L2-normalised embeddings |
| **Loss** | InfoNCE in 10 lines, including the false-negative masking most tutorials skip |
| **Verification** | Threshold tuned on train identities, frozen, then applied to unseen ones |
| **Identification** | Enrol 1 photo per person, identify by nearest neighbour |
| **Baselines** | Raw pixels, eigenfaces, and contrastive loss head-to-head |
| **Playground** | Every knob, what it measurably does, and exercises |

## Why the numbers are trustworthy

- **Split by identity.** Splitting images randomly would put the same person in both halves and
  measure memorisation instead of recognition.
- **No threshold tuning on test.** It is chosen on training identities, then frozen.
- **Baselines are tuned, the model is not.** Eigenfaces gets four configurations and is quoted at its
  best. That handicap is deliberate — it is the only way the comparison means anything.
