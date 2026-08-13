# Siamese Networks + InfoNCE for Face Recognition

A minimal, single-file, hackable walkthrough of metric learning for face recognition.
Everything lives in one notebook: `siamese_face_recognition.ipynb`.

Instead of training a classifier over a fixed set of people, we learn an **embedding** in which
distance means identity. That makes recognising a *new* person free: embed one photo, append the
vector, done — no retraining, no output layer to reshape.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Then open `siamese_face_recognition.ipynb` and run top to bottom (~6 min, of which ~2 min is
training). The first run downloads LFW (~200 MB) and caches it in `~/scikit_learn_data`.

`requirements.txt` points at the CUDA 12.8 PyTorch index (needed for Blackwell / sm_120 GPUs).
On a CPU-only machine, drop the `--extra-index-url` line and the plain PyPI wheels work fine.

## What it covers

1. **LFW**, 9,164 faces / 1,680 identities, split **by identity** — 1,380 to train on,
   **300 the model never sees**. Every reported number is on unseen identities.
2. A **positive-pair sampler** — InfoNCE needs no labelled negatives, because in a batch of `B`
   positive pairs every off-diagonal combination is already a different person.
3. A small VGG-style **embedding CNN**, L2-normalised onto the unit sphere.
4. **InfoNCE loss** in ten lines: cross-entropy over the `B x B` cosine-similarity matrix with the
   diagonal as the correct class — including the false-negative masking most tutorials skip.
5. **Verification**: threshold chosen on training identities, then frozen and applied to unseen ones.
   Distance histograms, ROC/AUC, EER, and a look at the most confident mistakes.
6. **One-shot identification**: enrol one photo each of 300 unseen people, identify the rest by
   nearest neighbour.
7. **Baselines and ablations**: raw pixels, PCA/eigenfaces, and a head-to-head against classic
   contrastive loss on identical data and schedule.
8. A **playground** section: every knob, what it measurably does, and exercises.

## Results

On the 300 held-out identities, with the shipped defaults (~2 min training):

| method | verification AUC | one-shot rank-1 |
|---|---|---|
| raw pixels (no learning) | 0.649 | 5.1% |
| PCA / eigenfaces (best of 4 configs) | 0.654 | 7.3% |
| contrastive loss | 0.935 | 13.2% |
| **Siamese + InfoNCE** | **0.982** | **50.1%** |

One-shot rank-1 is a 300-way problem, so chance is 0.33% — the trained embedding is ~150x chance.
Rank-5 is 74.1%, EER 6.5%. With 3 enrolment photos per person instead of 1, rank-1 reaches 73.4%.

## Two findings worth reading the notebook for

**The widely-copied `temperature = 0.07` default is wrong here.** Sweeping it shows a plateau
between 0.01 and 0.03 and a clear decline after, so the default here is 0.02. AUC and one-shot
accuracy also peak at *different* temperatures, which is a caution against tuning to one metric.

**Temperature and batch size do not compose.** Batch 512 clearly beat 256 at `t=0.07`
(49.8% vs 47.8%), but at `t=0.03` it was no better (49.0% vs 50.3%). Both knobs control how hard the
loss leans on hard negatives, so their gains overlap instead of adding.

Sweep numbers are single-seed — treat sub-1-point differences as noise.

## Notes on methodology

* The train/test split is on **identity**, never on images. Splitting images randomly would put the
  same person in both halves and measure memorisation instead of recognition.
* The verification threshold is tuned on **training** identities only, then frozen. The gap between
  validation and test accuracy is a direct measurement of overfitting to identity.
* The eigenfaces baseline is given four configurations and quoted at its best, while the Siamese
  model gets no test-set tuning. That double standard is deliberate — it cuts against the headline
  result, which is the only way the comparison means anything.
