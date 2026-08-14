"""Vision-backbone ablation study for Siamese face recognition on LFW.

Four experiments (see EXPERIMENTS below) that vary the vision backbone and the
initialisation / training regime, and measure the quality of the resulting
face-embedding space on 300 identities never seen during training. All runs use
InfoNCE; the cross-entropy head remains implemented but is not registered.

Shared components (identity split, positive-pair sampler, InfoNCE, evaluation
helpers) are ported from ../siamese_face_recognition.ipynb.

Usage
-----
    python ablation_study.py --exp baseline_scratch      # one experiment
    python ablation_study.py --all                       # all four, sequentially
    python ablation_study.py --aggregate                 # rebuild summary outputs
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# ---------------------------------------------------------------------------
# 1. Knobs
# ---------------------------------------------------------------------------

EPOCHS = 50
BATCH_SIZE = 256
PAIRS_PER_EPOCH = 20000
TEMPERATURE = 0.02
EMB_DIM = 128
SEED = 0
N_TEST_IDS = 300
AUGMENT = "strong"
NUM_WORKERS = 8

MIN_FACES = 2
SLICE = (slice(61, 189), slice(61, 189))

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

CLIP_ID = "openai/clip-vit-base-patch16"
DINOV3_ID = "facebook/dinov3-vitb16-pretrain-lvd1689m"

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# 2. Experiment registry
# ---------------------------------------------------------------------------
# `build` is the name of a builder function defined in §6; `meta` is descriptive
# information reproduced in the final comparison table.

EXPERIMENTS = {
    "baseline_scratch": dict(
        build="build_baseline", data="gray", loss="infonce", lr=1e-3,
        meta=dict(backbone="EmbeddingNet (VGG-style CNN)", init="random",
                  trained="everything", input="64x64 gray")),
    "resnet18_finetune": dict(
        build="build_resnet18_finetune", data="color", loss="infonce", lr=1e-4,
        meta=dict(backbone="ResNet18", init="ImageNet",
                  trained="everything", input="224x224 RGB")),
    "clip_frozen_infonce": dict(
        build="build_clip_frozen_infonce", data="color", loss="infonce", lr=1e-3,
        meta=dict(backbone="CLIP ViT-B/16", init="CLIP (frozen)",
                  trained="MLP head", input="224x224 RGB")),
    "dinov3_frozen_infonce": dict(
        build="build_dinov3_frozen_infonce", data="color", loss="infonce", lr=1e-3,
        meta=dict(backbone="DINOv3 ViT-B/16", init="DINOv3 (frozen)",
                  trained="MLP head", input="224x224 RGB")),
}


# ---------------------------------------------------------------------------
# 3. Data
# ---------------------------------------------------------------------------

def load_lfw(kind):
    """kind='gray' -> (N,64,64) float32 in [0,1]; kind='color' -> (N,3,128,128).

    Both fetches must yield the same images in the same order (the identity
    split below is derived from one and applied to both).
    """
    from sklearn.datasets import fetch_lfw_people

    common = dict(min_faces_per_person=MIN_FACES, funneled=True, slice_=SLICE)
    gray = fetch_lfw_people(resize=0.5, color=False, **common)
    if kind == "gray":
        X = gray.images.astype(np.float32)
        return X, gray.target.astype(np.int64), gray.target_names

    color = fetch_lfw_people(resize=1.0, color=True, **common)
    if not np.array_equal(gray.target, color.target):
        raise SystemExit(
            "ABORT: the gray and color LFW fetches disagree on image order/labels; "
            "the identity split would differ between experiments.")
    X = color.images.astype(np.float32).transpose(0, 3, 1, 2)  # (N,3,128,128)
    return np.ascontiguousarray(X), color.target.astype(np.int64), color.target_names


def identity_split(X, labels):
    """Hold out N_TEST_IDS whole identities. Byte-identical to the notebook."""
    ids = np.unique(labels)
    rng = np.random.default_rng(SEED)
    shuffled = ids.copy()
    rng.shuffle(shuffled)
    test_ids = shuffled[:N_TEST_IDS]

    te_mask = np.isin(labels, test_ids)
    X_tr, y_tr = X[~te_mask], labels[~te_mask]
    X_te, y_te = X[te_mask], labels[te_mask]
    assert set(np.unique(y_tr)).isdisjoint(set(np.unique(y_te))), \
        "identity leak between train and test!"
    print(f"TRAIN : {len(X_tr):5d} images / {len(np.unique(y_tr))} identities", flush=True)
    print(f"TEST  : {len(X_te):5d} images / {len(np.unique(y_te))} identities (unseen)", flush=True)
    return X_tr, y_tr, X_te, y_te


def build_augment(strength):
    """Random photometric/geometric jitter, applied to each image of a pair independently."""
    from torchvision.transforms import v2

    if strength == "none":
        return None
    if strength == "mild":
        return v2.Compose([
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomAffine(degrees=8, translate=(0.06, 0.06), scale=(0.94, 1.06)),
        ])
    if strength == "strong":
        return v2.Compose([
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomAffine(degrees=12, translate=(0.10, 0.10), scale=(0.88, 1.12), shear=6),
            v2.ColorJitter(brightness=0.3, contrast=0.3),
        ])
    raise ValueError(strength)


class PositivePairs(Dataset):
    """Samples (imgA, imgB, identity): two DIFFERENT photos of the SAME person.

    Identities are sampled uniformly over PEOPLE, not images, so Bush's 530
    photos don't drown out the median person's 3. Accepts both (N,H,W) gray and
    (N,3,H,W) color arrays; items are always channel-first float32 in [0,1].
    """

    def __init__(self, X, y, n_pairs, augment=None, seed=0):
        self.X, self.y, self.n_pairs, self.augment = X, y, n_pairs, augment
        self.ids = np.unique(y)
        self.by_id = {i: np.where(y == i)[0] for i in self.ids}
        self.base_seed = seed
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.n_pairs

    def _get(self, i):
        img = torch.from_numpy(self.X[i])
        return img.unsqueeze(0) if img.ndim == 2 else img

    def __getitem__(self, idx):
        pid = self.rng.choice(self.ids)
        a, b = self.rng.choice(self.by_id[pid], size=2, replace=False)
        imgA, imgB = self._get(a), self._get(b)
        if self.augment is not None:
            imgA, imgB = self.augment(imgA), self.augment(imgB)
        return imgA, imgB, torch.tensor(int(pid))


def worker_init_fn(worker_id):
    """Give every dataloader worker its own RNG stream.

    Without this, all workers fork the same generator state and produce
    identical pair-selection streams (batches duplicated in groups of
    num_workers).
    """
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(info.dataset.base_seed + 1000 * (worker_id + 1))


# ---------------------------------------------------------------------------
# 4. Losses
# ---------------------------------------------------------------------------

def info_nce_loss(za, zb, ids, temperature=TEMPERATURE):
    """za, zb: (B,D) unit-norm embeddings of matched positive pairs. ids: (B,) labels."""
    B = za.size(0)
    logits = za @ zb.t() / temperature
    target = torch.arange(B, device=za.device)

    # mask FALSE negatives: the same person appearing in two different rows
    same_person = ids[:, None] == ids[None, :]
    false_neg = same_person & ~torch.eye(B, dtype=torch.bool, device=za.device)
    logits = logits.masked_fill(false_neg, float("-inf"))

    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.t(), target))


def cls_loss(logits_a, logits_b, cls):
    return 0.5 * (F.cross_entropy(logits_a, cls) + F.cross_entropy(logits_b, cls))


# ---------------------------------------------------------------------------
# 5. Models
# ---------------------------------------------------------------------------

class Preprocess(nn.Module):
    """Resize + normalize a [0,1] source-resolution batch, on-GPU."""

    def __init__(self, size=None, mean=None, std=None):
        super().__init__()
        self.size = size
        if mean is None:
            self.register_buffer("mean", None)
            self.register_buffer("std", None)
        else:
            self.register_buffer("mean", torch.tensor(mean).view(1, -1, 1, 1))
            self.register_buffer("std", torch.tensor(std).view(1, -1, 1, 1))

    def forward(self, x):
        if self.size is not None and x.shape[-1] != self.size:
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear",
                              align_corners=False)
        if self.mean is not None:
            x = (x - self.mean) / self.std
        return x


class EmbeddingNet(nn.Module):
    """Face image (1,64,64) -> unit-length embedding (EMB_DIM,). Notebook baseline."""

    def __init__(self, emb_dim=EMB_DIM, width=48, blocks=4, dropout=0.3, img_size=64):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        layers, cin = [], 1
        for i in range(blocks):
            cout = width * (2 ** i)
            layers.append(block(cin, cout))
            cin = cout
        self.features = nn.Sequential(*layers)

        spatial = img_size // (2 ** blocks)
        self.head = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout), nn.Linear(cin * spatial * spatial, emb_dim),
        )

    def forward(self, x):
        return F.normalize(self.head(self.features(x)), p=2, dim=1)


class TrainableNet(nn.Module):
    """Preprocessing + a fully trainable backbone whose output is L2-normalized."""

    def __init__(self, pre, net):
        super().__init__()
        self.pre, self.net = pre, net

    def forward(self, x):
        return F.normalize(self.net(self.pre(x)), p=2, dim=1)

    def forward_train(self, x):
        return self.forward(x), None

    def trainable_module(self):
        return self


class TrainableClsNet(nn.Module):
    """Preprocessing + a fully trainable trunk + the CLS head.

    Mirrors FrozenBackboneNet's cls head so the only difference from the
    corresponding InfoNCE run is the training signal: the evaluated embedding is
    the normalized PRE-ReLU output of fc1, and fc2's logits feed the loss only.
    """

    def __init__(self, pre, trunk, feat_dim, n_classes, emb_dim=EMB_DIM):
        super().__init__()
        self.pre, self.trunk = pre, trunk
        self.fc1 = nn.Linear(feat_dim, emb_dim)
        self.fc2 = nn.Linear(emb_dim, n_classes)

    def forward(self, x):
        return F.normalize(self.fc1(self.trunk(self.pre(x))), p=2, dim=1)

    def forward_train(self, x):
        h = self.fc1(self.trunk(self.pre(x)))
        return F.normalize(h, p=2, dim=1), self.fc2(F.relu(h))

    def trainable_module(self):
        return self


class ResNetFeatures(nn.Module):
    """Frozen ImageNet ResNet18 trunk -> 512-d features."""

    def __init__(self):
        super().__init__()
        import torchvision.models as tvm
        m = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
        m.fc = nn.Identity()
        self.m = m
        self.feat_dim = 512

    def forward(self, x):
        return self.m(x)


class CLIPFeatures(nn.Module):
    """Frozen CLIP ViT-B/16 vision tower -> 512-d projected image embeddings."""

    def __init__(self):
        super().__init__()
        from transformers import CLIPVisionModelWithProjection
        self.m = CLIPVisionModelWithProjection.from_pretrained(CLIP_ID)
        self.feat_dim = self.m.config.projection_dim

    def forward(self, x):
        return self.m(pixel_values=x).image_embeds


class DINOv3Features(nn.Module):
    """Frozen DINOv3 ViT-B/16 -> 768-d mean of the patch tokens.

    Patch-mean rather than the CLS token: measured on raw features (no head,
    no training) it is worth +0.12 rank-1 over CLS here (0.434 vs 0.314), which
    matches DINOv3's strength living in its patch tokens. The leading
    1 + num_register_tokens positions (CLS + registers) are skipped.
    """

    def __init__(self):
        super().__init__()
        from transformers import AutoModel
        self.m = AutoModel.from_pretrained(DINOV3_ID)
        self.feat_dim = self.m.config.hidden_size
        self.patch_start = 1 + getattr(self.m.config, "num_register_tokens", 0)

    def forward(self, x):
        out = self.m(pixel_values=x)
        return out.last_hidden_state[:, self.patch_start:].mean(1)


class FrozenBackboneNet(nn.Module):
    """Frozen feature extractor + a small trainable head.

    head_type='infonce': Linear(feat,512) -> ReLU -> Linear(512,128), normalized.
    head_type='cls'    : Linear(feat,128) -> ReLU -> Linear(128,n_classes);
                         the evaluated embedding is the normalized PRE-ReLU
                         output of the first layer.
    """

    def __init__(self, pre, extractor, head_type, n_classes=None, emb_dim=EMB_DIM):
        super().__init__()
        self.pre, self.extractor, self.head_type = pre, extractor, head_type
        self.extractor.requires_grad_(False)
        self.extractor.eval()

        d = extractor.feat_dim
        if head_type == "infonce":
            self.head = nn.Sequential(nn.Linear(d, 512), nn.ReLU(inplace=True),
                                      nn.Linear(512, emb_dim))
        elif head_type == "cls":
            self.fc1 = nn.Linear(d, emb_dim)
            self.fc2 = nn.Linear(emb_dim, n_classes)
        else:
            raise ValueError(head_type)

    def train(self, mode=True):
        super().train(mode)
        self.extractor.eval()  # frozen: BN/statistics never update
        return self

    def features(self, x):
        with torch.no_grad():
            x = self.pre(x)
            if x.is_cuda:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    f = self.extractor(x)
            else:
                f = self.extractor(x)
        return f.float()

    def forward(self, x):
        f = self.features(x)
        z = self.head(f) if self.head_type == "infonce" else self.fc1(f)
        return F.normalize(z, p=2, dim=1)

    def forward_train(self, x):
        f = self.features(x)
        if self.head_type == "infonce":
            return F.normalize(self.head(f), p=2, dim=1), None
        h = self.fc1(f)
        return F.normalize(h, p=2, dim=1), self.fc2(F.relu(h))

    def trainable_module(self):
        if self.head_type == "infonce":
            return self.head
        return nn.ModuleDict(dict(fc1=self.fc1, fc2=self.fc2))


# ---------------------------------------------------------------------------
# 6. Model builders (one per registry entry)
# ---------------------------------------------------------------------------

def _resnet18(weights):
    import torchvision.models as tvm
    m = tvm.resnet18(weights=weights)
    m.fc = nn.Linear(512, EMB_DIM)
    return m


def build_baseline(n_classes):
    return TrainableNet(Preprocess(), EmbeddingNet())


# Not in EXPERIMENTS (removed from the study); re-add a registry entry to bring it back.
def build_resnet18_scratch(n_classes):
    return TrainableNet(Preprocess(mean=IMAGENET_MEAN, std=IMAGENET_STD), _resnet18(None))


def build_resnet18_finetune(n_classes):
    import torchvision.models as tvm
    return TrainableNet(Preprocess(224, IMAGENET_MEAN, IMAGENET_STD),
                        _resnet18(tvm.ResNet18_Weights.IMAGENET1K_V1))


def build_resnet18_finetune_cls(n_classes):
    import torchvision.models as tvm
    trunk = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
    trunk.fc = nn.Identity()
    return TrainableClsNet(Preprocess(224, IMAGENET_MEAN, IMAGENET_STD),
                           trunk, 512, n_classes)


def _frozen(extractor_cls, mean, std, head_type, n_classes):
    return FrozenBackboneNet(Preprocess(224, mean, std), extractor_cls(),
                             head_type, n_classes)


# The two frozen-ResNet18 builders below are not in EXPERIMENTS (removed from the
# study); re-add a registry entry to bring either back.
def build_resnet18_frozen_infonce(n):
    return _frozen(ResNetFeatures, IMAGENET_MEAN, IMAGENET_STD, "infonce", n)


def build_resnet18_frozen_cls(n):
    return _frozen(ResNetFeatures, IMAGENET_MEAN, IMAGENET_STD, "cls", n)


def build_clip_frozen_infonce(n):
    return _frozen(CLIPFeatures, CLIP_MEAN, CLIP_STD, "infonce", n)


def build_clip_frozen_cls(n):
    return _frozen(CLIPFeatures, CLIP_MEAN, CLIP_STD, "cls", n)


def build_dinov3_frozen_infonce(n):
    return _frozen(DINOv3Features, IMAGENET_MEAN, IMAGENET_STD, "infonce", n)


def build_dinov3_frozen_cls(n):
    return _frozen(DINOv3Features, IMAGENET_MEAN, IMAGENET_STD, "cls", n)


# ---------------------------------------------------------------------------
# 7. Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def embed_all(net, X, batch=256):
    """Embed raw (un-augmented) images -> (N, EMB_DIM) CPU tensor."""
    was_training = net.training
    net.eval()
    out = []
    for i in range(0, len(X), batch):
        chunk = torch.from_numpy(X[i:i + batch])
        if chunk.ndim == 3:
            chunk = chunk.unsqueeze(1)
        out.append(net(chunk.to(device)).float().cpu())
    if was_training:
        net.train()
    return torch.cat(out)


def make_pair_index(y, n_pairs, seed=0):
    """Fixed evaluation pairs: 50% same-person, 50% different. -> (idxA, idxB, target)."""
    rng = np.random.default_rng(seed)
    uids = np.unique(y)
    by_id = {i: np.where(y == i)[0] for i in uids}
    eligible = [i for i in uids if len(by_id[i]) >= 2]
    A, Bi, T = [], [], []
    for k in range(n_pairs):
        if k % 2 == 0:
            p = rng.choice(eligible)
            a, b = rng.choice(by_id[p], 2, replace=False)
            t = 1.0
        else:
            p1, p2 = rng.choice(uids, 2, replace=False)
            a, b = rng.choice(by_id[p1]), rng.choice(by_id[p2])
            t = 0.0
        A.append(a); Bi.append(b); T.append(t)
    return np.array(A), np.array(Bi), np.array(T, dtype=np.float32)


def pair_distances(net, X, idxA, idxB):
    Z = embed_all(net, X)
    return (Z[idxA] - Z[idxB]).norm(dim=1).numpy()


def split_gallery_query(y, k=1, seed=SEED):
    """k enrolment photos per identity, the rest become queries."""
    rng = np.random.default_rng(seed)
    g, q = [], []
    for pid in np.unique(y):
        rows = np.where(y == pid)[0].copy()
        rng.shuffle(rows)
        if len(rows) <= k:
            continue
        g += list(rows[:k]); q += list(rows[k:])
    return np.array(g), np.array(q)


def identify(net, X, y, k=1, seed=SEED, ranks=(1, 5)):
    g_idx, q_idx = split_gallery_query(y, k, seed)
    Zg, Zq = embed_all(net, X[g_idx]), embed_all(net, X[q_idx])
    D = torch.cdist(Zq, Zg)
    order = D.argsort(dim=1).numpy()
    gal_lab, qry_lab = y[g_idx], y[q_idx]
    out = {}
    for r in ranks:
        hit = (gal_lab[order[:, :r]] == qry_lab[:, None]).any(axis=1)
        out[f"rank{r}"] = float(hit.mean())
    out["n_gallery_ids"] = int(len(np.unique(gal_lab)))
    out["n_queries"] = int(len(q_idx))
    return out


def eer_from_scores(t, s):
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(t, s)
    i = int(np.nanargmin(np.abs((1 - tpr) - fpr)))
    return float(fpr[i])


def tsne_identities(y_te):
    """The 8 most-photographed test identities — the same set for every experiment."""
    u, c = np.unique(y_te, return_counts=True)
    return u[np.argsort(-c)][:8]


def save_tsne(exp_id, Z_te, y_te, names, auc, rank1):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE

    pick = tsne_identities(y_te)
    mask = np.isin(y_te, pick)
    Z = Z_te[mask]
    lab = y_te[mask]
    coords = TSNE(n_components=2, perplexity=15, init="pca",
                  random_state=0).fit_transform(Z.astype(np.float64))
    np.save(RESULTS / f"{exp_id}_tsne.npy", coords)
    np.save(RESULTS / f"{exp_id}_tsne_labels.npy", lab)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    cmap = plt.get_cmap("tab10")
    for j, pid in enumerate(pick):
        m = lab == pid
        ax.scatter(coords[m, 0], coords[m, 1], s=18, color=cmap(j),
                   label=names[pid], alpha=0.85)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"{exp_id}\nAUC {auc:.4f} | rank-1 {rank1:.3f}", fontsize=10)
    ax.legend(fontsize=7, loc="best", framealpha=0.8)
    fig.tight_layout()
    fig.savefig(RESULTS / f"{exp_id}_tsne.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 8. Single-experiment runner
# ---------------------------------------------------------------------------

def run_experiment(exp_id, epochs=EPOCHS, pairs=PAIRS_PER_EPOCH, workers=NUM_WORKERS):
    from sklearn.metrics import roc_auc_score

    cfg = EXPERIMENTS[exp_id]
    RESULTS.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print(f"=== {exp_id} === device {device} "
          f"({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})", flush=True)

    X, labels, names = load_lfw(cfg["data"])
    X_tr, y_tr, X_te, y_te = identity_split(X, labels)

    uniq_tr, cls_index = np.unique(y_tr, return_inverse=True)
    n_classes = len(uniq_tr)
    cls_of_id = {int(pid): i for i, pid in enumerate(uniq_tr)}

    train_ds = PositivePairs(X_tr, y_tr, pairs, build_augment(AUGMENT), seed=SEED)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, num_workers=workers,
                              persistent_workers=workers > 0, drop_last=True,
                              pin_memory=True,
                              worker_init_fn=worker_init_fn if workers > 0 else None)

    net = globals()[cfg["build"]](n_classes).to(device)
    trainable = [p for p in net.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    print(f"trainable parameters: {n_trainable:,}", flush=True)

    opt = torch.optim.Adam(trainable, lr=cfg["lr"], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)

    # id -> contiguous class index, as a lookup tensor for the cls loss
    lut = torch.full((int(labels.max()) + 1,), -1, dtype=torch.long)
    for pid, c in cls_of_id.items():
        lut[pid] = c
    lut = lut.to(device)

    teA, teB, teT = make_pair_index(y_te, 8192, seed=321)
    history = []
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        net.train()
        running, nb = 0.0, 0
        for imgA, imgB, ids in train_loader:
            imgA = imgA.to(device, non_blocking=True)
            imgB = imgB.to(device, non_blocking=True)
            ids = ids.to(device, non_blocking=True)

            za, la = net.forward_train(imgA)   # SHARED weights, applied twice = "Siamese"
            zb, lb = net.forward_train(imgB)
            if cfg["loss"] == "infonce":
                loss = info_nce_loss(za, zb, ids)
            else:
                loss = cls_loss(la, lb, lut[ids])

            opt.zero_grad()
            loss.backward()
            opt.step()
            running += loss.item(); nb += 1
        sched.step()

        d = pair_distances(net, X_te, teA, teB)
        pos, neg = float(d[teT == 1].mean()), float(d[teT == 0].mean())
        auc = float(roc_auc_score(teT, -d))
        history.append(dict(epoch=epoch, loss=running / nb, pos=pos, neg=neg,
                            gap=neg - pos, auc=auc))
        print(f"epoch {epoch:3d} | loss {running / nb:.4f} | unseen ids: same {pos:.3f}  "
              f"diff {neg:.3f}  gap {neg - pos:+.3f}  AUC {auc:.4f}", flush=True)

    train_seconds = time.time() - t0
    print(f"trained in {train_seconds:.0f}s", flush=True)

    # ---- final evaluation on the 300 unseen identities ----
    d = pair_distances(net, X_te, teA, teB)
    auc = float(roc_auc_score(teT, -d))
    eer = eer_from_scores(teT, -d)
    ident = identify(net, X_te, y_te, k=1, seed=SEED)

    Z_te = embed_all(net, X_te).numpy()
    norms = np.linalg.norm(Z_te, axis=1)
    print(f"embedding norms: min {norms.min():.4f} max {norms.max():.4f}", flush=True)
    np.save(RESULTS / f"{exp_id}_test_emb.npy", Z_te)
    np.save(RESULTS / f"{exp_id}_test_labels.npy", y_te)

    save_tsne(exp_id, Z_te, y_te, names, auc, ident["rank1"])
    torch.save(net.trainable_module().state_dict(), RESULTS / f"{exp_id}.pt")

    result = dict(
        experiment=exp_id,
        config=dict(loss=cfg["loss"], lr=cfg["lr"], epochs=epochs,
                    pairs_per_epoch=pairs, batch_size=BATCH_SIZE,
                    temperature=TEMPERATURE, emb_dim=EMB_DIM, seed=SEED,
                    augment=AUGMENT, **cfg["meta"]),
        auc=auc, eer=eer, rank1=ident["rank1"], rank5=ident["rank5"],
        n_gallery_ids=ident["n_gallery_ids"], n_queries=ident["n_queries"],
        n_params_trainable=int(n_trainable),
        train_seconds=round(train_seconds, 1),
        history=history,
    )
    with open(RESULTS / f"{exp_id}.json", "w") as f:
        json.dump(result, f, indent=2)

    print(f"FINAL {exp_id}: AUC {auc:.4f} | EER {eer:.4f} | "
          f"rank-1 {ident['rank1']:.4f} | rank-5 {ident['rank5']:.4f} "
          f"({ident['n_gallery_ids']} unseen ids, {ident['n_queries']} queries)", flush=True)
    return result


# ---------------------------------------------------------------------------
# 9. Aggregation
# ---------------------------------------------------------------------------

def load_results():
    out = []
    for exp_id in EXPERIMENTS:
        p = RESULTS / f"{exp_id}.json"
        if p.exists():
            out.append(json.load(open(p)))
    return out


def fmt_params(n):
    return f"{n / 1e6:.2f}M" if n >= 1e6 else f"{n / 1e3:.0f}K"


def aggregate():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    RESULTS.mkdir(exist_ok=True)
    res = load_results()
    if not res:
        print("no results to aggregate", flush=True)
        return

    # ---- 1. comparison table ----
    cols = ["experiment", "backbone", "init", "trained", "loss", "AUC", "EER",
            "rank-1", "rank-5", "trainable params", "train time (s)"]
    rows = []
    for r in res:
        c = r["config"]
        rows.append([r["experiment"], c["backbone"], c["init"], c["trained"],
                     c["loss"], f"{r['auc']:.4f}", f"{r['eer']:.4f}",
                     f"{r['rank1']:.4f}", f"{r['rank5']:.4f}",
                     fmt_params(r["n_params_trainable"]), f"{r['train_seconds']:.0f}"])

    md = ["| " + " | ".join(cols) + " |",
          "|" + "|".join(["---"] * len(cols)) + "|"]
    md += ["| " + " | ".join(row) + " |" for row in rows]
    md.append("")
    md.append("Chance rank-1 over 300 unseen identities = 1/300 ≈ 0.33%. "
              "All metrics are on the 300 held-out identities only.")
    md.append("")
    md.append("Caveat: CLIP/DINOv3 were pretrained on web-scale data that may include "
              "LFW-adjacent celebrity photos, so \"unseen identities\" is strictly true "
              "only for the from-scratch runs. Input resolution/color also differ per row "
              "by design, so backbone and input quality are confounded.")
    table_md = "\n".join(md)
    (RESULTS / "comparison.md").write_text(table_md + "\n")
    print(table_md, flush=True)

    with open(RESULTS / "comparison.csv", "w") as f:
        f.write(",".join(cols) + "\n")
        for row in rows:
            f.write(",".join('"' + c + '"' for c in row) + "\n")

    # ---- 2. bar chart ----
    family_color = {"EmbeddingNet (VGG-style CNN)": "tab:gray", "ResNet18": "tab:blue",
                    "CLIP ViT-B/16": "tab:orange", "DINOv3 ViT-B/16": "tab:green"}
    labels_ = [r["experiment"] for r in res][::-1]
    colors = [family_color.get(r["config"]["backbone"], "tab:purple") for r in res][::-1]

    fig, axes = plt.subplots(1, 2, figsize=(13, 0.55 * len(res) + 2.5))
    for ax, key, title in ((axes[0], "auc", "Verification AUC (unseen ids)"),
                           (axes[1], "rank1", "One-shot rank-1 (300 unseen ids)")):
        vals = [r[key] for r in res][::-1]
        bars = ax.barh(labels_, vals, color=colors)
        for b, v in zip(bars, vals):
            ax.text(b.get_width() + 0.008, b.get_y() + b.get_height() / 2,
                    f"{v:.3f}", va="center", fontsize=8)
        ax.set_xlim(0, max(1.0, max(vals) * 1.15))
        ax.set_title(title)
        ax.grid(alpha=0.3, axis="x")
        ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "comparison.png", dpi=150)
    plt.close(fig)

    # ---- 3. t-SNE grid ----
    names = None
    panels = [r for r in res if (RESULTS / f"{r['experiment']}_tsne.npy").exists()]
    if panels:
        _, _, names = load_lfw("gray")
        pick = np.load(RESULTS / f"{panels[0]['experiment']}_tsne_labels.npy")
        pick = np.unique(pick)
        cmap = plt.get_cmap("tab10")
        cmap_of = {pid: cmap(i) for i, pid in enumerate(sorted(pick))}

        n = len(panels)
        ncol = 3
        nrow = int(np.ceil(n / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.8 * nrow))
        axes = np.atleast_1d(axes).ravel()
        for ax, r in zip(axes, panels):
            e = r["experiment"]
            coords = np.load(RESULTS / f"{e}_tsne.npy")
            lab = np.load(RESULTS / f"{e}_tsne_labels.npy")
            for pid in sorted(np.unique(lab)):
                m = lab == pid
                ax.scatter(coords[m, 0], coords[m, 1], s=12,
                           color=cmap_of.get(pid, "black"), alpha=0.85)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{e}\nAUC {r['auc']:.3f} | rank-1 {r['rank1']:.3f}", fontsize=9)
        for ax in axes[len(panels):]:
            ax.axis("off")
        handles = [plt.Line2D([], [], marker="o", ls="", color=cmap_of[pid],
                              label=names[pid]) for pid in sorted(pick)]
        fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8,
                   frameon=False)
        fig.suptitle("t-SNE of test-set embeddings — 8 most-photographed unseen identities",
                     fontsize=12)
        fig.tight_layout(rect=(0, 0.07, 1, 0.97))
        fig.savefig(RESULTS / "tsne_grid.png", dpi=150)
        plt.close(fig)

    # ---- 4. AUC-vs-epoch overlay ----
    fig, ax = plt.subplots(figsize=(8, 5))
    for r in res:
        h = r["history"]
        ax.plot([e["epoch"] for e in h], [e["auc"] for e in h],
                label=r["experiment"], lw=1.6)
    ax.set_xlabel("epoch"); ax.set_ylabel("verification AUC (unseen ids)")
    ax.set_title("Convergence: verification AUC per epoch")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "auc_curves.png", dpi=150)
    plt.close(fig)

    print(f"\nwrote {RESULTS}/comparison.{{md,csv,png}}, tsne_grid.png, auc_curves.png",
          flush=True)


# ---------------------------------------------------------------------------
# 10. Orchestrator
# ---------------------------------------------------------------------------

def run_all(args):
    RESULTS.mkdir(exist_ok=True)
    failed = []
    for exp_id in EXPERIMENTS:
        out_json = RESULTS / f"{exp_id}.json"
        if args.skip_done and out_json.exists():
            print(f"[skip] {exp_id} (results exist)", flush=True)
            continue

        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu))
        cmd = [sys.executable, str(Path(__file__).resolve()), "--exp", exp_id,
               "--epochs", str(args.epochs), "--pairs", str(args.pairs),
               "--workers", str(args.workers)]
        log_path = RESULTS / f"{exp_id}.log"
        print(f"[start] {exp_id} on GPU {args.gpu} -> {log_path}", flush=True)
        t0 = time.time()
        with open(log_path, "w") as log:
            rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        dt = time.time() - t0

        if rc == 0 and out_json.exists():
            r = json.load(open(out_json))
            print(f"[done ] {exp_id} in {dt / 60:.1f} min | AUC {r['auc']:.4f} | "
                  f"rank-1 {r['rank1']:.4f}", flush=True)
        else:
            failed.append(exp_id)
            print(f"[FAIL ] {exp_id} (exit {rc}) after {dt / 60:.1f} min — see {log_path}",
                  flush=True)

    aggregate()
    if failed:
        print(f"\nFAILED: {', '.join(failed)}", flush=True)
        return 1
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--exp", choices=list(EXPERIMENTS), help="run a single experiment")
    g.add_argument("--all", action="store_true", help="run all experiments sequentially")
    g.add_argument("--aggregate", action="store_true", help="rebuild summary outputs only")
    p.add_argument("--gpu", type=int, default=2, help="GPU index for --all (default 2)")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--pairs", type=int, default=PAIRS_PER_EPOCH)
    p.add_argument("--workers", type=int, default=NUM_WORKERS)
    p.add_argument("--no-skip-done", dest="skip_done", action="store_false",
                   help="re-run experiments whose results already exist")
    args = p.parse_args()

    if args.aggregate:
        aggregate()
        return 0
    if args.all:
        return run_all(args)
    run_experiment(args.exp, epochs=args.epochs, pairs=args.pairs, workers=args.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
