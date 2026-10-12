"""N3 of the 95b push: a mask-guided two-stream CNN (``docs/method/12_experiments_95b.md`` §6).

Inputs are a 6-channel uint8 tensor: the RGB image exactly as the CNN members see it
(``load_square``, 224 px) and the AniFA head mask (``canonical.head_mask`` on the original
image, optionally dilated, padded to square with zeros, nearest-neighbour resized, 0/255,
replicated to 3 channels). Geometric augmentation is applied to both jointly; colour jitter to
the image only. Two ImageNet ResNet-18 streams; the mask stream's layer2 and layer3 outputs
are added to the image stream's (mid-level fusion); the two pooled feature vectors are
concatenated, then dropout and a linear head. Prediction = mean softmax over the 8 dihedral
views, applied jointly to image and mask.

Training is the members' two-stage loop (``training.finetune.fit_finetune``) with a longer
budget (audit A3) and the members' early-stopping split formula, so the held-out split is the
one every CNN member of the fold shares.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from scipy import ndimage
from sklearn.model_selection import train_test_split
from torch import nn
from torchvision.transforms import v2

from spermtriage.config import TrainConfig, load_dataset_spec, project_root
from spermtriage.data.images import load_square, read_rgb
from spermtriage.data.integrity import load_manifest
from spermtriage.data.torchdata import RandomRot90
from spermtriage.method.canonical import head_mask
from spermtriage.method.features import MASK_DILATION
from spermtriage.method.folds import fold_hash, load_splits, table_from_splits
from spermtriage.method.gpu92 import DeadlineReachedError, d4_views
from spermtriage.method.leakage import near_duplicate_pairs, purge_train
from spermtriage.repro import git_commit, seed_everything
from spermtriage.training.finetune import fit_finetune, predict_logits

log = logging.getLogger(__name__)

NAME = "mask2s"
N3_CFG = TrainConfig(
    batch_size=32,
    warmup_epochs=3,
    warmup_lr=1e-3,
    max_epochs=50,
    lr=1e-4,
    weight_decay=1e-4,
    patience=10,
    min_epochs=10,
    dropout=0.2,
)
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


# --------------------------------------------------------------------------- inputs
def square_mask(img: np.ndarray, size: int, dilate: bool) -> np.ndarray:
    """``size x size`` uint8 0/255 head mask aligned with ``load_square(img)``: the same
    padding geometry (zeros instead of edge replication) and nearest-neighbour resizing."""
    mask = head_mask(img)
    if dilate and mask.any():
        r = max(1, round(MASK_DILATION * min(img.shape[:2])))
        yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
        mask = ndimage.binary_dilation(mask, structure=xx**2 + yy**2 <= r * r)
    h, w = mask.shape
    d = abs(h - w)
    before, after = d // 2, d - d // 2
    pad = ((before, after), (0, 0)) if h < w else ((0, 0), (before, after))
    sq = np.pad(mask.astype(np.uint8) * 255, pad, mode="constant")
    if sq.shape[0] != size:
        sq = np.asarray(Image.fromarray(sq).resize((size, size), Image.Resampling.NEAREST))
    return sq


def load_six(paths: list[Path], size: int, dilate: bool) -> torch.Tensor:
    """``N x 6 x size x size`` uint8: RGB (as the CNN members see it) + mask x 3."""
    out = np.empty((len(paths), 6, size, size), dtype=np.uint8)
    for i, p in enumerate(paths):
        out[i, :3] = load_square(p, size).transpose(2, 0, 1)
        out[i, 3:] = square_mask(read_rgb(p), size, dilate)[None]
    return torch.from_numpy(out)


class JointAugment(nn.Module):
    """The members' geometric augmentation applied to image and mask together; colour jitter
    on the image channels only."""

    def __init__(self, size: int) -> None:
        super().__init__()
        self.geo = v2.Compose(
            [
                v2.RandomHorizontalFlip(),
                v2.RandomVerticalFlip(),
                RandomRot90(),
                v2.RandomResizedCrop(size, scale=(0.80, 1.0), ratio=(0.9, 1.1), antialias=True),
            ]
        )
        self.color = v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.geo(x)
        return torch.cat([self.color(x[:3]), x[3:]], dim=0)


# --------------------------------------------------------------------------- model
class _Stream(nn.Module):
    def __init__(self, pretrained: bool) -> None:
        super().__init__()
        m: Any = timm.create_model("resnet18.tv_in1k", pretrained=pretrained, num_classes=0)
        self.stem = nn.Sequential(m.conv1, m.bn1, m.act1, m.maxpool)
        self.layer1, self.layer2, self.layer3, self.layer4 = m.layer1, m.layer2, m.layer3, m.layer4


class TwoStream(nn.Module):
    """Image + mask ResNet-18 streams with mid-level additive fusion. Exposes ``backbone``,
    ``head`` and ``set_backbone_trainable`` like ``models.heads.Classifier``."""

    mean: torch.Tensor
    std: torch.Tensor

    def __init__(self, num_classes: int, pretrained: bool = True, dropout: float = 0.2) -> None:
        super().__init__()
        self.backbone = nn.ModuleDict({"image": _Stream(pretrained), "mask": _Stream(pretrained)})
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * 512, num_classes))
        mean, std = IMAGENET
        self.register_buffer("mean", torch.tensor(mean * 2).view(1, 6, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std * 2).view(1, 6, 1, 1), persistent=False)

    def features(self, x_uint8: torch.Tensor) -> torch.Tensor:
        x = (x_uint8.float() / 255.0 - self.mean) / self.std
        a, m = x[:, :3], x[:, 3:]
        si: Any = self.backbone["image"]
        sm: Any = self.backbone["mask"]
        a, m = si.layer1(si.stem(a)), sm.layer1(sm.stem(m))
        a, m = si.layer2(a), sm.layer2(m)
        a = a + m
        a, m = si.layer3(a), sm.layer3(m)
        a = a + m
        a, m = si.layer4(a), sm.layer4(m)
        return torch.cat([a.mean((2, 3)), m.mean((2, 3))], dim=1)

    def forward(self, x_uint8: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x_uint8))

    def set_backbone_trainable(self, trainable: bool) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = trainable


@torch.no_grad()
def view_proba(net: TwoStream, x: torch.Tensor, device: str, batch: int = 32) -> np.ndarray:
    """Softmax of the 8 dihedral views (image and mask transformed together): N x 8 x C."""
    net.eval()
    out = []
    for i in range(0, len(x), batch):
        xb = x[i : i + batch].to(device)
        out.append(torch.stack([torch.softmax(net(v), 1).cpu() for v in d4_views(xb)], 1))
    return torch.cat(out).numpy()


# --------------------------------------------------------------------------- protocol
def _frame(
    ids: np.ndarray, y: np.ndarray, idx: np.ndarray, p: np.ndarray, r: int, k: int
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "image_id": ids[idx],
            "repeat": r,
            "fold": k,
            "label_idx": y[idx],
            "pred": p.argmax(1),
            **{f"prob_{c}": p[:, c] for c in range(p.shape[1])},
        }
    )


def run(
    dataset: str,
    folds_name: str,
    tag: str,
    purge: bool = True,
    device: str = "cuda",
    cfg: TrainConfig = N3_CFG,
    dilate: bool = False,
    pretrained: bool = True,
    repeats: list[int] | None = None,
    deadline: float | None = None,
    max_folds: int | None = None,
) -> Path:
    """Train N3 per pinned fold; save the 8-view softmax of every image, test and
    early-stopping-split predictions (8-view mean), history and per-fold commit. Resumable."""
    spec, manifest = load_dataset_spec(dataset), load_manifest(dataset)
    splits = load_splits(dataset, folds_name)  # hash-checked; raises before any training
    pairs = near_duplicate_pairs(dataset) if purge else np.zeros((0, 2), dtype=np.int64)
    y = manifest["label_idx"].to_numpy()
    ids = manifest["image_id"].to_numpy()
    x = load_six([spec.extracted_dir / p for p in manifest["relpath"]], cfg.image_size, dilate)
    out = project_root() / "results" / "method" / tag / dataset
    parts = out / "_parts"
    parts.mkdir(parents=True, exist_ok=True)
    done = 0
    for r, k, tr, te in splits:
        if repeats is not None and r not in repeats:
            continue
        if max_folds is not None and done >= max_folds:
            break
        done += 1
        part = parts / f"{NAME}__r{r}f{k}.json"
        if part.exists():
            continue
        if deadline is not None and time.time() > deadline:
            raise DeadlineReachedError
        t0 = time.time()
        tr = purge_train(tr, te, pairs)
        fit, val = train_test_split(tr, test_size=0.15, stratify=y[tr], random_state=r * 10 + k)
        seed_everything(1000 * r + k)
        net = TwoStream(spec.num_classes, pretrained, cfg.dropout).to(device)
        res = fit_finetune(
            net,  # type: ignore[arg-type]
            x[fit],
            y[fit].tolist(),
            x[val],
            y[val].tolist(),
            replace(cfg, seed=1000 * r + k),
            augment=JointAugment(cfg.image_size),
        )
        vp = view_proba(net, x, device)
        plain = torch.softmax(predict_logits(net, x[te]), 1).numpy()  # type: ignore[arg-type]
        assert np.allclose(vp[te, 0], plain, atol=1e-4), "view 0 is not the plain view"
        np.savez_compressed(
            parts / f"{NAME}__r{r}f{k}__views.npz",
            index=np.arange(len(y)),
            is_train=np.isin(np.arange(len(y)), tr),
            test_index=te,
            val_index=np.sort(val),
            view_proba=vp.astype(np.float32),
        )
        _frame(ids, y, te, vp[te].mean(1), r, k).to_csv(
            parts / f"{NAME}__r{r}f{k}__test.csv", index=False
        )
        _frame(ids, y, np.sort(val), vp[np.sort(val)].mean(1), r, k).to_csv(
            parts / f"{NAME}__r{r}f{k}__val.csv", index=False
        )
        info = {
            "repeat": r,
            "fold": k,
            "n_fit": len(fit),
            "n_val": len(val),
            "best_epoch": res.best_epoch,
            "best_val_nll": res.best_val_nll,
            "history": res.history,
            "seconds": round(time.time() - t0, 1),
            "code_commit": git_commit(project_root()),
            "test_acc_8view": float((vp[te].mean(1).argmax(1) == y[te]).mean()),
        }
        tmp = part.with_suffix(".tmp")
        tmp.write_text(json.dumps(info, default=str))
        tmp.replace(part)
        log.info(
            "%s %s r%d f%d acc %.3f (%.0f s)",
            NAME,
            dataset,
            r,
            k,
            info["test_acc_8view"],
            info["seconds"],
        )
        del net
        if device == "cuda":
            torch.cuda.empty_cache()
    metas = sorted(parts.glob(f"{NAME}__r*f*.json"))
    for kind in ("test", "val"):
        files = sorted(parts.glob(f"{NAME}__r*f*__{kind}.csv"))
        if files:
            name = "predictions" if kind == "test" else "val"
            pd.concat([pd.read_csv(f) for f in files]).to_csv(
                out / f"{NAME}__{name}.csv", index=False, float_format="%.6f"
            )
    import sklearn

    (out / f"{NAME}__meta.json").write_text(
        json.dumps(
            {
                "method": NAME,
                "dataset": dataset,
                "folds": folds_name,
                "folds_sha256": fold_hash(table_from_splits(dataset, splits)),
                "purge_near_duplicates": purge,
                "mask_dilated": dilate,
                "train_config": asdict(cfg),
                "device": device,
                "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
                "code_commit": git_commit(project_root()),
                "versions": {
                    "torch": torch.__version__,
                    "timm": timm.__version__,
                    "sklearn": sklearn.__version__,
                },
                "folds_done": len(metas),
            },
            indent=1,
            default=str,
        )
    )
    return out
